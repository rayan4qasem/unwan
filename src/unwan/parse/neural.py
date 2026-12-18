"""Main model M1 (offline variant): character-aware BiLSTM-CRF trained from scratch.

The plan's main model is a fine-tuned Arabic BERT (see ``hf_finetune.py``). That needs model
downloads from the Hugging Face Hub; this model needs nothing but PyTorch, so it is what the
repository trains by default and what the API serves when no transformer checkpoint exists.

Inputs per token: word embedding (with word dropout, so unseen names are handled), a
character CNN (spelling variants, Arabizi, typos) and the lexicon/gazetteer flags shared
with the CRF baseline.
"""

from __future__ import annotations

import json
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from unwan.parse.base import Parser
from unwan.parse.bio import Tokenized, example_to_bio, tokenize_raw
from unwan.parse.features import FLAG_NAMES, Lexicons, gazetteer_marks, shape, token_flags
from unwan.schema import BIO_TAGS, Example
from unwan.text.normalize import match_key

PAD, UNK = 0, 1
SHAPES = ["AR", "LAT", "LATD", "P", "D1", "D2", "D3", "D4", "D5"]
N_FEATS = len(FLAG_NAMES) + 3 + 3 + len(SHAPES)  # flags + district BIO + brand BIO + shape
MAX_CHARS = 20


# --------------------------------------------------------------------------------------
# CRF layer
# --------------------------------------------------------------------------------------


class CRF(nn.Module):
    def __init__(self, n_tags: int) -> None:
        super().__init__()
        self.trans = nn.Parameter(torch.zeros(n_tags, n_tags))  # trans[i, j]: i -> j
        self.start = nn.Parameter(torch.zeros(n_tags))
        self.end = nn.Parameter(torch.zeros(n_tags))

    def nll(self, em: torch.Tensor, tags: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Mean negative log-likelihood. em: (B, T, K), tags/mask: (B, T)."""
        _B, T, _ = em.shape
        mf = mask.float()
        score = self.start[tags[:, 0]] + em[:, 0].gather(1, tags[:, :1]).squeeze(1)
        for t in range(1, T):
            s = self.trans[tags[:, t - 1], tags[:, t]] + em[:, t].gather(
                1, tags[:, t : t + 1]
            ).squeeze(1)
            score = score + s * mf[:, t]
        lengths = mask.long().sum(1)
        last = tags.gather(1, (lengths - 1).unsqueeze(1)).squeeze(1)
        score = score + self.end[last]

        alpha = self.start.unsqueeze(0) + em[:, 0]
        for t in range(1, T):
            nxt = torch.logsumexp(alpha.unsqueeze(2) + self.trans.unsqueeze(0), dim=1) + em[:, t]
            alpha = torch.where(mask[:, t].unsqueeze(1), nxt, alpha)
        log_z = torch.logsumexp(alpha + self.end.unsqueeze(0), dim=1)
        return (log_z - score).mean()

    @torch.no_grad()
    def decode(self, em: torch.Tensor, mask: torch.Tensor) -> list[list[int]]:
        B, T, K = em.shape
        score = self.start.unsqueeze(0) + em[:, 0]
        back = []
        for t in range(1, T):
            s = score.unsqueeze(2) + self.trans.unsqueeze(0)
            best, idx = s.max(dim=1)
            nxt = best + em[:, t]
            score = torch.where(mask[:, t].unsqueeze(1), nxt, score)
            back.append(torch.where(mask[:, t].unsqueeze(1), idx, torch.arange(K).expand(B, K)))
        score = score + self.end.unsqueeze(0)
        lengths = mask.long().sum(1).tolist()
        out = []
        for b in range(B):
            cur = int(score[b].argmax())
            path = [cur]
            for t in range(T - 2, -1, -1):
                cur = int(back[t][b, cur])
                path.append(cur)
            path.reverse()
            out.append(path[: lengths[b]])
        return out


# --------------------------------------------------------------------------------------
# model
# --------------------------------------------------------------------------------------


class Tagger(nn.Module):
    def __init__(
        self,
        n_words: int,
        n_chars: int,
        n_tags: int,
        wdim: int = 100,
        cdim: int = 32,
        cfilters: int = 64,
        hidden: int = 128,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.wemb = nn.Embedding(n_words, wdim, padding_idx=PAD)
        self.cemb = nn.Embedding(n_chars, cdim, padding_idx=PAD)
        self.conv = nn.Conv1d(cdim, cfilters, kernel_size=3, padding=1)
        self.feat = nn.Linear(N_FEATS, 32)
        self.drop = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            wdim + cfilters + 32,
            hidden,
            num_layers=2,
            bidirectional=True,
            batch_first=True,
            dropout=dropout,
        )
        self.out = nn.Linear(2 * hidden, n_tags)
        self.crf = CRF(n_tags)

    def emissions(
        self, words: torch.Tensor, chars: torch.Tensor, feats: torch.Tensor
    ) -> torch.Tensor:
        B, T, C = chars.shape
        c = self.cemb(chars.view(B * T, C)).transpose(1, 2)
        c = torch.relu(self.conv(c)).max(dim=2).values.view(B, T, -1)
        x = torch.cat([self.wemb(words), c, torch.relu(self.feat(feats))], dim=-1)
        h, _ = self.lstm(self.drop(x))
        return self.out(self.drop(h))


# --------------------------------------------------------------------------------------
# encoding
# --------------------------------------------------------------------------------------


def _wkey(w: str) -> str:
    return match_key(w) or w


def token_feature_matrix(words: list[str], lex: Lexicons | None) -> np.ndarray:
    dm = gazetteer_marks(words, lex.district_names) if lex else ["O"] * len(words)
    bm = gazetteer_marks(words, lex.brand_names, 3) if lex else ["O"] * len(words)
    m = np.zeros((len(words), N_FEATS), dtype=np.float32)
    for i, w in enumerate(words):
        fl = token_flags(w, lex)
        for k, name in enumerate(FLAG_NAMES):
            m[i, k] = float(fl.get(name, False))
        o = len(FLAG_NAMES)
        m[i, o + "OBI".index(dm[i])] = 1
        m[i, o + 3 + "OBI".index(bm[i])] = 1
        m[i, o + 6 + SHAPES.index(shape(w))] = 1
    return m


class Encoder:
    def __init__(self, words: dict[str, int], chars: dict[str, int]) -> None:
        self.words = words
        self.chars = chars
        self.tags = {t: i for i, t in enumerate(BIO_TAGS)}

    @classmethod
    def fit(cls, sentences: list[list[str]], min_freq: int = 2) -> Encoder:
        wc = Counter(_wkey(w) for s in sentences for w in s)
        cc = Counter(c for s in sentences for w in s for c in w)
        words = {"<pad>": PAD, "<unk>": UNK}
        for w, n in wc.most_common():
            if n >= min_freq:
                words[w] = len(words)
        chars = {"<pad>": PAD, "<unk>": UNK}
        for c, n in cc.most_common():
            if n >= 3:
                chars[c] = len(chars)
        return cls(words, chars)

    def encode(self, words: list[str], lex: Lexicons | None) -> dict[str, np.ndarray]:
        wid = np.array([self.words.get(_wkey(w), UNK) for w in words], dtype=np.int64)
        cid = np.zeros((len(words), MAX_CHARS), dtype=np.int64)
        for i, w in enumerate(words):
            for j, ch in enumerate(w[:MAX_CHARS]):
                cid[i, j] = self.chars.get(ch, UNK)
        return {"words": wid, "chars": cid, "feats": token_feature_matrix(words, lex)}

    def to_json(self) -> dict[str, Any]:
        return {"words": self.words, "chars": self.chars}


def collate(
    items: list[dict[str, np.ndarray]], tags: list[list[int]] | None = None
) -> dict[str, torch.Tensor]:
    T = max(len(it["words"]) for it in items)
    B = len(items)
    words = torch.zeros(B, T, dtype=torch.long)
    chars = torch.zeros(B, T, MAX_CHARS, dtype=torch.long)
    feats = torch.zeros(B, T, N_FEATS)
    mask = torch.zeros(B, T, dtype=torch.bool)
    tg = torch.zeros(B, T, dtype=torch.long)
    for b, it in enumerate(items):
        n = len(it["words"])
        words[b, :n] = torch.from_numpy(it["words"])
        chars[b, :n] = torch.from_numpy(it["chars"])
        feats[b, :n] = torch.from_numpy(it["feats"])
        mask[b, :n] = True
        if tags is not None:
            tg[b, :n] = torch.tensor(tags[b])
    return {"words": words, "chars": chars, "feats": feats, "mask": mask, "tags": tg}


# --------------------------------------------------------------------------------------
# parser
# --------------------------------------------------------------------------------------


class NeuralParser(Parser):
    name = "bilstm_crf"

    def __init__(
        self, lex: Lexicons | None, encoder: Encoder | None = None, model: Tagger | None = None
    ) -> None:
        self.lex = lex
        self.encoder = encoder
        self.model = model

    def fit(
        self,
        train: list[Example],
        val: list[Example] | None = None,
        epochs: int = 8,
        batch_size: int = 64,
        lr: float = 2e-3,
        word_dropout: float = 0.15,
        seed: int = 0,
        log: Any = print,
    ) -> dict[str, Any]:
        torch.manual_seed(seed)
        random.seed(seed)
        np.random.seed(seed)
        bio = [example_to_bio(ex) for ex in train]
        bio = [(w, t) for w, t in bio if w]
        self.encoder = Encoder.fit([w for w, _ in bio])
        enc = [self.encoder.encode(w, self.lex) for w, _ in bio]
        tag_ids = [[self.encoder.tags[t] for t in tags] for _, tags in bio]
        self.model = Tagger(len(self.encoder.words), len(self.encoder.chars), len(BIO_TAGS))
        opt = torch.optim.Adam(self.model.parameters(), lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        history: list[dict[str, float]] = []
        best_f1, best_state = -1.0, None
        order = list(range(len(enc)))
        for ep in range(epochs):
            self.model.train()
            random.shuffle(order)
            t0, total = time.time(), 0.0
            for s in range(0, len(order), batch_size):
                idx = order[s : s + batch_size]
                batch = collate([enc[i] for i in idx], [tag_ids[i] for i in idx])
                if word_dropout:
                    drop = (
                        torch.rand_like(batch["words"], dtype=torch.float) < word_dropout
                    ) & batch["mask"]
                    batch["words"] = batch["words"].masked_fill(drop, UNK)
                em = self.model.emissions(batch["words"], batch["chars"], batch["feats"])
                loss = self.model.crf.nll(em, batch["tags"], batch["mask"])
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
                opt.step()
                total += loss.item() * len(idx)
            sched.step()
            rec: dict[str, float] = {
                "epoch": ep + 1,
                "loss": total / len(order),
                "sec": time.time() - t0,
            }
            if val:
                from unwan.eval.parser_metrics import evaluate

                rec["val_f1"] = evaluate(self, val).micro.f1
                if rec["val_f1"] > best_f1:
                    best_f1 = rec["val_f1"]
                    best_state = {k: v.clone() for k, v in self.model.state_dict().items()}
            history.append(rec)
            log(rec)
        if best_state is not None:
            self.model.load_state_dict(best_state)
        return {"history": history, "best_val_f1": best_f1}

    def tag_batch(self, tks: list[Tokenized]) -> list[list[str]]:
        assert self.model is not None and self.encoder is not None
        self.model.eval()
        inv = {i: t for t, i in self.encoder.tags.items()}
        out: list[list[str]] = [[] for _ in tks]
        nonempty = [i for i, tk in enumerate(tks) if tk.tokens]
        with torch.no_grad():
            for s in range(0, len(nonempty), 256):
                idx = nonempty[s : s + 256]
                batch = collate([self.encoder.encode(tks[i].words, self.lex) for i in idx])
                em = self.model.emissions(batch["words"], batch["chars"], batch["feats"])
                for i, path in zip(idx, self.model.crf.decode(em, batch["mask"]), strict=True):
                    out[i] = [inv[p] for p in path]
        return out

    def tag(self, tk: Tokenized) -> list[str]:
        return self.tag_batch([tk])[0]

    def save(self, directory: Path) -> None:
        assert self.model is not None and self.encoder is not None
        directory.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), directory / "model.pt")
        (directory / "vocab.json").write_text(
            json.dumps(self.encoder.to_json(), ensure_ascii=False), encoding="utf-8"
        )

    @classmethod
    def load(cls, directory: Path, lex: Lexicons | None) -> NeuralParser:
        vocab = json.loads((directory / "vocab.json").read_text(encoding="utf-8"))
        enc = Encoder(vocab["words"], vocab["chars"])
        model = Tagger(len(enc.words), len(enc.chars), len(BIO_TAGS))
        model.load_state_dict(torch.load(directory / "model.pt", map_location="cpu"))
        model.eval()
        return cls(lex, enc, model)


__all__ = ["NeuralParser", "tokenize_raw"]
