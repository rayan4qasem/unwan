"""Transformer token classification for address parsing (Hugging Face).

Two modes:

* ``--model CAMeL-Lab/bert-base-arabic-camelbert-mix`` (or ``UBC-NLP/MARBERTv2``): fine-tune a
  pretrained Arabic BERT. Needs access to huggingface.co, which the build environment for the
  published results did not have.
* ``--from-scratch``: train a WordPiece tokenizer on the synthetic training text and a small BERT
  (4 layers, hidden 256) from random weights. Runs offline on CPU; it is the transformer baseline in
  the results table, and the same code path as the fine-tune.

Word-level BIO tags (from ``unwan.parse.bio``) are put on the first sub-word of each word; the
other sub-words get -100 and are ignored by the loss. Prediction reads the first sub-word.

    python -m unwan.parse.hf_finetune --from-scratch --epochs 4
    python -m unwan.parse.hf_finetune --model CAMeL-Lab/bert-base-arabic-camelbert-mix --epochs 3

Training uses a CUDA GPU when there is one (with fp16 mixed precision); see
``notebooks/camelbert_colab.ipynb`` for a free Colab run. The saved model is used like any other
parser: ``load_parser("camelbert")``, ``run_resolver --parsers crf camelbert``.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import time
from pathlib import Path
from typing import Any

import torch

from unwan.config import MODELS, REPORTS
from unwan.parse.base import Parser
from unwan.parse.bio import Tokenized, example_to_bio
from unwan.schema import BIO_TAGS, Example

log = logging.getLogger(__name__)
TAG2ID = {t: i for i, t in enumerate(BIO_TAGS)}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def scratch_tokenizer(sentences: list[list[str]], vocab_size: int = 8000) -> Any:
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    tok = Tokenizer(models.WordPiece(unk_token="[UNK]"))
    tok.normalizer = normalizers.NFKC()
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    trainer = trainers.WordPieceTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"],
    )
    tok.train_from_iterator((" ".join(s) for s in sentences), trainer)
    from tokenizers import processors

    tok.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]",
        special_tokens=[("[CLS]", tok.token_to_id("[CLS]")), ("[SEP]", tok.token_to_id("[SEP]"))],
    )
    return PreTrainedTokenizerFast(
        tokenizer_object=tok,
        unk_token="[UNK]",
        pad_token="[PAD]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        mask_token="[MASK]",
    )


def scratch_model(vocab_size: int) -> Any:
    from transformers import BertConfig, BertForTokenClassification

    cfg = BertConfig(  # type: ignore[call-arg]
        vocab_size=vocab_size,
        hidden_size=256,
        num_hidden_layers=4,
        num_attention_heads=4,
        intermediate_size=512,
        max_position_embeddings=256,
        num_labels=len(BIO_TAGS),
        hidden_dropout_prob=0.1,
        attention_probs_dropout_prob=0.1,
    )
    return BertForTokenClassification(cfg)


def encode(
    tokenizer: Any, words: list[list[str]], tags: list[list[str]] | None, max_len: int = 128
) -> Any:
    enc = tokenizer(
        words,
        is_split_into_words=True,
        truncation=True,
        max_length=max_len,
        padding=True,
        return_tensors="pt",
    )
    if tags is not None:
        labels = []
        for b, tg in enumerate(tags):
            prev, row = None, []
            for w in enc.word_ids(b):
                row.append(-100 if w is None or w == prev else TAG2ID[tg[w]])
                prev = w
            labels.append(row)
        enc["labels"] = torch.tensor(labels)
    return enc


class HFParser(Parser):
    name = "transformer"

    def __init__(self, tokenizer: Any, model: Any) -> None:
        self.tokenizer = tokenizer
        self.model = model.eval()

    @torch.no_grad()
    def tag_batch(self, tks: list[Tokenized]) -> list[list[str]]:
        out: list[list[str]] = []
        for s in range(0, len(tks), 64):
            chunk = tks[s : s + 64]
            words = [tk.words or ["."] for tk in chunk]
            enc = encode(self.tokenizer, words, None)
            logits = self.model(**enc.to(self.model.device)).logits
            pred = logits.argmax(-1).cpu().numpy()
            for b, tk in enumerate(chunk):
                tags = ["O"] * len(tk.words)
                prev = None
                for p, w in enumerate(enc.word_ids(b)):
                    if w is not None and w != prev and w < len(tags):
                        tags[w] = BIO_TAGS[int(pred[b, p])]
                    prev = w
                out.append(_repair(tags))
        return out

    def tag(self, tk: Tokenized) -> list[str]:
        return self.tag_batch([tk])[0]

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self.tokenizer.save_pretrained(directory)
        self.model.save_pretrained(directory)

    @classmethod
    def load(cls, directory: Path) -> HFParser:
        from transformers import AutoModelForTokenClassification, AutoTokenizer

        return cls(
            AutoTokenizer.from_pretrained(directory),
            AutoModelForTokenClassification.from_pretrained(directory),
        )


def _repair(tags: list[str]) -> list[str]:
    """An I- tag that does not continue the same label starts a new entity."""
    out = list(tags)
    for i, t in enumerate(out):
        if t.startswith("I-") and (i == 0 or out[i - 1][2:] != t[2:]):
            out[i] = "B-" + t[2:]
    return out


def fit(
    tokenizer: Any,
    model: Any,
    train: list[Example],
    val: list[Example],
    epochs: int = 4,
    batch_size: int = 32,
    lr: float = 3e-4,
    seed: int = 0,
) -> tuple[HFParser, list[dict[str, Any]]]:
    from transformers import get_linear_schedule_with_warmup

    from unwan.eval.parser_metrics import evaluate

    torch.manual_seed(seed)
    random.seed(seed)
    model.to(DEVICE)
    amp = DEVICE.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    data = [example_to_bio(ex) for ex in train]
    data = [(w, tg) for w, tg in data if w]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * ((len(data) + batch_size - 1) // batch_size)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    history, best, best_state = [], -1.0, None
    for ep in range(1, epochs + 1):
        model.train()
        random.shuffle(data)
        t0, total = time.time(), 0.0
        for s in range(0, len(data), batch_size):
            b = data[s : s + batch_size]
            enc = encode(tokenizer, [w for w, _ in b], [t for _, t in b]).to(DEVICE)
            with torch.autocast(DEVICE.type, dtype=torch.float16, enabled=amp):
                loss = model(**enc).loss
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            opt.zero_grad()
            total += float(loss.item())
        f1 = evaluate(HFParser(tokenizer, model), val).summary()["micro"]["f1"]
        model.train()
        history.append({"epoch": ep, "loss": total, "val_f1": f1, "sec": time.time() - t0})
        log.info(history[-1])
        if f1 > best:
            best, best_state = f1, {k: v.detach().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    return HFParser(tokenizer, model), history  # still on DEVICE, so evaluation is fast too


def main() -> None:
    from unwan.eval.parser_metrics import evaluate
    from unwan.parse.train import eval_all, load_sets

    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--model", default="CAMeL-Lab/bert-base-arabic-camelbert-mix")
    ap.add_argument("--from-scratch", action="store_true")
    ap.add_argument("--name", default=None, help="saved as models/<name> (default: camelbert)")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--n-train", type=int, default=0, help="subsample training data (0 = all)")
    ap.add_argument("--n-val", type=int, default=1500)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    torch.set_num_threads(4)
    sets = load_sets()
    train = (
        sets["train"] if not args.n_train else random.Random(0).sample(sets["train"], args.n_train)
    )
    val = random.Random(1).sample(sets["val"], min(args.n_val, len(sets["val"])))
    if args.from_scratch:
        tokenizer = scratch_tokenizer([example_to_bio(ex)[0] for ex in sets["train"]])
        model = scratch_model(len(tokenizer))
        lr, name = args.lr or 5e-4, args.name or "transformer_scratch"
    else:
        from transformers import AutoModelForTokenClassification, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.model)
        model = AutoModelForTokenClassification.from_pretrained(
            args.model,
            num_labels=len(BIO_TAGS),
            id2label=dict(enumerate(BIO_TAGS)),
            label2id=TAG2ID,
        )
        lr, name = args.lr or 5e-5, args.name or "camelbert"
    log.info("training %s on %s", name, DEVICE)
    parser, history = fit(
        tokenizer, model, train, val, epochs=args.epochs, batch_size=args.batch_size, lr=lr
    )
    parser.save(MODELS / name)
    log.info("saved models/%s; scoring the test and challenge sets on %s", name, DEVICE)
    scores = eval_all(parser, sets)
    log.info("timing 300 addresses on the CPU, as the other parsers are timed")
    parser.model.cpu()
    cpu_ms = evaluate(parser, sets["test"][:300]).summary()["ms_per_address"]
    res = {
        "model": args.model if not args.from_scratch else "bert-4x256-scratch",
        "params": int(sum(p.numel() for p in model.parameters())),
        "device": DEVICE.type,
        "cpu_ms_per_address": cpu_ms,
        "history": history,
        **scores,
    }
    out = REPORTS / "parser"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
    print(
        json.dumps(
            {
                k: res[k]["micro"] if isinstance(res.get(k), dict) and "micro" in res[k] else res[k]
                for k in ("model", "params", "test", "challenge")
            },
            indent=2,
            default=float,
        )
    )


if __name__ == "__main__":
    main()
