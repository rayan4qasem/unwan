"""Lexical and gazetteer features shared by the rule, CRF and neural parsers."""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from unwan.config import processed_dir
from unwan.geo.aliases import BRANDS
from unwan.text import lexicon as L
from unwan.text.lexicon import LATIN_ARTICLE, looks_like_arabizi
from unwan.text.normalize import match_key

_SHORT_CODE = re.compile(r"^[a-z]{4}\d{4}$")
_POSTCODE = re.compile(r"^1\d{4}$")
_AR = re.compile(r"[ء-ي]")
_LAT = re.compile(r"[a-z]")

HEAD_SETS = {
    "district_head": set(L.DISTRICT_HEADS) | {"ح", "7ay"},
    "street_head": set(L.STREET_HEADS) | {"ش", "share3", "ط"},
    "building_head": set(L.BUILDING_HEADS) | {"رقم", "bldg", "fella", "3mara"},
    "unit_head": set(L.UNIT_HEADS) | {"sh8a", "الدور"},
    "landmark_head": set(L.LANDMARK_HEADS)
    | {"تموينات", "مطعم", "صيدليه", "مستشفي", "جامع", "مسجد"},
    "side": set(L.SIDE_WORDS) | {"yameen", "yasar"},
    "ordinal": set(L.ORDINALS)
    | {"الاولي", "الثانيه", "الثالثه", "الرابعه", "awal", "thani", "thalith"},
    "instruction": set(L.INSTRUCTION_CUES) | {"pls", "please", "ettesel", "kalimni", "اترك", "حطه"},
    "city": {"الرياض", "riyadh", "ruh", "elriyadh", "مدينه"},
}
_REL_SINGLE = {f for f in L.RELATION_BY_FORM if " " not in f} | {
    a for a, ar in L.ARABIZI_WORDS.items() if ar in L.RELATION_BY_FORM
}
_REL_FIRST = {f.split()[0] for f in L.RELATION_BY_FORM if " " in f}


@dataclass
class Lexicons:
    """Name vocabularies from the gazetteer (stored as JSON so serving needs no geo stack)."""

    district_names: set[str] = field(default_factory=set)  # match keys, 1-4 words
    district_tokens: set[str] = field(default_factory=set)
    street_tokens: set[str] = field(default_factory=set)
    place_tokens: set[str] = field(default_factory=set)
    brand_names: set[str] = field(default_factory=set)

    @classmethod
    def from_tables(
        cls, districts: pd.DataFrame, streets: pd.DataFrame, places: pd.DataFrame
    ) -> Lexicons:
        """Built from the gazetteer tables (``unwan.geo.gazetteer.build`` saves them)."""
        lex = cls()
        for col in ("name_ar", "name_en"):
            for n in districts[col].dropna():
                k = match_key(n)
                lex.district_names.update({k, LATIN_ARTICLE.sub("", k)})  # "yarmouk" too
                lex.district_tokens.update(k.split())
        st = Counter(
            t
            for col in ("name_ar", "name_en")
            for n in streets[col].dropna()
            for t in match_key(n).split()
        )
        lex.street_tokens = {t for t, c in st.items() if c >= 2 and not t.isdigit()}
        pt = Counter(t for a in places["aliases"] for n in a for t in match_key(n).split())
        lex.place_tokens = {t for t, c in pt.items() if c >= 2 and not t.isdigit()}
        lex.brand_names = {match_key(f) for forms in BRANDS.values() for f in forms}
        return lex

    def save(self, path: Path) -> None:
        path.write_text(
            json.dumps({k: sorted(v) for k, v in self.__dict__.items()}, ensure_ascii=False),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path | None = None, city: str = "riyadh") -> Lexicons:
        path = path or processed_dir(city) / "lexicons.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(**{k: set(v) for k, v in data.items()})


def _fold(w: str) -> str:
    return match_key(w) or w


def gazetteer_marks(words: list[str], names: set[str], max_n: int = 4) -> list[str]:
    """BIO marks for the longest n-gram matches of ``names`` over ``words``."""
    keys = [_fold(w) for w in words]
    marks = ["O"] * len(words)
    i = 0
    while i < len(words):
        hit = 0
        for n in range(min(max_n, len(words) - i), 0, -1):
            if " ".join(k for k in keys[i : i + n] if k) in names:
                hit = n
                break
        if hit:
            marks[i] = "B"
            for j in range(i + 1, i + hit):
                marks[j] = "I"
            i += hit
        else:
            i += 1
    return marks


def shape(w: str) -> str:
    if w.isdigit():
        return f"D{min(len(w), 5)}"
    if _AR.search(w):
        return "AR"
    if _LAT.search(w):
        return "LATD" if any(c.isdigit() for c in w) else "LAT"
    return "P"


def token_flags(w: str, lex: Lexicons | None) -> dict[str, bool]:
    k = _fold(w)
    flags = {name: (w in s or k in s) for name, s in HEAD_SETS.items()}
    flags["rel"] = w in _REL_SINGLE or k in _REL_SINGLE
    flags["rel_first"] = w in _REL_FIRST
    flags["arabizi"] = looks_like_arabizi(w) and not w.isdigit()
    flags["short_code"] = bool(_SHORT_CODE.match(w))
    flags["postcode"] = bool(_POSTCODE.match(w))
    flags["has_al"] = w.startswith(("ال", "al", "el"))
    if lex is not None:
        flags["district_tok"] = k in lex.district_tokens
        flags["street_tok"] = k in lex.street_tokens
        flags["place_tok"] = k in lex.place_tokens
    return flags


FLAG_NAMES = [
    *HEAD_SETS,
    "rel",
    "rel_first",
    "arabizi",
    "short_code",
    "postcode",
    "has_al",
    "district_tok",
    "street_tok",
    "place_tok",
]


def sentence_features(words: list[str], lex: Lexicons | None) -> list[dict[str, object]]:
    """CRF feature dicts for one tokenized sentence."""
    dmarks = gazetteer_marks(words, lex.district_names) if lex else ["O"] * len(words)
    bmarks = gazetteer_marks(words, lex.brand_names, 3) if lex else ["O"] * len(words)
    base = []
    for i, w in enumerate(words):
        f: dict[str, object] = {
            "w": w,
            "suf3": w[-3:],
            "pre3": w[:3],
            "pre2": w[:2],
            "shape": shape(w),
            "len": min(len(w), 8),
            "dist_gaz": dmarks[i],
            "brand_gaz": bmarks[i],
        }
        for name, v in token_flags(w, lex).items():
            if v:
                f[name] = True
        base.append(f)
    feats = []
    keep = (
        "w",
        "shape",
        "dist_gaz",
        "brand_gaz",
        "rel",
        "rel_first",
        "district_head",
        "street_head",
        "building_head",
        "unit_head",
        "landmark_head",
        "side",
        "ordinal",
        "instruction",
        "city",
    )
    for i, f in enumerate(base):
        out = dict(f)
        out["bias"] = 1.0
        for off in (-2, -1, 1, 2):
            j = i + off
            if 0 <= j < len(base):
                for k in keep:
                    if k in base[j]:
                        out[f"{off}:{k}"] = base[j][k]
            else:
                out[f"{off}:pad"] = True
        if i == 0:
            out["BOS"] = True
        if i == len(base) - 1:
            out["EOS"] = True
        feats.append(out)
    return feats
