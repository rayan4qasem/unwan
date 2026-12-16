"""Candidate search: map parsed mentions to gazetteer districts, streets and places.

Matching runs on folded names (``match_key``) with RapidFuzz. Arabizi mentions are also
transliterated to Arabic script and matched against Arabic names. A multilingual sentence
embedding (e.g. BGE-M3) can be added as a second retriever in ``_score``; the repository
ships fuzzy matching only because model downloads are not available in every environment.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import cached_property
from typing import Any

import numpy as np
from rapidfuzz import fuzz, process

from unwan.geo.gazetteer import Gazetteer
from unwan.text.lexicon import arabizi_to_arabic, looks_like_arabizi
from unwan.text.normalize import is_arabic, match_key

_DISTRICT_WORDS = re.compile(
    r"^(?:حي|ح|district|dist|hay|7ay|neighbou?rhood)\s+|\s+(?:district|dist)$"
)
_STREET_WORDS = re.compile(
    r"^(?:شارع|طريق|ش|ط|street|st|road|rd|share3)\s+|\s+(?:street|st|road|rd|avenue|ave)$"
)
_GENERIC_LANDMARK = {
    "مسجد",
    "جامع",
    "صيدليه",
    "مدرسه",
    "مستشفي",
    "مطعم",
    "كافيه",
    "mosque",
    "pharmacy",
    "school",
    "hospital",
    "restaurant",
    "cafe",
}


@dataclass(frozen=True)
class Match:
    index: int  # row in the gazetteer table
    score: float  # 0..100
    name: str


def _variants(mention: str, strip: re.Pattern[str] | None) -> list[str]:
    k = match_key(mention)
    if strip is not None:
        k = strip.sub("", k).strip() or k
    out = [k]
    if not is_arabic(k) and any(looks_like_arabizi(t) for t in k.split()):
        ar = " ".join(arabizi_to_arabic(t) for t in k.split())
        out.append(match_key(ar))
    if not is_arabic(k):  # "al nakheel" vs "nakheel"
        out.append(re.sub(r"^(?:al|el|an|ar|as|ad|at|ash|az)\s+", "", k))
    return [v for v in dict.fromkeys(out) if v]


class Matcher:
    def __init__(self, g: Gazetteer) -> None:
        self.g = g
        self._street_district = g.streets["district_id"].to_numpy()
        self._hits: dict[tuple[str, str, Any, int, float], list[tuple[int, float]]] = {}

    def _extract(
        self, table: str, q: str, scorer: Any, limit: int, cutoff: float
    ) -> list[tuple[int, float]]:
        """``process.extract(q, names, ...)`` as ``(row, score)``: same hits, same order.

        Scored with ``cdist`` over the names (both scorers are symmetric) so all cores are
        used, and cached: the same chain names come up again and again.
        """
        key = (table, q, scorer, limit, cutoff)
        if key not in self._hits:
            names = getattr(self, f"_{table}_names")[0]
            s = process.cdist(
                names, [q], scorer=scorer, score_cutoff=cutoff, dtype=np.float64, workers=-1
            )[:, 0]
            idx = np.flatnonzero(s >= cutoff)
            idx = idx[np.lexsort((idx, -s[idx]))][:limit]  # by score, ties by position
            self._hits[key] = [(int(j), float(s[j])) for j in idx]
        return self._hits[key]

    # -- name tables ----------------------------------------------------------------------

    @cached_property
    def _district_names(self) -> tuple[list[str], np.ndarray]:
        names, owners = [], []
        for i, r in self.g.districts.iterrows():
            for col in ("name_ar", "name_en"):
                v = r[col]
                if isinstance(v, str) and v:
                    k = match_key(v)
                    names.append(k)
                    owners.append(i)
                    stripped = re.sub(r"^(?:al|an|ar|as|ad|at|ash|az)\s+", "", k)
                    if stripped != k:
                        names.append(stripped)
                        owners.append(i)
        return names, np.array(owners)

    @cached_property
    def _street_names(self) -> tuple[list[str], list[np.ndarray]]:
        by_key: dict[str, list[int]] = {}
        for col in ("name_ar", "name_en"):
            for i, v in self.g.streets[col].items():
                if isinstance(v, str) and v:
                    by_key.setdefault(match_key(v), []).append(int(i))
        keys = list(by_key)
        return keys, [np.array(by_key[k]) for k in keys]

    @cached_property
    def _place_names(self) -> tuple[list[str], list[np.ndarray]]:
        by_key: dict[str, list[int]] = {}
        for i, aliases in self.g.places["aliases"].items():
            for a in aliases:
                k = match_key(a)
                if k and k not in _GENERIC_LANDMARK:
                    by_key.setdefault(k, []).append(int(i))
        keys = list(by_key)
        return keys, [np.array(v) for v in by_key.values()]

    # -- public -------------------------------------------------------------------------

    def districts(self, mention: str, limit: int = 3, cutoff: float = 72) -> list[Match]:
        names, owners = self._district_names
        best: dict[int, Match] = {}
        for q in _variants(mention, _DISTRICT_WORDS):
            for j, score in self._extract("district", q, fuzz.WRatio, 10, cutoff):
                d = int(owners[j])
                if d not in best or score > best[d].score:
                    best[d] = Match(d, score, names[j])
        return sorted(best.values(), key=lambda m: -m.score)[:limit]

    def streets(
        self,
        mention: str,
        district_ids: list[int] | None = None,
        limit: int = 12,
        cutoff: float = 80,
    ) -> list[Match]:
        keys, owners = self._street_names
        out: dict[int, Match] = {}
        for q in _variants(mention, _STREET_WORDS):
            numeric = re.fullmatch(r"(?:رقم\s*)?(\d+)", q)
            scorer = fuzz.ratio if numeric or len(q) <= 4 else fuzz.WRatio
            for j, score in self._extract("street", q, scorer, 40, cutoff):
                for sidx in owners[j].tolist():
                    s = score
                    if district_ids and self._street_district[sidx] in district_ids:
                        s += 8  # same-named streets in the stated district come first
                    if sidx not in out or s > out[sidx].score:
                        out[sidx] = Match(sidx, s, keys[j])
        return sorted(out.values(), key=lambda m: -m.score)[:limit]

    def places(
        self,
        mention: str,
        near_xy: tuple[float, float, float] | None = None,
        limit: int = 60,
        cutoff: float = 78,
    ) -> list[Match]:
        """Places whose names match. ``near_xy=(x, y, r)`` boosts places within r metres."""
        keys, owners = self._place_names
        out: dict[int, Match] = {}
        for q in _variants(mention, None):
            if not q or q in _GENERIC_LANDMARK:
                continue
            scorer = fuzz.WRatio if len(q) > 4 else fuzz.ratio
            for j, score in self._extract("place", q, scorer, 25, cutoff):
                # Penalise matches that only share a short word with a long name.
                name = keys[j]
                cover = min(len(q), len(name)) / max(len(q), len(name))
                s = score * (0.85 + 0.15 * cover)
                for pidx in owners[j].tolist():
                    if pidx not in out or s > out[pidx].score:
                        out[pidx] = Match(pidx, s, name)
        ms = list(out.values())
        if near_xy is not None and ms:
            x, y, r = near_xy
            i = [m.index for m in ms]
            close = np.hypot(self.g.places["x"].values[i] - x, self.g.places["y"].values[i] - y) < r
            ms = [
                Match(m.index, m.score + 10 * bool(c), m.name)
                for m, c in zip(ms, close, strict=True)
            ]
        return sorted(ms, key=lambda m: -m.score)[:limit]
