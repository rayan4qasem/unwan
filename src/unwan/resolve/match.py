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

from unwan.geo.aliases import ABBREVIATIONS, GENERIC_WORDS, HEAD_WORDS
from unwan.geo.gazetteer import Gazetteer
from unwan.text.lexicon import LATIN_ARTICLE, arabizi_to_arabic, looks_like_arabizi
from unwan.text.normalize import is_arabic, match_key

_DISTRICT_WORDS = re.compile(
    r"^(?:حي|ح|district|dist|hay|7ay|neighbou?rhood)\s+|\s+(?:district|dist)$"
)
_STREET_WORDS = re.compile(
    r"^(?:شارع|طريق|ش|ط|street|st|road|rd|share3)\s+|\s+(?:street|st|road|rd|avenue|ave)$"
)
_GENERIC_LANDMARK = {match_key(w) for w in GENERIC_WORDS}
_HEADS = {match_key(w) for w in HEAD_WORDS}
_ABBREV = {match_key(k): [match_key(v) for v in vs] for k, vs in ABBREVIATIONS.items()}
_NUMBER = re.compile(r"\d+")
# split_district: how closely a prefix must spell a district, how closely a whole mention
# must (it may be a misspelt district such as "الازدددهار"), and how closely the mention
# must spell a real street for it to be left alone
SPLIT_DISTRICT = 90.0
SPLIT_DISTRICT_WHOLE = 85.0
SPLIT_STREET_KEEP = 90.0
OSM_DISTRICT_RATIO = 85.0  # fuzz.ratio needed to match an OpenStreetMap-only district name


def _numbers(key: str) -> set[str]:
    return set(_NUMBER.findall(key))


def _number_factor(q_numbers: set[str], name: str) -> float:
    """Numbers name things exactly: "مخرج 15" is not "مخرج 12", and "مخرج" alone is weaker."""
    if not q_numbers:
        return 1.0
    n = _numbers(name)
    if not n:
        return 0.85
    return 1.0 if q_numbers & n else 0.0


def _stem(token: str) -> str:
    """Drop the adjective ending so "اليمنية" / "اليمني" meet "اليمن" (folded keys)."""
    if len(token) >= 5 and token.endswith("يه"):
        return token[:-2]
    if len(token) >= 4 and token.endswith("ي"):
        return token[:-1]
    return token


def _core(key: str) -> str:
    """The name without its head words ("سفاره يمنيه" -> "يمن"); "" if nothing is left."""
    return " ".join(_stem(t) for t in key.split() if t not in _HEADS)


def _heads(key: str) -> set[str]:
    return {t for t in key.split() if t in _HEADS}


def _has_head(key: str) -> bool:
    return bool(_heads(key))


def _kind_factor(q_heads: set[str], name: str) -> float:
    """The mention says what kind of place it is: a name of another kind ("مطعم ..." for
    "سفاره ...") is less likely, and a name that says no kind at all a little less likely."""
    h = _heads(name)
    if not h:
        return 0.93
    return 1.0 if h & q_heads else 0.9


@dataclass(frozen=True)
class Match:
    index: int  # row in the gazetteer table
    score: float  # 0..100
    name: str


def _variants(
    mention: str, strip: re.Pattern[str] | None, abbreviations: bool = False
) -> list[str]:
    k = match_key(mention)
    if strip is not None:
        k = strip.sub("", k).strip() or k
    out = [k]
    first, _, rest = k.partition(" ")
    if abbreviations and rest and first in _ABBREV:  # "م حرس" -> "مستشفي حرس", ...
        out += [f"{full} {rest}" for full in _ABBREV[first]]
    if not is_arabic(k) and any(looks_like_arabizi(t) for t in k.split()):
        ar = " ".join(arabizi_to_arabic(t) for t in k.split())
        out.append(match_key(ar))
    if not is_arabic(k):  # "al nakheel" vs "nakheel"
        out.append(LATIN_ARTICLE.sub("", k))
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

    def _district_table(self, rows: np.ndarray) -> tuple[list[str], np.ndarray]:
        names, owners = [], []
        for i, r in self.g.districts.iloc[rows].iterrows():
            for col in ("name_ar", "name_en"):
                v = r[col]
                if isinstance(v, str) and v:
                    k = match_key(v)
                    names.append(k)
                    owners.append(i)
                    stripped = LATIN_ARTICLE.sub("", k)
                    if stripped != k:
                        names.append(stripped)
                        owners.append(i)
        return names, np.array(owners, dtype=int)

    @cached_property
    def _district_names(self) -> tuple[list[str], np.ndarray]:
        """Overture districts."""
        return self._district_table(self.g.base_district_ids)

    @cached_property
    def _osm_district_names(self) -> tuple[list[str], np.ndarray]:
        """Districts Overture lacks, from OpenStreetMap (unwan.geo.osm_districts)."""
        osm = np.setdiff1d(np.arange(len(self.g.districts)), self.g.base_district_ids)
        return self._district_table(osm)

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

    @cached_property
    def _place_core_names(self) -> tuple[list[str], list[np.ndarray]]:
        """Place names without head words, each pointing at the full names it came from."""
        by_core: dict[str, list[int]] = {}
        for j, c in enumerate(self._place_key_core):
            if c:
                by_core.setdefault(c, []).append(j)
        cores = list(by_core)
        return cores, [np.array(by_core[c]) for c in cores]

    @cached_property
    def _place_key_core(self) -> list[str]:
        return [_core(k) for k in self._place_names[0]]

    # -- public -------------------------------------------------------------------------

    def districts(self, mention: str, limit: int = 3, cutoff: float = 72) -> list[Match]:
        names, owners = self._district_names
        best: dict[int, Match] = {}
        osm_names, osm_owners = self._osm_district_names
        for q in _variants(mention, _DISTRICT_WORDS):
            hits = [
                (names[j], int(owners[j]), score)
                for j, score in self._extract("district", q, fuzz.WRatio, 10, cutoff)
            ]
            # Whole-name ratio for the OpenStreetMap names: with WRatio's partial matching a
            # short name ("نور", "قدس") scores 90 inside any longer misspelt mention.
            if osm_names:
                hits += [
                    (osm_names[j], int(osm_owners[j]), score)
                    for j, score in self._extract(
                        "osm_district", q, fuzz.ratio, 10, max(cutoff, OSM_DISTRICT_RATIO)
                    )
                ]
            for name, d, score in hits:
                if d not in best or score > best[d].score:
                    best[d] = Match(d, score, name)
        return sorted(best.values(), key=lambda m: -m.score)[:limit]

    def _district_exact(self, mention: str, cutoff: float) -> int | None:
        """The district this mention names almost letter for letter (``fuzz.ratio``)."""
        for table in ("district", "osm_district"):
            names, owners = getattr(self, f"_{table}_names")
            if not names:
                continue
            for q in _variants(mention, _DISTRICT_WORDS):
                hits = self._extract(table, q, fuzz.ratio, 1, cutoff)
                if hits:
                    return int(owners[hits[0][0]])
        return None

    @cached_property
    def _district_prefixes(self) -> set[str]:
        """Leading words of district names: "ام حمام" for "ام حمام غربي"."""
        out = set()
        for name in self._district_names[0] + self._osm_district_names[0]:
            toks = name.split()
            for n in range(1, len(toks)):
                head = " ".join(toks[:n])
                if len(head) >= 5:
                    out.add(head)
        return out

    def _district_head(self, mention: str) -> bool:
        if self._district_exact(mention, SPLIT_DISTRICT) is not None:
            return True
        return any(q in self._district_prefixes for q in _variants(mention, _DISTRICT_WORDS))

    def _is_street_name(self, mention: str) -> bool:
        return any(
            self._extract("street", q, fuzz.ratio, 1, SPLIT_STREET_KEEP)
            for q in _variants(mention, _STREET_WORDS)
        )

    def split_district(self, mention: str) -> tuple[str, str | None] | None:
        """Read a street mention that starts with (or is) a district name as district + street.

        Without a comma, "ام الحمام سليمان بن بلال" is often tagged as one street, which loses
        the district. Returns ``(district, street)``, ``(district, None)`` when the whole
        mention is a (misspelt) district, or ``None`` to keep it as a street. A mention that
        is itself a street name ("خليج قابس" starts with the district "خليج") or starts with
        an explicit street word ("شارع ...") is never split.
        """
        toks = mention.split()
        if (
            not toks
            or _STREET_WORDS.match(match_key(mention) + " ")
            or self._is_street_name(mention)
        ):
            return None
        for n in range(min(3, len(toks) - 1), 0, -1):
            head, rest = " ".join(toks[:n]), " ".join(toks[n:])
            if self._district_head(head) and self.streets(rest):
                return head, rest
        if self._district_exact(mention, SPLIT_DISTRICT_WHOLE) is not None:
            return mention, None
        return None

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
            q_numbers = _numbers(q)
            for j, score in self._extract("street", q, scorer, 40, cutoff):
                score *= _number_factor(q_numbers, keys[j])
                if score < cutoff:
                    continue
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
        core_of = self._place_key_core
        core_owners = self._place_core_names[1]
        out: dict[int, Match] = {}
        for q in _variants(mention, None, abbreviations=True):
            if not q or q in _GENERIC_LANDMARK:
                continue
            scorer = fuzz.WRatio if len(q) > 4 else fuzz.ratio
            hits = dict(self._extract("place", q, scorer, 25, cutoff))
            cq = _core(q) if _has_head(q) else ""
            if cq:
                # The mention starts with a head word ("سفاره يمن"): also look the rest up on
                # its own, then score every candidate half on the whole name and half on the
                # rest, so a shared "سفاره" cannot carry a match by itself.
                for cj, _ in self._extract("place_core", cq, fuzz.WRatio, 25, cutoff):
                    for j in core_owners[cj].tolist():
                        hits.setdefault(j, scorer(q, keys[j]))
                q_heads = _heads(q)
                hits = {
                    j: (0.5 * full + 0.5 * (fuzz.WRatio(cq, core_of[j]) if core_of[j] else 0.0))
                    * _kind_factor(q_heads, keys[j])
                    for j, full in hits.items()
                }
            q_numbers = _numbers(q)
            for j, score in hits.items():
                # Penalise matches that only share a short word with a long name.
                name = keys[j]
                cover = min(len(q), len(name)) / max(len(q), len(name))
                s = score * (0.85 + 0.15 * cover) * _number_factor(q_numbers, name)
                if s < cutoff * 0.85:
                    continue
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
