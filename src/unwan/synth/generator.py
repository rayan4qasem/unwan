"""Template generator (layer A): realistic addresses with exact labels and true coordinates.

For each example we:

1. pick a real building point in a real district;
2. look up its true context in the gazetteer: nearest street, nearby landmarks and the
   spatial relations ("behind", "opposite", ...) that actually hold for that point;
3. pick a writer persona (formal Arabic, Najdi, Hijazi, English, mixed, Arabizi, terse)
   and phrase a random subset of those facts in that persona's style.

Because the generator writes every entity itself, the character spans are exact.
"""

from __future__ import annotations

import random
import re
import string
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from shapely.geometry import Point

from unwan.geo.gazetteer import Gazetteer
from unwan.geo.relations import valid_relations
from unwan.schema import ClueTruth, Example, Span
from unwan.synth import surface as S
from unwan.text.normalize import is_arabic

REL_PREFERENCE = {
    "behind": 0.24,
    "opposite": 0.16,
    "after": 0.14,
    "next_to": 0.18,
    "near": 0.18,
    "corner": 0.05,
    "before": 0.05,
}


@dataclass
class Writer:
    """Accumulates text segments and records labeled spans."""

    parts: list[str] = field(default_factory=list)
    spans: list[Span] = field(default_factory=list)
    pos: int = 0

    def add(self, s: str, label: str | None = None) -> None:
        if not s:
            return
        if label:
            self.spans.append(Span(start=self.pos, end=self.pos + len(s), label=label))
        self.parts.append(s)
        self.pos += len(s)

    def extend(self, segs: list[tuple[str, str | None]]) -> None:
        for s, lab in segs:
            self.add(s, lab)

    @property
    def text(self) -> str:
        return "".join(self.parts)


Segs = list[tuple[str, str | None]]


def _str(v: Any) -> str | None:
    return v if isinstance(v, str) and v.strip() else None


def _wchoice(rng: random.Random, options: list[tuple[str, float]]) -> str:
    return rng.choices([o for o, _ in options], weights=[w for _, w in options])[0]


class Generator:
    def __init__(self, g: Gazetteer, seed: int = 0) -> None:
        self.g = g
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)
        places = g.places
        has_name = places["name_ar"].notna() | places["name_en"].notna()
        # Very short names ("قد") cannot identify anything and make poor landmarks.
        too_short = places["name_ar"].fillna("").str.fullmatch(r"\S{1,2}")
        has_alias = places["aliases"].map(len) > 0  # a bare "مسجد" has none
        # Exits were added after the committed splits were generated; leaving them out keeps
        # `make synth` reproducing those splits exactly.
        not_exit = places["category"] != "exit"
        ok = has_name & has_alias & (places["salience"] >= 0.3) & ~too_short & not_exit
        self.landmark_ok = ok.to_numpy().copy()

    # -- context ------------------------------------------------------------------------

    def _nearest_street(self, x: float, y: float, radius: float = 60.0) -> int | None:
        cand = self.g.streets_near(x, y, radius)
        if len(cand) == 0:
            return None
        p = Point(x, y)
        d = [self.g.streets["geom_xy"].values[c].distance(p) for c in cand]
        return int(cand[int(np.argmin(d))])

    def _landmark_options(self, x: float, y: float) -> list[tuple[int, str, int | None]]:
        idx = [int(i) for i in self.g.places_near(x, y, 450.0) if self.landmark_ok[i]]
        if not idx:
            return []
        sal = self.g.places["salience"].to_numpy()[idx]
        order = np.argsort(-(sal * self.np_rng.uniform(0.5, 1.0, len(idx))))
        out: list[tuple[int, str, int | None]] = []
        for k in order[:10]:
            pidx = idx[k]
            for rel, sidx in valid_relations(self.g, x, y, pidx).items():
                out.append((pidx, rel, sidx))
        return out

    # -- names in a given script --------------------------------------------------------

    def _name(self, ar: str | None, en: str | None, script: str) -> str | None:
        if script == "ar":
            return ar or en
        if script == "en":
            return en or ar
        if script == "arabizi":
            return self._arabizi(en) if en else None
        return ar or en

    def _arabizi(self, en: str) -> str:
        """Lower-cased, with the article as people type it: al / el / il ("7ay el malqa")."""
        art = self.rng.choices(["al ", "el ", "il ", "al-", "el-"], [0.45, 0.35, 0.08, 0.06, 0.06])
        return re.sub(r"\b(?:(?:al|el|ar)[- ]|(?:an|as|ad|at|ash|az)-)(?=\w)", art[0], en.lower())

    def _landmark_surface(self, pidx: int, script: str) -> str:
        row = self.g.places.iloc[pidx]
        aliases = [a for a in row["aliases"] if a]
        want_ar = script == "ar"
        pool = [a for a in aliases if is_arabic(a) == want_ar] or aliases
        name = self.rng.choice(pool)
        words = name.split()
        if len(words) >= 4 and self.rng.random() < 0.4:  # people shorten long names
            name = " ".join(words[: self.rng.randint(2, 3)])
        if script == "arabizi" and is_arabic(name):
            en = _str(row["name_en"])
            name = self._arabizi(en) if en else name
        elif script == "en" and not is_arabic(name) and self.rng.random() < 0.3:
            name = name.lower()
        return name

    # -- component renderers ------------------------------------------------------------

    def district(
        self, did: int, script: str, names: tuple[str | None, str | None] | None = None
    ) -> Segs:
        """The district as written; ``names`` (ar, en) overrides the gazetteer's."""
        row = self.g.districts.iloc[did]
        ar, en = names if names is not None else (_str(row["name_ar"]), _str(row["name_en"]))
        name = self._name(ar, en, script)
        if name is None:
            script, name = "ar", ar or row["name_ar"]
        form = _wchoice(self.rng, S.DISTRICT_FORMS[script if script != "mixed" else "ar"])
        return [(form.format(n=name), "DISTRICT")]

    def street(self, sidx: int, script: str) -> Segs:
        row = self.g.streets.iloc[sidx]
        name = self._name(_str(row["name_ar"]), _str(row["name_en"]), script)
        if name is None or (script in ("en", "arabizi") and is_arabic(name)):
            script, name = "ar", row["name_ar"]
        key = script if script != "mixed" else "ar"
        form = _wchoice(self.rng, S.STREET_FORMS[key])
        is_road_form = form.endswith(("rd", "road"))
        if key == "en" and is_road_form and row["kind"] != "طريق":
            form = "{n} st" if self.rng.random() < 0.5 else "{n} street"
        return [(form.format(n=name, k=row["kind"]), "STREET")]

    def clue(self, pidxs: list[int], rel: str, sidx: int | None, persona: str, script: str) -> Segs:
        """One relation and its landmark(s): "ورا كودو", "قريب هرفي والنهدي"."""
        rel_forms = S.RELATIONS.get(persona) or S.RELATIONS["najdi"]
        if script == "en":
            rel_forms = S.RELATIONS["expat_en"]
        elif script == "arabizi":
            rel_forms = S.RELATIONS["arabizi"]
        key = script if script in ("en", "arabizi") else "ar"
        segs: Segs = [(self.rng.choice(rel_forms[rel]), "SPATIAL_REL"), (" ", None)]
        for n, pidx in enumerate(pidxs):
            name = self._landmark_surface(pidx, script)
            if n:
                join = self.rng.choice(S.LANDMARK_AND[key])
                segs.append((join if name.startswith("ال") else join.rstrip() + " ", None))
            segs.append((name, "LANDMARK"))
        on_street = rel in ("after", "before", "opposite", "corner") and len(pidxs) == 1
        if sidx is not None and on_street and self.rng.random() < 0.55:  # "... على شارع X"
            st = self.street(sidx, key)
            join = self.rng.choice(S.STREET_JOIN[key])
            if join == "ب" and st[0][0].startswith(("شارع", "طريق")):
                segs += [(" ب", None), *st]
            else:
                segs += [(f" {'على' if join == 'ب' else join} ", None), *st]
        if self.rng.random() < 0.08:
            segs.append((" " + self.rng.choice(S.LANDMARK_TRAILERS[key]), None))
        return segs

    def ordinal_side(self, script: str) -> Segs:
        key = script if script in ("en", "arabizi") else "ar"
        side = self.rng.choice(S.SIDES[key])
        head = self.rng.choice(S.HOUSE_HEADS[key])
        if key == "ar":
            if self.rng.random() < 0.6:
                return [
                    (self.rng.choice(S.ORDINALS_AR), "ORDINAL"),
                    (f" {head} ", None),
                    (side, "SIDE"),
                ]
            return [
                (f"{'ال' + head if not head.startswith('ال') else head} ", None),
                (self.rng.choice(S.ORDINALS_AR_FEM), "ORDINAL"),
                (" على ", None),
                (side, "SIDE"),
            ]
        if key == "en":
            return [
                (self.rng.choice(S.ORDINALS_EN), "ORDINAL"),
                (f" {head} on the ", None),
                (side, "SIDE"),
            ]
        return [
            (self.rng.choice(S.ORDINALS_ARABIZI), "ORDINAL"),
            (f" {head} ", None),
            (side, "SIDE"),
        ]

    def building(self, script: str) -> Segs:
        key = script if script in ("en", "arabizi") else "ar"
        form = self.rng.choice(S.BUILDING_FORMS[key])
        return [
            (form.format(v=self.rng.randint(1, 60), b=self.rng.randint(1000, 9999)), "BUILDING_NO")
        ]

    def unit(self, script: str) -> Segs:
        key = script if script in ("en", "arabizi") else "ar"
        form = self.rng.choice(S.UNIT_FORMS[key]).format(
            u=self.rng.randint(1, 30),
            fl=self.rng.choice(S.FLOORS_AR),
            fle=self.rng.choice(S.FLOORS_EN),
            fla=self.rng.choice(S.FLOORS_ARABIZI),
        )
        first, _, second = form.partition("|")
        return [(first, "UNIT")] + ([(" ", None), (second, "UNIT")] if second else [])

    def short_code(self, script: str) -> Segs:
        key = script if script in ("en", "arabizi") else "ar"
        code = (
            "".join(self.rng.choices(string.ascii_uppercase, k=4))
            + f"{self.rng.randint(0, 9999):04d}"
        )
        cue = self.rng.choice(S.SHORT_CODE_CUES[key])
        return ([(cue + " ", None)] if cue else []) + [(code, "SHORT_CODE")]

    def postcode(self, script: str) -> Segs:
        key = script if script in ("en", "arabizi") else "ar"
        label = self.rng.choice(S.POSTCODE_LABELS[key])
        cue = self.rng.choice(S.POSTCODE_CUES[key])
        code = f"{cue} " if cue else ""
        return ([(label + " ", None)] if label else []) + [
            (f"{code}1{self.rng.randint(1000, 4999)}", "POSTCODE")
        ]

    def simple(self, table: dict[str, list[str]], label: str, script: str) -> Segs:
        key = script if script in ("en", "arabizi") else "ar"
        return [(self.rng.choice(table[key]), label)]

    # -- one example --------------------------------------------------------------------

    def example(
        self,
        i: int,
        building: int | None = None,
        district_names: tuple[str | None, str | None] | None = None,
    ) -> Example | None:
        """One address for a random building, or for ``building`` naming ``district_names``.

        With ``district_names`` (used by ``unwan.eval.new_districts``) the address always names
        that district. The defaults draw exactly what they always did, so `make synth` is
        unchanged.
        """
        rng = self.rng
        b = self.g.buildings
        k = int(self.np_rng.integers(len(b))) if building is None else building
        x, y, did = float(b.at[k, "x"]), float(b.at[k, "y"]), int(b.at[k, "district_id"])
        lon, lat = float(b.at[k, "lon"]), float(b.at[k, "lat"])
        persona = rng.choices(list(S.PERSONAS), weights=list(S.PERSONAS.values()))[0]
        script = S.SCRIPT[persona]

        def comp_script() -> str:
            if script == "mixed":
                return rng.choice(["ar", "en"])
            if script == "arabizi":
                return "arabizi" if rng.random() < 0.8 else "en"
            return script

        sidx = self._nearest_street(x, y)
        options = self._landmark_options(x, y)
        terse = persona == "terse"

        geo: list[tuple[str, Segs]] = []
        truth_streets: list[int] = []
        truth_clues: list[ClueTruth] = []
        if district_names is not None or rng.random() < (0.9 if not terse else 0.7):
            geo.append(("district", self.district(did, comp_script(), district_names)))
        if sidx is not None and rng.random() < (0.5 if not terse else 0.3):
            geo.append(("street", self.street(sidx, comp_script())))
            truth_streets.append(sidx)
        n_clues = rng.choices([0, 1, 2], weights=[0.22, 0.58, 0.2])[0] if options else 0
        used: set[int] = set()
        sal = self.g.places["salience"].to_numpy()
        for _ in range(n_clues):
            pool = [o for o in options if o[0] not in used]
            if not pool:
                break
            # Pick the relation type first so rarer ones ("behind", "opposite") are not
            # drowned out by "near", which holds for almost every nearby landmark.
            rels = sorted({o[1] for o in pool})
            rel_pick = rng.choices(rels, weights=[REL_PREFERENCE[r] for r in rels])[0]
            pool = [o for o in pool if o[1] == rel_pick]
            picks = [rng.choices(pool, weights=[sal[o[0]] for o in pool])[0]]
            rel = picks[0][1]
            used.add(picks[0][0])
            # Sometimes a second landmark shares the relation: "قريب هرفي والنهدي".
            same = [o for o in pool if o[0] not in used]
            if n_clues == 2 and same and rng.random() < 0.3:
                picks.append(rng.choices(same, weights=[sal[o[0]] for o in same])[0])
                used.add(picks[1][0])
            csidx = picks[0][2] if len(picks) == 1 else None
            segs = self.clue([o[0] for o in picks], rel, csidx, persona, comp_script())
            if any(lab == "STREET" for _, lab in segs) and csidx is not None:
                truth_streets.append(csidx)
            geo.append(("clue", segs))
            for pidx, _, psidx in picks:
                px, py = float(self.g.places.at[pidx, "x"]), float(self.g.places.at[pidx, "y"])
                truth_clues.append(
                    ClueTruth(
                        relation=rel,
                        place_id=self.g.places.at[pidx, "place_id"],
                        street_id=psidx,
                        distance_m=float(np.hypot(px - x, py - y)),
                    )
                )
            if len(picks) == 2:
                break
        if not geo:
            geo.append(("district", self.district(did, comp_script(), district_names)))

        if rng.random() < 0.65:  # coarse to fine, the usual order
            rank = {"district": 0, "street": 1, "clue": 2}
            geo.sort(key=lambda c: rank[c[0]])
        else:
            rng.shuffle(geo)

        tail: list[tuple[str, Segs]] = []
        if truth_clues and rng.random() < 0.25:
            tail.append(("ordinal", self.ordinal_side(comp_script())))
        if rng.random() < (0.45 if not terse else 0.15):
            tail.append(("building", self.building(comp_script())))
        if rng.random() < 0.12:
            tail.append(("unit", self.unit(comp_script())))
        if rng.random() < 0.06:
            tail.append(("short_code", self.short_code(comp_script())))
        if rng.random() < 0.05:
            tail.append(("postcode", self.postcode(comp_script())))
        if rng.random() < (0.3 if not terse else 0.05):
            tail.append(("descriptor", self.simple(S.DESCRIPTORS, "DESCRIPTOR", comp_script())))
        components = geo + tail
        if rng.random() < (0.3 if not terse else 0.0):
            city = ("city", self.simple(S.CITY_FORMS, "CITY", comp_script()))
            components = [city, *components] if rng.random() < 0.6 else [*components, city]
        if rng.random() < (0.3 if not terse else 0.05):
            components.append(
                ("instruction", self.simple(S.INSTRUCTIONS, "INSTRUCTION", comp_script()))
            )

        w = Writer()
        fill_key = "en" if script == "en" else ("arabizi" if script == "arabizi" else "ar")
        if not terse:
            w.add(rng.choice(S.FILLERS_START[fill_key]))
        seps = S.SEPARATORS[persona]
        for n, (_, segs) in enumerate(components):
            if n:
                w.add(rng.choice(seps))
            w.extend(segs)
        text = w.text
        return Example(
            id=f"syn-{i:06d}",
            text=text,
            spans=w.spans,
            lon=lon,
            lat=lat,
            district_id=did,
            street_ids=sorted(set(truth_streets)),
            clues=truth_clues,
            meta={
                "persona": persona,
                "components": [c for c, _ in components],
                "source": "template",
            },
        )
