"""Sample real building points (val/test districts only) and print their true context.

Used once to write the hand-written challenge set: a person reads each context and writes
an address in their own words, marking entities inline. See data/gold/README.md.
"""

from __future__ import annotations

import json
import random
import sys

import numpy as np

from unwan.geo.gazetteer import Gazetteer
from unwan.synth.dataset import district_split
from unwan.synth.generator import Generator


def main(n: int = 130, seed: int = 2024) -> None:
    g = Gazetteer.load()
    split = district_split(list(g.districts["district_id"]))
    allowed = {d for d, s in split.items() if s in ("val", "test")}
    gen = Generator(g, seed=seed)
    rng = random.Random(seed)
    b = g.buildings[g.buildings["district_id"].isin(allowed)].reset_index(drop=True)
    out = []
    while len(out) < n:
        k = rng.randrange(len(b))
        x, y, did = float(b.at[k, "x"]), float(b.at[k, "y"]), int(b.at[k, "district_id"])
        opts = gen._landmark_options(x, y)
        sidx = gen._nearest_street(x, y)
        if not opts and rng.random() < 0.7:
            continue
        lms = []
        seen = set()
        rng.shuffle(opts)
        for pidx, rel, s in sorted(opts, key=lambda o: o[1] == "near"):
            if pidx in seen or len(lms) >= 2:
                continue
            seen.add(pidx)
            p = g.places.iloc[pidx]
            lms.append(
                {
                    "place_id": p["place_id"],
                    "rel": rel,
                    "street_id": s,
                    "ar": p["name_ar"] if isinstance(p["name_ar"], str) else None,
                    "en": p["name_en"] if isinstance(p["name_en"], str) else None,
                    "dist": round(float(np.hypot(p["x"] - x, p["y"] - y))),
                }
            )
        st = g.streets.iloc[sidx] if sidx is not None else None
        out.append(
            {
                "i": len(out),
                "lon": round(float(b.at[k, "lon"]), 6),
                "lat": round(float(b.at[k, "lat"]), 6),
                "district_id": did,
                "district": g.districts.at[did, "name_ar"],
                "district_en": g.districts.at[did, "name_en"],
                "street_id": int(sidx) if sidx is not None else None,
                "street": None if st is None else f"{st['kind']} {st['name_ar']}",
                "street_en": None if st is None else st["name_en"],
                "landmarks": lms,
            }
        )
    json.dump(out, sys.stdout, ensure_ascii=False, indent=0)


if __name__ == "__main__":
    main()
