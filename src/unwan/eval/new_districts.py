"""Does adding the districts Overture lacks help? A test against the official boundaries.

The synthetic sets and the challenge set name only the 68 Overture districts, so they cannot
show what the OpenStreetMap districts (``unwan.geo.osm_districts``) add. This test writes
addresses for buildings in the *other* official districts:

1. The official boundaries (``unwan.geo.official``, GPL-2.0, downloaded locally and never
   committed) say which district each building is in. Only districts whose name is not an
   Overture district are used. OpenStreetMap's Riyadh districts turn out to follow these
   boundaries almost exactly (median overlap 0.99), so this test cannot tell whether the
   boundaries are right; it measures what knowing the districts people name is worth.
2. Up to ``--per-district`` buildings per such district get an address from the synthetic
   generator that names that official district (plus, as usual, a street and landmarks).
3. Each address is resolved with and without the OpenStreetMap districts, from gold spans and
   from CRF parses. The error is measured to the building itself, which neither boundary set
   decides. ("Point in the named district" is partly circular for the reason above.)

Only the scores are written (``reports/new_districts``); the addresses, being derived from the
GPL boundaries, go to ``data/official/`` (ignored by git).

    python -m unwan.geo.official --city riyadh      # once: the official boundaries
    python -m unwan.eval.new_districts
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import random
from multiprocessing import Pool
from typing import Any

import numpy as np
import shapely
from shapely import STRtree
from shapely.geometry import box

from unwan.config import CITIES, DATA, REPORTS
from unwan.schema import Example, write_jsonl

log = logging.getLogger(__name__)
_W: dict[str, Any] = {}
SETUPS = ("overture", "overture+osm")


def build_examples(city: str, per_district: int, seed: int) -> list[tuple[Example, dict[str, Any]]]:
    """Addresses for buildings in official districts that are not Overture districts."""
    from unwan.geo import official
    from unwan.geo.gazetteer import Gazetteer, _clean_district
    from unwan.geo.osm_districts import is_known
    from unwan.synth.generator import Generator
    from unwan.text.normalize import match_key

    g = Gazetteer.load(city)
    base = g.districts.iloc[g.base_district_ids]
    known = [match_key(v) for v in base["name_ar"].dropna()]
    osm = g.districts.drop(index=g.base_district_ids)
    osm_keys = set(osm["key"])

    off = official.load(city)
    off["name_ar"] = [_clean_district(v, "ar") for v in off["name_ar"]]
    off["name_en"] = [_clean_district(v, "en") for v in off["name_en"]]
    off = off[off["name_ar"].notna()].reset_index(drop=True)
    off["key"] = off["name_ar"].map(match_key)
    off["geom_xy"] = list(g.proj.geom_to_xy(off["geom"].values))
    city_xy = g.proj.geom_to_xy(box(*CITIES[city]["bbox"]))
    inside = shapely.contains(city_xy, shapely.point_on_surface(off["geom_xy"].values))
    new = off[inside & ~off["key"].map(lambda k: is_known(k, known))].reset_index(drop=True)
    log.info(
        "%d official districts in the city box, %d not in Overture", int(inside.sum()), len(new)
    )

    pts = shapely.points(g.buildings["x"].values, g.buildings["y"].values)
    bi, di = STRtree(list(new["geom_xy"].values)).query(pts, predicate="within")
    rng = random.Random(seed)
    gen = Generator(g, seed=seed)
    out: list[tuple[Example, dict[str, Any]]] = []
    for d, row in new.iterrows():
        cand = sorted(bi[di == d].tolist())
        for k in rng.sample(cand, min(per_district, len(cand))):
            ex = gen.example(
                len(out), building=int(k), district_names=(row["name_ar"], row["name_en"])
            )
            if ex is None:
                continue
            ex.id = f"newdist-{len(out):04d}"
            ex.meta.update(official_district=row["name_ar"], in_osm=row["key"] in osm_keys)
            out.append((ex, {"district": int(d), "in_osm": row["key"] in osm_keys}))
    _W["official_geoms"] = list(new["geom_xy"].values)
    return out


def _init(city: str, geoms_wkb: list[bytes]) -> None:
    from unwan.geo.gazetteer import Gazetteer
    from unwan.parse.features import Lexicons
    from unwan.resolve.fusion import Resolver
    from unwan.service import load_parser

    g = Gazetteer.load(city)
    g_base = dataclasses.replace(
        g, districts=g.districts.iloc[g.base_district_ids].copy(), _cache={}
    )
    _W["g"] = g
    _W["r"] = {"overture": Resolver(g_base), "overture+osm": Resolver(g)}
    _W["crf"] = load_parser("crf", Lexicons.load())
    _W["geoms"] = shapely.from_wkb(geoms_wkb)


def _one(args: tuple[dict[str, Any], int]) -> dict[str, Any]:
    from unwan.parse.structure import to_structure

    exd, d = args
    ex = Example.model_validate(exd)
    g = _W["g"]
    tx, ty = (float(v[0]) for v in g.proj.to_xy([ex.lon], [ex.lat]))
    out: dict[str, Any] = {"id": ex.id}
    for source in ("gold", "crf"):
        spans = ex.spans if source == "gold" else _W["crf"].spans(ex.text)
        parsed = to_structure(ex.text, spans)
        for setup in SETUPS:
            res = _W["r"][setup].resolve(parsed)
            out[f"{source}/{setup}"] = {
                "error": float(np.hypot(res.x - tx, res.y - ty)),
                "in_district": bool(_W["geoms"][d].contains(shapely.Point(res.x, res.y))),
                "parsed_district": parsed.district,
            }
    return out


def summarize(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    err = np.array([r[key]["error"] for r in rows])
    if not len(err):
        return {"n": 0}
    return {
        "n": len(err),
        "median_error_m": round(float(np.median(err)), 1),
        "acc_150m": round(float((err <= 150).mean()), 3),
        "acc_500m": round(float((err <= 500).mean()), 3),
        "acc_1000m": round(float((err <= 1000).mean()), 3),
        "in_named_district": round(float(np.mean([r[key]["in_district"] for r in rows])), 3),
    }


def to_markdown(res: dict[str, Any]) -> str:
    lines = [
        "| Parses | Districts known | Subset | n | Median error (m) | ≤150 m | ≤500 m | ≤1 km "
        "| Point in the named district |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for key, block in res["results"].items():
        source, setup, subset = key.split("|")
        s = block
        if not s["n"]:
            continue
        lines.append(
            f"| {source} | {setup} | {subset} | {s['n']} | {s['median_error_m']} | "
            f"{s['acc_150m']:.2f} | {s['acc_500m']:.2f} | {s['acc_1000m']:.2f} | "
            f"{s['in_named_district']:.2f} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--city", default="riyadh", choices=sorted(CITIES))
    ap.add_argument("--per-district", type=int, default=8)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    pairs = build_examples(args.city, args.per_district, args.seed)
    examples = [ex for ex, _ in pairs]
    local = DATA / "official" / "new_districts.jsonl"  # derived from GPL data: not committed
    local.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(local, examples)
    log.info(
        "%d addresses in %d districts -> %s",
        len(examples),
        len({m["district"] for _, m in pairs}),
        local,
    )

    geoms = shapely.to_wkb(np.array(_W["official_geoms"], dtype=object)).tolist()
    jobs = [(ex.model_dump(), m["district"]) for ex, m in pairs]
    with Pool(args.workers, initializer=_init, initargs=(args.city, geoms)) as pool:
        rows = pool.map(_one, jobs, chunksize=4)
    in_osm = {ex.id: m["in_osm"] for ex, m in pairs}

    results: dict[str, Any] = {}
    for source in ("gold", "crf"):
        for setup in SETUPS:
            for subset, sel in (
                ("all", rows),
                ("district in OSM", [r for r in rows if in_osm[r["id"]]]),
                ("district not in OSM", [r for r in rows if not in_osm[r["id"]]]),
            ):
                results[f"{source}|{setup}|{subset}"] = summarize(sel, f"{source}/{setup}")
    report = {
        "n_addresses": len(rows),
        "n_districts": len({m["district"] for _, m in pairs}),
        "n_districts_in_osm": len({m["district"] for _, m in pairs if m["in_osm"]}),
        "per_district": args.per_district,
        "seed": args.seed,
        "results": results,
    }
    out = REPORTS / "new_districts"
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out / "results.md").write_text(to_markdown(report), encoding="utf-8")
    print(to_markdown(report))


if __name__ == "__main__":
    main()
