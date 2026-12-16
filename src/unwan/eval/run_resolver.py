"""End-to-end evaluation: parse -> resolve -> calibrate -> clarify, against baselines.

    python -m unwan.eval.run_resolver --n-val 600 --n-test 800

Writes reports/resolver/results.json and results.md, and saves models/calibrator.pkl.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np

from unwan.confidence.calibrate import FOUND_M, Calibrator, coverage_curve, ece
from unwan.config import MODELS, REPORTS, gold_dir, processed_dir
from unwan.schema import Example, read_examples

log = logging.getLogger(__name__)
_W: dict[str, Any] = {}


def _init(parsers: list[str], calibrator: str | None) -> None:
    import torch

    torch.set_num_threads(1)
    from unwan.confidence.clarify import Clarifier
    from unwan.geo.gazetteer import Gazetteer
    from unwan.parse.features import Lexicons
    from unwan.resolve.fusion import Resolver

    g = Gazetteer.load()
    _W["g"] = g
    _W["r"] = Resolver(g)
    _W["clarifier"] = Clarifier(_W["r"])
    _W["cal"] = Calibrator.load(Path(calibrator)) if calibrator else Calibrator()
    lex = Lexicons.load()
    _W["parsers"] = {}
    for name in parsers:
        if name == "crf":
            from unwan.parse.crf import CRFParser

            _W["parsers"][name] = CRFParser.load(MODELS / "crf.pkl", lex)
        elif name == "bilstm_crf":
            from unwan.parse.neural import NeuralParser

            _W["parsers"][name] = NeuralParser.load(MODELS / "bilstm_crf", lex)


def _one(args: tuple[dict[str, Any], str, bool]) -> dict[str, Any]:
    from unwan.parse.structure import to_structure
    from unwan.resolve.baselines import best_landmark, district_centroid

    exd, source, clarify = args
    ex = Example.model_validate(exd)
    g, r = _W["g"], _W["r"]
    spans = ex.spans if source == "gold" else _W["parsers"][source].spans(ex.text)
    parsed = to_structure(ex.text, spans)
    tx, ty = (float(v[0]) for v in g.proj.to_xy([ex.lon], [ex.lat]))
    res = r.resolve(parsed, keep_grid=clarify)
    feats = res.features()
    res.confidence = float(_W["cal"].predict(feats[None])[0])
    err = float(np.hypot(res.x - tx, res.y - ty))
    dc = district_centroid(r, parsed)
    bl = best_landmark(r, parsed)
    out: dict[str, Any] = {
        "id": ex.id,
        "error": err,
        "radius": res.radius_m,
        "features": feats.tolist(),
        "confidence": res.confidence,
        "in_radius": err <= res.radius_m,
        "baseline_district": float(np.hypot(dc.x - tx, dc.y - ty)),
        "baseline_landmark": float(np.hypot(bl.x - tx, bl.y - ty)),
        "true_xy": [tx, ty],
        "pred_xy": [res.x, res.y],
        "district_xy": [dc.x, dc.y],
        "landmark_xy": [bl.x, bl.y],
        "district_id": ex.district_id,
        "persona": ex.meta.get("persona"),
        "n_clues": len(ex.clues),
        "relations": [c.relation for c in ex.clues],
    }
    if clarify:
        cl = _W["clarifier"]
        out["asked"] = False
        out["error_after"] = err
        out["after_xy"] = [res.x, res.y]
        out["error_after2"] = err
        if cl.should_ask(res):
            q = cl.best_question(res)
            if q is not None:
                ans = cl.simulate_answer(q, tx, ty)
                x, y, _ = cl.update(res, q, ans)
                out.update(
                    asked=True,
                    question=q.text_en,
                    question_ar=q.text_ar,
                    answer_yes=ans,
                    error_after=float(np.hypot(x - tx, y - ty)),
                    after_xy=[x, y],
                    error_after2=float(np.hypot(x - tx, y - ty)),
                )
                # a second question, on the updated posterior (the grid was updated in place)
                q2 = cl.best_question(res)
                if q2 is not None:
                    x2, y2, _ = cl.update(res, q2, cl.simulate_answer(q2, tx, ty))
                    out["error_after2"] = float(np.hypot(x2 - tx, y2 - ty))
    return out


def run(
    examples: list[Example],
    source: str,
    parsers: list[str],
    calibrator: str | None,
    clarify: bool,
    workers: int,
) -> list[dict[str, Any]]:
    jobs = [(ex.model_dump(), source, clarify) for ex in examples]
    with Pool(workers, initializer=_init, initargs=(parsers, calibrator)) as pool:
        return pool.map(_one, jobs, chunksize=4)


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    e = np.array([r["error"] for r in rows])
    out: dict[str, Any] = {
        "n": len(rows),
        "median_error_m": round(float(np.median(e)), 1),
        "acc_50m": round(float((e <= 50).mean()), 3),
        "acc_100m": round(float((e <= 100).mean()), 3),
        "acc_150m": round(float((e <= 150).mean()), 3),
        "acc_250m": round(float((e <= 250).mean()), 3),
        "acc_500m": round(float((e <= 500).mean()), 3),
        "median_radius_m": round(float(np.median([r["radius"] for r in rows])), 1),
        "truth_inside_80pct_radius": round(float(np.mean([r["in_radius"] for r in rows])), 3),
    }
    for b in ("baseline_district", "baseline_landmark"):
        be = np.array([r[b] for r in rows])
        out[b] = {
            "median_error_m": round(float(np.median(be)), 1),
            "acc_100m": round(float((be <= 100).mean()), 3),
            "acc_150m": round(float((be <= 150).mean()), 3),
            "acc_500m": round(float((be <= 500).mean()), 3),
        }
    prob = np.array([r["confidence"] for r in rows])
    found = e <= FOUND_M
    err, table = ece(prob, found)
    out["calibration"] = {
        "ece": round(err, 4),
        "reliability": table,
        "coverage": coverage_curve(prob, found),
    }
    if rows and "asked" in rows[0]:
        asked = [r for r in rows if r["asked"]]
        after = np.array([r["error_after"] for r in rows])
        out["clarification"] = {
            "asked_share": round(len(asked) / len(rows), 3),
            "acc_150m_before": round(float(found.mean()), 3),
            "acc_150m_after": round(float((after <= FOUND_M).mean()), 3),
            "acc_150m_before_on_asked": round(
                float(np.mean([r["error"] <= FOUND_M for r in asked])), 3
            )
            if asked
            else None,
            "acc_150m_after_on_asked": round(
                float(np.mean([r["error_after"] <= FOUND_M for r in asked])), 3
            )
            if asked
            else None,
            "acc_150m_after_two": round(
                float((np.array([r["error_after2"] for r in rows]) <= FOUND_M).mean()), 3
            ),
            "median_error_after_m": round(float(np.median(after)), 1),
            "example_questions": [r["question"] for r in asked[:5]],
        }
    rel_groups: dict[str, list[float]] = {}
    for r in rows:
        for rel in set(r["relations"]) or {"no_landmark"}:
            rel_groups.setdefault(rel, []).append(r["error"])
    out["by_relation"] = {
        k: {
            "n": len(v),
            "median_error_m": round(float(np.median(v)), 1),
            "acc_150m": round(float(np.mean(np.array(v) <= FOUND_M)), 3),
        }
        for k, v in sorted(rel_groups.items())
    }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-val", type=int, default=600)
    ap.add_argument("--n-test", type=int, default=800)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--parsers", nargs="+", default=["crf", "bilstm_crf"])
    ap.add_argument("--primary", default="bilstm_crf")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    rng = random.Random(0)
    d = processed_dir("riyadh") / "synth"
    val = rng.sample(list(read_examples(d / "val.jsonl")), args.n_val)
    test = rng.sample(list(read_examples(d / "test.jsonl")), args.n_test)
    challenge = list(read_examples(gold_dir() / "challenge.jsonl"))

    log.info("calibration pass on %d validation addresses (%s parses)", len(val), args.primary)
    rows = run(val, args.primary, args.parsers, None, False, args.workers)
    X = np.array([r["features"] for r in rows])
    y = np.array([r["error"] <= FOUND_M for r in rows])
    cal_path = MODELS / "calibrator.pkl"
    Calibrator().fit(X, y).save(cal_path)

    results: dict[str, Any] = {"found_threshold_m": FOUND_M}
    for name, ds in (("challenge", challenge), ("test", test)):
        for source in ["gold", *args.parsers]:
            log.info("%s / %s parses", name, source)
            rows = run(
                ds, source, args.parsers, str(cal_path), source == args.primary, args.workers
            )
            results[f"{name}/{source}"] = summarize(rows)
            if source == args.primary:
                Path(REPORTS / "resolver").mkdir(parents=True, exist_ok=True)
                (REPORTS / "resolver" / f"rows_{name}.jsonl").write_text(
                    "\n".join(
                        json.dumps(
                            {k: v for k, v in r.items() if k != "features"}, ensure_ascii=False
                        )
                        for r in rows
                    )
                )
    out = REPORTS / "resolver"
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    (out / "results.md").write_text(to_markdown(results, args.primary))
    print(to_markdown(results, args.primary))


def to_markdown(results: dict[str, Any], primary: str) -> str:
    lines = [
        "| Set / parses | Method | Median error (m) | ≤100 m | ≤150 m | ≤500 m |",
        "|---|---|---|---|---|---|",
    ]
    for key, r in results.items():
        if not isinstance(r, dict) or "median_error_m" not in r:
            continue
        lines.append(
            f"| {key} | Unwan fusion | {r['median_error_m']} | {r['acc_100m']:.2f} | {r['acc_150m']:.2f} | {r['acc_500m']:.2f} |"
        )
        for b, label in (
            ("baseline_district", "district centre"),
            ("baseline_landmark", "best landmark"),
        ):
            bb = r[b]
            lines.append(
                f"| {key} | {label} | {bb['median_error_m']} | {bb['acc_100m']:.2f} | {bb['acc_150m']:.2f} | {bb['acc_500m']:.2f} |"
            )
    lines += [
        "",
        "| Set | ECE | truth inside 80% radius | asked | ≤150 m: before → 1 question → 2 questions |",
        "|---|---|---|---|---|",
    ]
    for key, r in results.items():
        if isinstance(r, dict) and "clarification" in r:
            c = r["clarification"]
            lines.append(
                f"| {key} | {r['calibration']['ece']:.3f} | {r['truth_inside_80pct_radius']:.2f} | "
                f"{c['asked_share']:.0%} | {c['acc_150m_before']:.2f} → {c['acc_150m_after']:.2f} → {c['acc_150m_after_two']:.2f} |"
            )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
