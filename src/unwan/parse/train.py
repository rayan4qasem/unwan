"""Train and evaluate all parsers; write reports/parser/*.json and a markdown summary.

python -m unwan.parse.train            # rules + CRF + BiLSTM-CRF (3 seeds)
"""

from __future__ import annotations

import argparse
import json
import logging
import statistics
from typing import Any

import torch

from unwan.config import MODELS, REPORTS, gold_dir, processed_dir
from unwan.eval.parser_metrics import evaluate
from unwan.parse.base import Parser
from unwan.parse.crf import CRFParser
from unwan.parse.features import Lexicons
from unwan.parse.neural import NeuralParser
from unwan.parse.rules import RuleParser
from unwan.schema import Example, read_examples

log = logging.getLogger(__name__)


def load_sets(city: str = "riyadh") -> dict[str, list[Example]]:
    d = processed_dir(city) / "synth"
    return {
        "train": list(read_examples(d / "train.jsonl")),
        "val": list(read_examples(d / "val.jsonl")),
        "test": list(read_examples(d / "test.jsonl")),
        "challenge": list(read_examples(gold_dir() / "challenge.jsonl")),
    }


def eval_all(parser: Parser, sets: dict[str, list[Example]]) -> dict[str, Any]:
    return {name: evaluate(parser, sets[name]).summary() for name in ("test", "challenge")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--skip-neural", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    torch.set_num_threads(4)
    lex = Lexicons.load()
    sets = load_sets()
    out_dir = REPORTS / "parser"
    out_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}

    log.info("rules baseline")
    results["rules"] = eval_all(RuleParser(lex), sets)

    log.info("CRF on %d examples", len(sets["train"]))
    crf = CRFParser(lex).fit(sets["train"])
    crf.save(MODELS / "crf.pkl")
    results["crf"] = eval_all(crf, sets)

    if not args.skip_neural:
        runs = []
        for seed in range(args.seeds):
            log.info("BiLSTM-CRF seed %d", seed)
            p = NeuralParser(lex)
            info = p.fit(
                sets["train"],
                sets["val"][:2000],
                epochs=args.epochs,
                seed=seed,
                log=lambda r: log.info("%s", r),
            )
            res = eval_all(p, sets)
            res["training"] = info
            runs.append(res)
            if seed == 0 or res["challenge"]["micro"]["f1"] >= max(
                r["challenge"]["micro"]["f1"] for r in runs[:-1]
            ):
                p.save(MODELS / "bilstm_crf")
        results["bilstm_crf"] = runs[0] | {
            "seeds": [{k: r[k]["micro"]["f1"] for k in ("test", "challenge")} for r in runs]
        }
        for split in ("test", "challenge"):
            f1s = [r[split]["micro"]["f1"] for r in runs]
            results["bilstm_crf"][f"{split}_f1_mean"] = round(statistics.mean(f1s), 4)
            results["bilstm_crf"][f"{split}_f1_std"] = round(statistics.pstdev(f1s), 4)

    (out_dir / "results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "results.md").write_text(to_markdown(results), encoding="utf-8")
    print(to_markdown(results))


def to_markdown(results: dict[str, Any]) -> str:
    lines = [
        "| Parser | Synthetic test F1 | Challenge F1 | Challenge exact match | ms / address |",
        "|---|---|---|---|---|",
    ]
    for name, r in results.items():
        t, c = r["test"], r["challenge"]
        tf = f"{t['micro']['f1']:.3f}"
        cf = f"{c['micro']['f1']:.3f}"
        if "test_f1_mean" in r:
            tf = f"{r['test_f1_mean']:.3f} ± {r['test_f1_std']:.3f}"
            cf = f"{r['challenge_f1_mean']:.3f} ± {r['challenge_f1_std']:.3f}"
        lines.append(
            f"| {name} | {tf} | {cf} | {c['exact_match']:.2f} | {c['ms_per_address']:.2f} |"
        )
    lines += [
        "",
        "Per-label F1 on the challenge set:",
        "",
        "| Label | " + " | ".join(results) + " |",
        "|---" * (len(results) + 1) + "|",
    ]
    labels = sorted({lab for r in results.values() for lab in r["challenge"]["per_label"]})
    for lab in labels:
        row = [
            f"{r['challenge']['per_label'].get(lab, {}).get('f1', 0):.2f}" for r in results.values()
        ]
        sup = next(
            r["challenge"]["per_label"].get(lab, {}).get("support", 0) for r in results.values()
        )
        lines.append(f"| {lab} ({sup}) | " + " | ".join(row) + " |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
