"""Build the synthetic dataset: generate, add noise, de-duplicate, split by district."""

from __future__ import annotations

import argparse
import json
import logging
import random
from collections import Counter
from pathlib import Path

from datasketch import MinHash, MinHashLSH

from unwan.config import processed_dir
from unwan.geo.gazetteer import Gazetteer
from unwan.schema import Example, write_jsonl
from unwan.synth.generator import Generator
from unwan.synth.noise import add_noise
from unwan.text.normalize import normalize

log = logging.getLogger(__name__)

SPLIT_FRACTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}


def district_split(district_ids: list[int], seed: int = 13) -> dict[int, str]:
    """Assign whole districts to train/val/test, so test districts are never seen in training."""
    ids = sorted(set(district_ids))
    random.Random(seed).shuffle(ids)
    n = len(ids)
    n_train = round(n * SPLIT_FRACTIONS["train"])
    n_val = round(n * SPLIT_FRACTIONS["val"])
    out = {}
    for i, d in enumerate(ids):
        out[d] = "train" if i < n_train else ("val" if i < n_train + n_val else "test")
    return out


def _minhash(text: str, k: int = 4) -> MinHash:
    t = normalize(text).text
    m = MinHash(num_perm=64, seed=1)
    for i in range(max(1, len(t) - k + 1)):
        m.update(t[i : i + k].encode("utf-8"))
    return m


def dedupe(examples: list[Example], threshold: float = 0.9) -> list[Example]:
    lsh = MinHashLSH(threshold=threshold, num_perm=64)
    kept: list[Example] = []
    for ex in examples:
        mh = _minhash(ex.text)
        if lsh.query(mh):
            continue
        lsh.insert(ex.id, mh)
        kept.append(ex)
    return kept


def build(
    n: int = 40_000,
    seed: int = 7,
    noise_rate: float = 0.65,
    city: str = "riyadh",
    out_dir: Path | None = None,
) -> dict[str, int]:
    g = Gazetteer.load(city)
    gen = Generator(g, seed=seed)
    rng = random.Random(seed + 1)
    examples: list[Example] = []
    for i in range(n):
        ex = gen.example(i)
        if ex is None:
            continue
        if rng.random() < noise_rate:
            ex = add_noise(ex, rng, strength=rng.uniform(0.6, 1.6))
        else:
            ex.meta["noise"] = []
        examples.append(ex)
    before = len(examples)
    examples = dedupe(examples)
    log.info("dedupe: %d -> %d", before, len(examples))
    split_of = district_split(list(g.districts["district_id"].iloc[g.base_district_ids]))
    by_split: dict[str, list[Example]] = {s: [] for s in SPLIT_FRACTIONS}
    for ex in examples:
        ex.split = split_of[int(ex.district_id or 0)]
        by_split[ex.split].append(ex)
    out = out_dir or processed_dir(city) / "synth"
    counts = {s: write_jsonl(out / f"{s}.jsonl", rows) for s, rows in by_split.items()}
    stats = {
        "generated": before,
        "after_dedupe": len(examples),
        "splits": counts,
        "districts_per_split": {
            s: len({e.district_id for e in rows}) for s, rows in by_split.items()
        },
        "personas": Counter(e.meta["persona"] for e in examples),
        "labels": Counter(sp.label for e in examples for sp in e.spans),
        "relations": Counter(c.relation for e in examples for c in e.clues),
        "noise_ops": Counter(op for e in examples for op in e.meta.get("noise", [])),
        "seed": seed,
    }
    (out / "stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return counts


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n", type=int, default=40_000)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--city", default="riyadh")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    print(build(args.n, args.seed, city=args.city))


if __name__ == "__main__":
    main()
