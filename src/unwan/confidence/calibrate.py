"""Calibrated confidence: P(the driver finds the address | resolver output).

"Found" means the predicted point is within ``FOUND_M`` metres of the true location. A small
logistic regression maps the resolver's own signals (mass of the best mode, uncertainty radius,
how many clues matched, ...) to that probability. It is fitted on the synthetic *validation*
districts and checked on test districts and the challenge set with the expected calibration
error (ECE) and reliability tables.
"""

from __future__ import annotations

import itertools
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FOUND_M = 150.0


@dataclass
class Calibrator:
    model: object | None = None

    def fit(self, features: np.ndarray, found: np.ndarray) -> Calibrator:
        self.model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        self.model.fit(features, found.astype(int))  # type: ignore[attr-defined]
        return self

    def predict(self, features: np.ndarray) -> np.ndarray:
        if self.model is None:
            return np.clip(features[:, 0], 0, 1)
        return self.model.predict_proba(np.atleast_2d(features))[:, 1]  # type: ignore[attr-defined]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(pickle.dumps(self.model))

    @classmethod
    def load(cls, path: Path) -> Calibrator:
        return cls(pickle.loads(path.read_bytes())) if path.exists() else cls()


def ece(prob: np.ndarray, found: np.ndarray, bins: int = 10) -> tuple[float, list[dict[str, Any]]]:
    """Expected calibration error and the reliability table behind it."""
    edges = np.linspace(0, 1, bins + 1)
    table = []
    total = 0.0
    for lo, hi in itertools.pairwise(edges):
        sel = (prob >= lo) & (prob < hi if hi < 1 else prob <= hi)
        if not sel.any():
            continue
        conf, acc = float(prob[sel].mean()), float(found[sel].mean())
        total += sel.mean() * abs(conf - acc)
        table.append(
            {
                "bin": f"{lo:.1f}-{hi:.1f}",
                "n": int(sel.sum()),
                "confidence": round(conf, 3),
                "accuracy": round(acc, 3),
            }
        )
    return float(total), table


def coverage_curve(prob: np.ndarray, found: np.ndarray) -> list[dict[str, float]]:
    """Accuracy when only the most confident x% of addresses are auto-accepted."""
    order = np.argsort(-prob)
    out = []
    for cov in (0.2, 0.4, 0.6, 0.8, 1.0):
        k = max(1, round(cov * len(order)))
        out.append(
            {
                "coverage": cov,
                "accuracy": round(float(found[order[:k]].mean()), 3),
                "threshold": round(float(prob[order[k - 1]]), 3),
            }
        )
    return out
