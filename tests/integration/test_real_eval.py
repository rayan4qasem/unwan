"""The real-address evaluation runs end to end (on challenge rows standing in for survey rows)."""

from __future__ import annotations

from pathlib import Path

import pytest

from unwan import real
from unwan.config import gold_dir, processed_dir
from unwan.schema import read_examples

pytestmark = pytest.mark.integration

if not (processed_dir("riyadh") / "places.parquet").exists():
    pytest.skip("gazetteer not built (make gazetteer)", allow_module_level=True)


def test_evaluate_real(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(real, "REPORTS", tmp_path)
    rows = list(read_examples(gold_dir() / "challenge.jsonl"))[:6]
    for i, ex in enumerate(rows):
        ex.meta = {"verified": i < 4, "script": real.script_of(ex.text), "person": f"p{i % 2}"}
    path = tmp_path / "rows.jsonl"
    real.write_rows(rows, path)
    res = real.evaluate_real(path, parsers=("crf",), workers=1)
    assert (res["n"], res["n_verified"], res["people"]) == (6, 4, 2)
    assert res["real/crf"]["n"] == 6 and res["real/gold"]["n"] == 4
    assert "unlabelled" in res["real/crf"]["by_relation"]
    assert set(res["parser"]) == {"rules", "crf"}
    md = real.to_markdown(res)
    assert "| real/crf |" in md and "| real/gold |" in md
    assert len((tmp_path / "real" / "rows.jsonl").read_text(encoding="utf-8").splitlines()) == 6
