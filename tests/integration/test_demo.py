"""The Streamlit demo and labelling tool run headless (streamlit.testing), with no exceptions."""

from __future__ import annotations

from pathlib import Path

import pytest

from unwan.config import gold_dir, processed_dir
from unwan.schema import read_examples

pytestmark = pytest.mark.integration
st_testing = pytest.importorskip("streamlit.testing.v1")

if not (processed_dir("riyadh") / "places.parquet").exists():
    pytest.skip("gazetteer not built (make gazetteer)", allow_module_level=True)

DEMO = Path(__file__).parents[2] / "demo"


def test_demo_resolves_and_takes_an_answer() -> None:
    at = st_testing.AppTest.from_file(str(DEMO / "app.py"), default_timeout=180).run()
    assert not at.exception
    at.selectbox[0].select(at.selectbox[0].options[1]).run()
    at.button[0].click().run()  # Resolve
    assert not at.exception
    assert [m.label for m in at.metric] == ["Confidence", "Radius (80%)"]
    yes = next(b for b in at.button if "Yes" in b.label)
    yes.click().run()
    assert not at.exception
    assert any("Updated after your answer" in s.value for s in at.success)


def test_label_tool_saves_and_rejects(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from unwan.real import write_rows

    rows = list(read_examples(gold_dir() / "challenge.jsonl"))[:2]
    for ex in rows:
        ex.spans, ex.meta = ex.spans[:1], {"verified": False}  # pre-labels with a span missing
    path = tmp_path / "rows.jsonl"
    write_rows(rows, path)
    monkeypatch.setenv("UNWAN_REAL_FILE", str(path))
    at = st_testing.AppTest.from_file(str(DEMO / "label.py"), default_timeout=120).run()
    assert not at.exception

    at.text_area[0].input(at.text_area[0].value.replace("](", "](BAD", 1)).run()
    assert at.error and at.button[0].disabled  # unknown label: cannot save

    full = rows[0].model_copy(
        update={"spans": next(read_examples(gold_dir() / "challenge.jsonl")).spans}
    )
    from unwan.real import to_markup

    at.text_area[0].input(to_markup(full.text, full.spans)).run()
    at.button[0].click().run()  # save
    at.button[1].click().run()  # reject the second row
    assert not at.exception
    saved = list(read_examples(path))
    assert saved[0].meta["verified"] and saved[0].spans == full.spans
    assert saved[1].meta["rejected"]
