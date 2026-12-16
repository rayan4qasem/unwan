"""Label real addresses: correct the pre-labelled spans, one address at a time.

    python -m unwan.real import responses.csv     # first: import the survey export
    streamlit run demo/label.py

Each span is written ``[text](LABEL)``; only the brackets may change, not the words between them.
Saving marks the row verified. The file is rewritten atomically after every save, so stopping at
any point loses nothing. Labels follow docs/annotation_guidelines.md.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import streamlit as st

# Streamlit Community Cloud installs demo/requirements.txt but not the package itself
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from common import LABEL_COLOURS, RTL_CSS, highlight, map_deck

from unwan.real import REAL_FILE, from_markup, to_markup, write_rows
from unwan.schema import read_examples

PATH = Path(os.environ.get("UNWAN_REAL_FILE", REAL_FILE))
GUIDE = "https://github.com/rayan4qasem/unwan/blob/main/docs/annotation_guidelines.md"

st.set_page_config(page_title="Unwan labelling", page_icon="🏷️", layout="wide")
st.markdown(RTL_CSS, unsafe_allow_html=True)

if not PATH.exists():
    st.error(f"No rows at {PATH}. Run `python -m unwan.real import <responses.csv>` first.")
    st.stop()
rows = list(read_examples(PATH))
done = sum(bool(r.meta.get("verified") or r.meta.get("rejected")) for r in rows)

with st.sidebar:
    st.header("Progress")
    st.progress(done / len(rows), text=f"{done} of {len(rows)} done")
    only_todo = st.toggle("Show only rows still to do", value=True)
    order = [
        i
        for i, r in enumerate(rows)
        if not only_todo or not (r.meta.get("verified") or r.meta.get("rejected"))
    ]
    if not order:
        st.success("Every row is labelled or rejected. Next: `python -m unwan.real eval`.")
        st.stop()
    pos = st.session_state.get("pos", 0) % len(order)
    pos = st.number_input("Row", 1, len(order), pos + 1) - 1
    st.markdown("**Labels**")
    st.markdown(
        " ".join(
            f'<span style="border-bottom:2px solid {c};margin-right:6px">{lab}</span>'
            for lab, c in LABEL_COLOURS.items()
        ),
        unsafe_allow_html=True,
    )
    st.markdown(f"[Annotation guidelines]({GUIDE})")

i = order[pos]
ex = rows[i]
st.subheader(
    f"{ex.id} · {ex.meta.get('script', '?')} · {ex.meta.get('place_type') or 'place type not given'}"
)
if ex.meta.get("masked"):
    st.caption("Masked on import: " + ", ".join(ex.meta["masked"]))
col1, col2 = st.columns([3, 2])
with col1:
    markup = st.text_area(
        "Spans: [words](LABEL). Fix the brackets and labels; keep the words.",
        value=to_markup(ex.text, ex.spans),
        height=140,
        key=f"markup-{ex.id}",
    )
    error = None
    try:
        text, spans = from_markup(markup)
    except ValueError as e:
        error, text, spans = str(e), ex.text, ex.spans
    if error:
        st.error(error)
    else:
        st.markdown(highlight(text, [s.model_dump() for s in spans]), unsafe_allow_html=True)
    edited = text != ex.text
    allow_edit = False
    if edited and not error:
        st.warning("The words changed. Only do this to remove personal data (a name, a number).")
        allow_edit = st.checkbox("I removed personal data; keep the edited text")
    c1, c2, c3 = st.columns(3)
    save = c1.button(
        "✓ Save, next", type="primary", disabled=bool(error) or (edited and not allow_edit)
    )
    reject_reason = c3.selectbox(
        "Reject because",
        ["not an address", "not in Riyadh", "location looks wrong", "personal data"],
    )
    reject = c2.button("✗ Reject, next")
    if save or reject:
        if save:
            ex.text, ex.spans = text, spans
            ex.meta.update(
                verified=True, rejected=False, edited=bool(ex.meta.get("edited") or edited)
            )
        else:
            ex.meta.update(rejected=True, reject_reason=reject_reason, verified=False)
        write_rows(rows, PATH)
        st.session_state["pos"] = pos if only_todo else pos + 1  # the row leaves the to-do list
        st.rerun()
with col2:
    if ex.lon is not None and ex.lat is not None:
        st.pydeck_chart(map_deck(ex.lon, ex.lat, 120.0), height=420)
        st.caption(f"Where the respondent says the place is: {ex.lat:.5f}, {ex.lon:.5f}")
