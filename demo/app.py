"""Unwan demo (Streamlit + pydeck). Runs the pipeline in-process; no API server needed.

uv sync --extra demo
streamlit run demo/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

# Streamlit Community Cloud installs demo/requirements.txt but not the package itself
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from common import RTL_CSS, highlight, map_deck

from unwan.service import Unwan

REPO = "https://github.com/rayan4qasem/unwan"
EXAMPLES = [
    "حي اليرموك ورا الدريس، عمارة 12 الدور الثاني",
    "As Sahafah, opposite Al Rajhi bank, villa with black gate",
    "حطين جنب ستاربكس، شقة 4",
    "fe 7ay al yarmook gonb al drees, call me when u arrive",
    "اشبيلية مقابل محطة الدريس ثاني شارع يمين",
]

st.set_page_config(page_title="Unwan | عنوان", page_icon="📍", layout="wide")
st.markdown(RTL_CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading the Riyadh gazetteer and models…")
def engine() -> Unwan:
    return Unwan.load()


with st.sidebar:
    st.header("About")
    st.markdown(
        "Saudi customers often write addresses as directions: *the Yarmouk district, behind "
        "Aldrees, building 12*. Unwan turns that text into a **point**, a **radius** holding 80% "
        "of the probability, a **calibrated confidence** (chance the point is within 150 m of "
        "the door) and, when unsure, **one yes/no question** chosen to remove the most "
        "uncertainty."
    )
    st.markdown(
        "**On the map:** the red dot is the estimate, the blue circle its 80% radius, the heat "
        "its probability. Orange dots are every place the landmark could mean; green lines are "
        "matched streets; the blue outline is the district."
    )
    st.markdown(
        f"[Code and design]({REPO}) · [Results]({REPO}#results) · "
        f"[Limitations]({REPO}#limitations-read-these)"
    )
    st.caption(
        "Riyadh only. Evaluated on synthetic addresses and an AI-written challenge set, not yet "
        "on addresses from real customers. Map data © Overture Maps Foundation and "
        "OpenStreetMap contributors."
    )

st.title("Unwan · عنوان")
st.caption(
    "Messy Saudi delivery address → point, radius, confidence, and one question when unsure."
)

u = engine()
col1, col2 = st.columns([2, 3])
with col1:
    choice = st.selectbox("Try an example", ["(type your own)", *EXAMPLES])
    text = st.text_area(
        "Address as the customer wrote it (Arabic, English or Arabizi)",
        value="" if choice.startswith("(") else choice,
        height=110,
    )
    pin = None
    if st.checkbox("Customer also sent a map pin"):
        c1, c2 = st.columns(2)
        pin = (
            c1.number_input("pin lon", value=46.6753, format="%.5f"),
            c2.number_input("pin lat", value=24.7136, format="%.5f"),
        )
    go = st.button("Resolve", type="primary", disabled=not text.strip())

if go:
    st.session_state["res"] = u.resolve(text, pin=pin, heatmap=True)
    st.session_state["text"], st.session_state["pin"] = text, pin

res = st.session_state.get("res")
if res:
    with col1:
        st.markdown(
            highlight(st.session_state["text"], res["parse"]["spans"]), unsafe_allow_html=True
        )
        m1, m2 = st.columns(2)
        m1.metric("Confidence", f"{res['confidence']:.0%}", help="P(within 150 m of the door)")
        m2.metric("Radius (80%)", f"{res['radius_m']:.0f} m")
        d = res.get("district") or {}
        st.markdown(f"**District:** {d.get('name_ar') or '—'} · {d.get('name_en') or ''}")
        if "clarify" in res:
            q = res["clarify"]
            st.info(f"**{q['text_ar']}**\n\n{q['text_en']}")
            b1, b2 = st.columns(2)
            ans = None
            if b1.button("نعم / Yes"):
                ans = True
            if b2.button("لا / No"):
                ans = False
            if ans is not None:
                upd = u.answer(q["session_id"], ans)
                # the parse and the candidate landmarks do not change with the answer
                st.session_state["res"] = {
                    **upd,
                    "parse": res["parse"],
                    "landmarks": res.get("landmarks"),
                    "answered": f"{q['text_en']} → {'yes' if ans else 'no'}",
                }
                st.rerun()
        if res.get("answered"):
            st.success(f"Updated after your answer: {res['answered']}")
        with st.expander("Evidence"):
            st.json(res["evidence"])
        took = f"{res['ms']:.0f} ms · " if "ms" in res else ""
        st.caption(f"{took}lon {res['lon']}, lat {res['lat']}")
    with col2:
        streets = [
            m["street_id"]
            for e in res["evidence"]
            if e["kind"] == "street"
            for m in e["matches"]
            if "street_id" in m
        ]
        st.pydeck_chart(
            map_deck(
                res["lon"],
                res["lat"],
                res["radius_m"],
                heatmap=res.get("heatmap"),
                landmarks=res.get("landmarks"),
                street_ids=streets,
                district_id=(res.get("district") or {}).get("id"),
                pin=st.session_state.get("pin"),
            ),
            height=560,
        )
