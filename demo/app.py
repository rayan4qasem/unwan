"""Unwan demo (Streamlit + pydeck). Runs the pipeline in-process; no API server needed.

pip install -e '.[demo]'
streamlit run demo/app.py
"""

from __future__ import annotations

import math

import pandas as pd
import pydeck as pdk
import streamlit as st

from unwan.service import Unwan

st.set_page_config(page_title="Unwan | عنوان", page_icon="📍", layout="wide")
st.markdown(
    """<style>
    .rtl {direction: rtl; text-align: right; font-size: 1.05rem}
    textarea {direction: rtl}
    </style>""",
    unsafe_allow_html=True,
)

EXAMPLES = [
    "حي اليرموك ورا الدريس، عمارة 12 الدور الثاني",
    "As Sahafah, opposite Al Rajhi bank, villa with black gate",
    "حطين جنب ستاربكس، شقة 4",
    "fe 7ay al yarmook gonb al drees, call me when u arrive",
    "اشبيلية مقابل محطة الدريس ثاني شارع يمين",
]
LABEL_COLOURS = {
    "DISTRICT": "#1f77b4",
    "STREET": "#2ca02c",
    "LANDMARK": "#d62728",
    "SPATIAL_REL": "#9467bd",
    "ORDINAL": "#8c564b",
    "SIDE": "#8c564b",
    "BUILDING_NO": "#ff7f0e",
    "UNIT": "#ff7f0e",
    "DESCRIPTOR": "#7f7f7f",
    "INSTRUCTION": "#7f7f7f",
    "CITY": "#17becf",
    "SHORT_CODE": "#bcbd22",
    "POSTCODE": "#bcbd22",
}


@st.cache_resource(show_spinner="Loading gazetteer and models…")
def engine() -> Unwan:
    return Unwan.load()


def highlight(text: str, spans: list[dict]) -> str:
    out, pos = [], 0
    for s in sorted(spans, key=lambda s: s["start"]):
        out.append(text[pos : s["start"]])
        c = LABEL_COLOURS.get(s["label"], "#444")
        out.append(
            f'<span style="background:{c}22;border-bottom:2px solid {c};padding:0 2px" '
            f'title="{s["label"]}">{text[s["start"] : s["end"]]}<sub style="color:{c};font-size:.6em"> {s["label"]}</sub></span>'
        )
        pos = s["end"]
    out.append(text[pos:])
    return '<div class="rtl">' + "".join(out) + "</div>"


def _zoom(radius_m: float) -> float:
    # fit roughly three radii across the map
    return max(11.0, min(17.0, 16.2 - math.log2(max(radius_m, 30.0) / 100.0)))


def show_map(res: dict) -> None:
    layers = []
    if res.get("heatmap"):
        layers.append(
            pdk.Layer(
                "HeatmapLayer",
                pd.DataFrame(res["heatmap"]),
                get_position="[lon, lat]",
                get_weight="p",
                radius_pixels=40,
                opacity=0.5,
            )
        )
    point = pd.DataFrame([{"lon": res["lon"], "lat": res["lat"], "r": res["radius_m"]}])
    layers.append(
        pdk.Layer(
            "ScatterplotLayer",
            point,
            get_position="[lon, lat]",
            get_radius="r",
            get_fill_color=[30, 110, 220, 40],
            get_line_color=[30, 110, 220],
            stroked=True,
            line_width_min_pixels=2,
        )
    )
    layers.append(
        pdk.Layer(
            "ScatterplotLayer",
            point,
            get_position="[lon, lat]",
            get_radius=12,
            get_fill_color=[220, 30, 30],
        )
    )
    st.pydeck_chart(
        pdk.Deck(
            layers=layers,
            map_style=None,
            initial_view_state=pdk.ViewState(
                longitude=res["lon"], latitude=res["lat"], zoom=_zoom(res["radius_m"])
            ),
        )
    )


st.title("Unwan · عنوان")
st.caption(
    "Messy Saudi delivery address → a point, an uncertainty radius, a calibrated confidence, "
    "and one clarifying question when unsure. Riyadh, built on Overture Maps data."
)

u = engine()
col1, col2 = st.columns([2, 3])
with col1:
    choice = st.selectbox("Try an example", ["(type your own)", *EXAMPLES])
    text = st.text_area(
        "Address as the customer wrote it",
        value="" if choice.startswith("(") else choice,
        height=110,
    )
    pin_on = st.checkbox("Customer also sent a map pin")
    pin = None
    if pin_on:
        c1, c2 = st.columns(2)
        pin = (
            c1.number_input("pin lon", value=46.6753, format="%.5f"),
            c2.number_input("pin lat", value=24.7136, format="%.5f"),
        )
    go = st.button("Resolve", type="primary", disabled=not text.strip())

if go:
    st.session_state["res"] = u.resolve(text, pin=pin, heatmap=True)
    st.session_state["text"] = text

res = st.session_state.get("res")
if res:
    with col1:
        st.markdown(
            highlight(st.session_state["text"], res["parse"]["spans"]), unsafe_allow_html=True
        )
        m1, m2, m3 = st.columns(3)
        m1.metric("Confidence", f"{res['confidence']:.0%}")
        m2.metric("Radius (80%)", f"{res['radius_m']:.0f} m")
        m3.metric("District", (res.get("district") or {}).get("name_ar") or "—")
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
                upd["parse"] = res["parse"]
                upd["heatmap"] = None
                st.session_state["res"] = upd
                st.rerun()
        with st.expander("Evidence"):
            st.json(res["evidence"])
        st.caption(f"{res.get('ms', 0):.0f} ms · lon {res['lon']}, lat {res['lat']}")
    with col2:
        show_map(res)

st.divider()
st.caption(
    "Map data © Overture Maps Foundation contributors (ODbL/CDLA). Addresses in this demo are synthetic."
)
