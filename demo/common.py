"""Shared pieces of the demo and the labelling tool: span highlighting and a self-contained map.

The map draws Unwan's own street network, district outline and candidate landmarks from the
processed gazetteer, so it stays readable even where no basemap tiles can be loaded; a free
Carto light basemap is drawn underneath when the browser can reach it.
"""

from __future__ import annotations

import html
import math
from typing import Any

import numpy as np
import pandas as pd
import pydeck as pdk
import shapely
import streamlit as st

from unwan.config import processed_dir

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
RTL_CSS = """<style>
.rtl {direction: rtl; text-align: right; font-size: 1.05rem; line-height: 2.1}
textarea {direction: rtl}
</style>"""
_M_PER_DEG_LAT = 110_574.0
_MAJOR_CLASSES = {"motorway", "trunk", "primary", "secondary"}
_MAJOR = {"color": [125, 125, 125], "width": 7}
_MINOR = {"color": [175, 175, 175], "width": 3}


def highlight(text: str, spans: list[dict[str, Any]]) -> str:
    """The address with each labelled span underlined in its label's colour (escaped HTML)."""
    out, pos = [], 0
    for s in sorted(spans, key=lambda s: s["start"]):
        out.append(html.escape(text[pos : s["start"]]))
        c = LABEL_COLOURS.get(s["label"], "#444")
        out.append(
            f'<span style="background:{c}22;border-bottom:2px solid {c};padding:0 2px" '
            f'title="{s["label"]}">{html.escape(text[s["start"] : s["end"]])}'
            f'<sub style="color:{c};font-size:.6em"> {s["label"]}</sub></span>'
        )
        pos = s["end"]
    out.append(html.escape(text[pos:]))
    return '<div class="rtl">' + "".join(out) + "</div>"


@st.cache_resource(show_spinner=False)
def _base() -> dict[str, Any]:
    d = processed_dir("riyadh")
    streets = pd.read_parquet(d / "streets.parquet", columns=["name_ar", "name_en", "road_class"])
    geoms = shapely.from_wkb(
        pd.read_parquet(d / "streets.parquet", columns=["geometry"])["geometry"]
    )
    districts = pd.read_parquet(d / "districts.parquet", columns=["geometry"])
    return {
        "streets": streets,
        "street_geoms": geoms,
        "tree": shapely.STRtree(geoms),
        # territories are unions of 100 m cells; smooth the steps for display (~70 m)
        "districts": shapely.simplify(shapely.from_wkb(districts["geometry"]), 0.0007),
    }


def _street_name(i: int) -> str:
    row = _base()["streets"].loc[i]
    return next((str(v) for v in (row["name_ar"], row["name_en"]) if isinstance(v, str) and v), "")


def _paths(geom: Any) -> list[list[list[float]]]:
    parts = getattr(geom, "geoms", [geom])
    return [np.round(np.asarray(g.coords), 6).tolist() for g in parts]


def zoom_for(radius_m: float) -> float:
    """Fit about three radii across the map."""
    return max(11.0, min(17.0, 16.2 - math.log2(max(radius_m, 30.0) / 100.0)))


def map_deck(
    lon: float,
    lat: float,
    radius_m: float = 150.0,
    heatmap: list[dict[str, float]] | None = None,
    landmarks: list[dict[str, Any]] | None = None,
    street_ids: list[int] | None = None,
    district_id: int | None = None,
    pin: tuple[float, float] | None = None,
) -> pdk.Deck:
    b = _base()
    half = max(1200.0, 2.5 * radius_m)
    dlat = half / _M_PER_DEG_LAT
    dlon = dlat / math.cos(math.radians(lat))
    box = shapely.box(lon - dlon, lat - dlat, lon + dlon, lat + dlat)
    near = b["tree"].query(box)
    matched = set(street_ids or [])
    rows = [
        {
            "path": p,
            "name": _street_name(i),
            **(_MAJOR if b["streets"].at[i, "road_class"] in _MAJOR_CLASSES else _MINOR),
        }
        for i in near
        if i not in matched
        for p in _paths(b["street_geoms"][i])
    ]
    layers = [
        pdk.Layer(
            "PathLayer",
            pd.DataFrame(rows or [{"path": [], "name": "", **_MINOR}]),
            get_path="path",
            get_color="color",
            get_width="width",
            width_units='"meters"',  # pydeck reads bare strings as expressions
            width_min_pixels=1,
            pickable=True,
        )
    ]
    if district_id is not None and district_id >= 0:
        outline = [
            {"path": p, "name": "district"}
            for ring in [b["districts"][district_id]]
            for g in getattr(ring, "geoms", [ring])
            for p in _paths(g.exterior)
        ]
        layers.append(
            pdk.Layer(
                "PathLayer",
                pd.DataFrame(outline),
                get_path="path",
                get_color=[31, 119, 180, 160],
                get_width=4,
                width_units='"pixels"',
            )
        )
    if matched:
        hits = [
            {"path": p, "name": _street_name(i)}
            for i in matched
            for p in _paths(b["street_geoms"][i])
        ]
        layers.append(
            pdk.Layer(
                "PathLayer",
                pd.DataFrame(hits),
                get_path="path",
                get_color=[44, 160, 44],
                get_width=5,
                width_units='"pixels"',
                pickable=True,
            )
        )
    if heatmap:
        layers.append(
            pdk.Layer(
                "HeatmapLayer",
                pd.DataFrame(heatmap),
                get_position="[lon, lat]",
                get_weight="p",
                radius_pixels=40,
                opacity=0.5,
            )
        )
    point = pd.DataFrame([{"lon": lon, "lat": lat, "r": radius_m, "name": "Unwan's estimate"}])
    layers.append(
        pdk.Layer(
            "ScatterplotLayer",
            point,
            get_position="[lon, lat]",
            get_radius="r",
            get_fill_color=[30, 110, 220, 30],
            get_line_color=[30, 110, 220],
            stroked=True,
            line_width_min_pixels=2,
        )
    )
    if landmarks:
        inside = [
            {**m, "name": f"{m['name']} ← {m['mention']}"}
            for m in landmarks
            if "lon" in m and abs(m["lon"] - lon) < dlon and abs(m["lat"] - lat) < dlat
        ]
        if inside:
            layers.append(
                pdk.Layer(
                    "ScatterplotLayer",
                    pd.DataFrame(inside),
                    get_position="[lon, lat]",
                    get_radius=9,
                    radius_min_pixels=5,
                    get_fill_color=[230, 120, 20],
                    get_line_color=[255, 255, 255],
                    stroked=True,
                    line_width_min_pixels=1,
                    pickable=True,
                )
            )
    if pin is not None:
        layers.append(
            pdk.Layer(
                "ScatterplotLayer",
                pd.DataFrame([{"lon": pin[0], "lat": pin[1], "name": "customer's pin"}]),
                get_position="[lon, lat]",
                get_radius=8,
                radius_min_pixels=5,
                get_fill_color=[148, 103, 189],
                pickable=True,
            )
        )
    layers.append(
        pdk.Layer(
            "ScatterplotLayer",
            point,
            get_position="[lon, lat]",
            get_radius=10,
            radius_min_pixels=5,
            get_fill_color=[220, 30, 30],
            pickable=True,
        )
    )
    return pdk.Deck(
        layers=layers,
        map_provider="carto",
        map_style=pdk.map_styles.CARTO_LIGHT,
        initial_view_state=pdk.ViewState(longitude=lon, latitude=lat, zoom=zoom_for(radius_m)),
        tooltip={"text": "{name}"},
    )
