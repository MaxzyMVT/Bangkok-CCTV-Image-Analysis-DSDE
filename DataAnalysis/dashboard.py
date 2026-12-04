"""Interactive Streamlit dashboard backed exclusively by PyDuckLake Silver & Gold tables.

Run with:
    streamlit run DataAnalysis/dashboard.py
"""

from __future__ import annotations

import json
import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pydeck as pdk
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from DataAnalysis.i18n import (  # noqa: E402
    CLASS_NAMES_BY_LANG,
    DAY_TYPE_BY_LANG,
    HEAT_OPTIONS_BY_LANG,
    LABEL_TEXT_BY_LANG,
    SEGMENT_NAMES_BY_LANG,
    UI,
    WINDOW_NAMES_BY_LANG,
    localize_network_tables,
    tr,
)
from DataAnalysis.rain import network_viz as nv  # noqa: E402
from DataAnalysis.rain.ml_model import WITH_BASELINE_FEATURES, fit_scenario_predictor  # noqa: E402
from DataEngineering.lakehouse_pipeline import CATALOG_PATH, lake_has_table, query_lake  # noqa: E402

FIGURES = ROOT / "DataAnalysis" / "figures"

LABEL_TEXT = LABEL_TEXT_BY_LANG["en"]
CLASS_NAMES = CLASS_NAMES_BY_LANG["en"]
SEGMENT_NAMES = SEGMENT_NAMES_BY_LANG["en"]
WINDOW_NAMES = WINDOW_NAMES_BY_LANG["en"]

LABEL_RGB = {
    "clears": [91, 211, 221, 225],
    "denser": [255, 120, 135, 240],
    "unaffected": [138, 212, 173, 210],
    "too few wet hours": [247, 170, 88, 200],
    "no matched rainy hours": [119, 139, 160, 180],
}


@st.cache_data(show_spinner=False)
def gold_table(name: str) -> pd.DataFrame:
    """Read a Gold table directly from PyDuckLake."""
    tbl = name if name.startswith("ml_") else f"rain_{name}"
    if not lake_has_table("gold", tbl):
        return pd.DataFrame()
    return query_lake(f"SELECT * FROM lake.gold.{tbl}")


@st.cache_data(show_spinner=False)
def load_cameras_silver() -> pd.DataFrame:
    if not lake_has_table("silver", "cameras"):
        return pd.DataFrame(columns=["camera_id", "location_th", "location_en"])
    df = query_lake("""
        SELECT TRY_CAST(camera_id AS INTEGER) AS camera_id, location_th, location_en
        FROM lake.silver.cameras
        WHERE TRY_CAST(camera_id AS INTEGER) IS NOT NULL
    """)
    return df.drop_duplicates("camera_id").reset_index(drop=True)


@st.cache_data(show_spinner=False)
def load_frame_quality() -> pd.DataFrame:
    """Detect blank CCTV feed outage hours where average frame size is < 3 KB."""
    if not lake_has_table("silver", "cctv_frames"):
        return pd.DataFrame(columns=["camera_id", "hour_ts", "avg_bytes", "min_bytes"])
    df = query_lake("""
        SELECT TRY_CAST(camera_id AS INTEGER) AS camera_id,
               date_trunc('hour', CAST(captured_at AS TIMESTAMP)) AS hour_ts,
               AVG(file_size_bytes) AS avg_bytes,
               MIN(file_size_bytes) AS min_bytes
        FROM lake.silver.cctv_frames
        GROUP BY 1, 2
    """)
    df["hour_ts"] = pd.to_datetime(df["hour_ts"]).dt.tz_localize(None)
    return df


@st.cache_data(show_spinner=False)
def load_traffy() -> pd.DataFrame:
    if not lake_has_table("silver", "traffy_complaints"):
        return pd.DataFrame()
    df = query_lake("""
        SELECT ticket_id, timestamp, district, latitude, longitude,
               is_flood, is_road, is_traffic, is_sidewalk
        FROM lake.silver.traffy_complaints
        WHERE latitude IS NOT NULL AND longitude IS NOT NULL
    """)
    for col in ("is_flood", "is_road", "is_traffic", "is_sidewalk"):
        df[col] = df[col].fillna(0).astype(bool)
    return df


@st.cache_data(show_spinner=False)
def load_fm91() -> pd.DataFrame:
    if not lake_has_table("silver", "fm91_news"):
        return pd.DataFrame()
    df = query_lake("""
        SELECT article_id, datetime, category, title,
               mentions_rain, mentions_flood, mentions_congestion, mentions_accident
        FROM lake.silver.fm91_news
    """)
    df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")
    df["date"] = df["datetime"].dt.date
    for col in ("mentions_rain", "mentions_flood", "mentions_congestion", "mentions_accident"):
        df[col] = df[col].fillna(0).astype(bool)
    return df


@st.cache_data(show_spinner=False)
def load_rail_stations() -> pd.DataFrame:
    if lake_has_table("silver", "transit_stations"):
        df = query_lake("""
            SELECT name_th AS name, name_en, primary_system AS network, latitude, longitude
            FROM lake.silver.transit_stations
            WHERE latitude IS NOT NULL AND longitude IS NOT NULL
        """)
    elif lake_has_table("silver", "osm_poi"):
        df = query_lake("""
            SELECT name, name_en, network, latitude, longitude
            FROM lake.silver.osm_poi
            WHERE category = 'rail_station' AND latitude IS NOT NULL AND longitude IS NOT NULL
        """)
    else:
        return pd.DataFrame(columns=["name", "name_en", "network", "latitude", "longitude", "station_label"])
    df["station_label"] = df["name"].fillna(df["name_en"]).fillna("Rail Station")
    return df


def _thin_ring(ring: list, tol: float = 0.0006) -> list:
    """Fast radial-distance ring thinning + 4-decimal rounding for snappy WebGL/Plotly rendering."""
    if len(ring) <= 6:
        return [[round(p[0], 4), round(p[1], 4)] for p in ring]
    kept = [ring[0]]
    lx, ly = ring[0][0], ring[0][1]
    for pt in ring[1:-1]:
        if abs(pt[0] - lx) + abs(pt[1] - ly) >= tol:
            kept.append(pt)
            lx, ly = pt[0], pt[1]
    kept.append(ring[-1])
    if len(kept) < 4:
        kept = ring[:3] + [ring[0]]
    return [[round(p[0], 4), round(p[1], 4)] for p in kept]


def _simplify_geojson_geom(geom: dict, tol: float = 0.0006) -> dict:
    gtype = geom.get("type")
    coords = geom.get("coordinates", [])
    if gtype == "Polygon":
        return {"type": "Polygon", "coordinates": [_thin_ring(r, tol) for r in coords]}
    if gtype == "MultiPolygon":
        return {"type": "MultiPolygon", "coordinates": [[_thin_ring(r, tol) for r in poly] for poly in coords]}
    return geom


@st.cache_data(show_spinner=False)
def load_districts_geojson() -> dict | None:
    if not lake_has_table("silver", "district_boundaries"):
        return None
    if lake_has_table("silver", "district_stats"):
        df = query_lake("""
            SELECT b.DISTRICT_CODE, b.DISTRICT_NAME_T, b.DISTRICT_NAME_E, b.geometry,
                   s.area_km2, s.population, s.pop_density_per_km2
            FROM lake.silver.district_boundaries b
            LEFT JOIN lake.silver.district_stats s ON b.DISTRICT_CODE = s.DISTRICT_CODE
        """)
    else:
        df = query_lake("""
            SELECT DISTRICT_CODE, DISTRICT_NAME_T, DISTRICT_NAME_E, geometry,
                   NULL AS area_km2, NULL AS population, NULL AS pop_density_per_km2
            FROM lake.silver.district_boundaries
        """)
    features = []
    for r in df.itertuples(index=False):
        if not r.geometry:
            continue
        code = str(r.DISTRICT_CODE)
        name_t = str(r.DISTRICT_NAME_T or "")
        name_e = str(r.DISTRICT_NAME_E or "")
        title = f"เขต{name_t} ({name_e})" if name_t and name_e else (name_t or name_e)
        parts = []
        if getattr(r, "area_km2", None) is not None and not pd.isna(r.area_km2):
            parts.append(f"Area: {float(r.area_km2):.1f} km²")
        if getattr(r, "population", None) is not None and not pd.isna(r.population):
            parts.append(f"Pop: {int(r.population):,}")
        if getattr(r, "pop_density_per_km2", None) is not None and not pd.isna(r.pop_density_per_km2):
            parts.append(f"Density: {float(r.pop_density_per_km2):,.0f}/km²")
        body = " · ".join(parts) if parts else "Bangkok Metropolitan District"
        props = {
            "DISTRICT_CODE": code,
            "DISTRICT_NAME_T": name_t,
            "DISTRICT_NAME_E": name_e,
            "tooltip_title": title,
            "tooltip_body": body,
        }
        features.append({
            "type": "Feature",
            "id": code,
            "tooltip_title": title,
            "tooltip_body": body,
            "properties": props,
            "geometry": _simplify_geojson_geom(json.loads(r.geometry)),
        })
    return {"type": "FeatureCollection", "features": features}


@st.cache_data(show_spinner=False)
def load_osm_poi() -> pd.DataFrame:
    if not lake_has_table("silver", "osm_poi"):
        return pd.DataFrame(columns=["category", "latitude", "longitude"])
    return query_lake("""
        SELECT category, latitude, longitude
        FROM lake.silver.osm_poi
        WHERE latitude IS NOT NULL AND longitude IS NOT NULL
    """)


@st.cache_data(show_spinner=False)
def load_rain_stations_hourly() -> pd.DataFrame:
    """Load hourly wet BMA rain station observations joined with station coordinates."""
    if not (lake_has_table("silver", "drainage_rain_hourly") and lake_has_table("silver", "drainage_stations")):
        return pd.DataFrame(columns=["station_code", "station", "hour_ts", "date", "hod", "rain_mm", "latitude", "longitude"])
    df = query_lake("""
        SELECT r.station_code, r.station, CAST(r.datetime AS TIMESTAMP) AS hour_ts,
               r.rain_mm, s.latitude, s.longitude
        FROM lake.silver.drainage_rain_hourly r
        JOIN lake.silver.drainage_stations s
          ON r.station_code = s.station_code AND s.system = 'rain'
        WHERE r.rain_mm > 0 AND s.latitude IS NOT NULL AND s.longitude IS NOT NULL
    """)
    if df.empty:
        return pd.DataFrame(columns=["station_code", "station", "hour_ts", "date", "hod", "rain_mm", "latitude", "longitude"])
    df["hour_ts"] = pd.to_datetime(df["hour_ts"]).dt.tz_localize(None)
    df["date"] = df["hour_ts"].dt.date
    df["hod"] = df["hour_ts"].dt.hour.astype(int)
    return df


@st.cache_data(show_spinner=False)
def get_lake_counts_total() -> tuple[str, int]:
    if lake_has_table("silver", "counts_v2"):
        n = int(query_lake("SELECT count(*) AS n FROM lake.silver.counts_v2")["n"].iloc[0])
        return "silver.counts_v2", n
    if lake_has_table("silver", "vehicle_counts"):
        n = int(query_lake("SELECT count(*) AS n FROM lake.silver.vehicle_counts")["n"].iloc[0])
        return "silver.vehicle_counts", n
    return "unavailable", 0


@st.cache_resource(show_spinner="Fitting interactive ML scenario model from PyDuckLake...")
def load_scenario_models():
    return fit_scenario_predictor()


def pct(value: float | None) -> str:
    if value is None or pd.isna(value):
        return "—"
    return f"{value:+.1f}%"


def _toggle_lang() -> None:
    st.session_state["lang"] = "th" if st.session_state.get("lang", "en") == "en" else "en"


def plot_ci_forest(df: pd.DataFrame, group_col: str, group_labels: dict[str, str],
                   title: str, x_title: str = "Change when raining (%)", lang: str = "en") -> go.Figure:
    """Grouped horizontal 95% CI forest plot with generous non-overlapping margins."""
    fig = go.Figure()
    color_map = {"total": "#8ad4ad", "car": "#5bd3dd", "motorcycle": "#f7aa58", "bus": "#c792ea", "truck": "#e88fa8"}
    cls_names = CLASS_NAMES_BY_LANG.get(lang, CLASS_NAMES)
    groups = list(dict.fromkeys(df[group_col]))
    val_col = "effect_pct" if "effect_pct" in df.columns else "effect_pct_points"

    for cls in [c for c in ("total", "car", "motorcycle", "bus", "truck") if c in set(df["cls"])]:
        sub = df[df["cls"] == cls].copy()
        sub["group_label"] = sub[group_col].map(lambda x: group_labels.get(x, str(x)))
        custom = []
        for row in sub.itertuples(index=False):
            n_wet = getattr(row, "n_wet_hours", getattr(row, "n_hours", "—"))
            n_clk = getattr(row, "n_clock_hours", None)
            clk_lbl = "ชม.นาฬิกา" if lang == "th" else "Clock hrs"
            extra = f" | {clk_lbl}: {n_clk}" if n_clk is not None else ""
            custom.append([row.ci_low, row.ci_high, n_wet, extra])
        cname = cls_names.get(cls, cls)
        est_lbl = "ค่าประมาณ" if lang == "th" else "Estimate"
        obs_lbl = "ชม.สังเกต" if lang == "th" else "Obs hours"
        fig.add_trace(go.Scatter(
            x=sub[val_col],
            y=sub["group_label"],
            error_x=dict(
                type="data",
                symmetric=False,
                array=sub["ci_high"] - sub[val_col],
                arrayminus=sub[val_col] - sub["ci_low"],
                thickness=2,
                width=5,
            ),
            mode="markers",
            name=cname,
            marker=dict(size=10, color=color_map.get(cls, "#a9bed0")),
            customdata=custom,
            hovertemplate=(
                f"<b>%{{y}} — {cname}</b><br>"
                f"{est_lbl}: %{{x:+.1f}}%<br>"
                "95% CI: [%{customdata[0]:+.1f}%, %{customdata[1]:+.1f}%]<br>"
                f"{obs_lbl}: %{{customdata[2]}}%{{customdata[3]}}<extra></extra>"
            ),
        ))

    fig.add_vline(x=0, line_dash="dash", line_color="#7993a9")
    fig.update_yaxes(
        categoryorder="array",
        categoryarray=[group_labels.get(g, str(g)) for g in reversed(groups)],
        automargin=True,
    )
    fig.update_xaxes(automargin=True)
    fig.update_layout(
        title=dict(text=title, y=0.96),
        xaxis_title=x_title,
        yaxis_title="",
        height=max(320, 115 * len(groups)),
        margin=dict(l=20, r=20, t=78, b=64),
        legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def plot_rain_timing(timing_df: pd.DataFrame, lang: str = "en") -> go.Figure:
    day_map = DAY_TYPE_BY_LANG.get(lang, DAY_TYPE_BY_LANG["en"])
    view = timing_df.copy()
    view["day_label"] = view["day_type"].map(day_map)
    view["hour_label"] = view["hour"].map(lambda h: f"{int(h):02d}:00")
    x_lbl = "ชั่วโมงนาฬิกา" if lang == "th" else "Clock hour"
    y_lbl = "ชั่วโมงกล้องที่มีฝน" if lang == "th" else "Wet camera-hours"
    d_lbl = "ประเภทวัน" if lang == "th" else "Day type"
    fig = px.bar(
        view,
        x="hour_label",
        y="n_camera_hours",
        color="day_label",
        barmode="group",
        color_discrete_map={day_map["weekday"]: "#5bd3dd", day_map["weekend"]: "#f7aa58"},
        custom_data=["n_clock_hours", "motorcycle_effect_pct"],
        labels={"hour_label": x_lbl, "n_camera_hours": y_lbl, "day_label": d_lbl},
        title=tr("timing_title", lang),
    )
    ch_lbl = "ชม.กล้อง" if lang == "th" else "Camera-hours"
    dc_lbl = "จำนวนชั่วโมงเวลาจริง" if lang == "th" else "Distinct clock hours"
    mc_lbl = "การเปลี่ยนมอเตอร์ไซค์" if lang == "th" else "Motorcycle change"
    fig.update_traces(hovertemplate=(
        "<b>%{x} (%{fullData.name})</b><br>"
        f"{ch_lbl}: %{{y}}<br>"
        f"{dc_lbl}: %{{customdata[0]}}<br>"
        f"{mc_lbl}: %{{customdata[1]:+.1f}}%<extra></extra>"
    ))
    fig.update_layout(
        height=360,
        margin=dict(l=20, r=20, t=68, b=56),
        legend=dict(orientation="h", yanchor="top", y=-0.20, xanchor="center", x=0.5),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def plot_hourly_dual_axis(trend_df: pd.DataFrame, metrics: list[str], lang: str = "en") -> go.Figure:
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    colors = {"total": "#8ad4ad", "car": "#5bd3dd", "motorcycle": "#f7aa58", "bus": "#c792ea", "truck": "#ff7887"}
    cls_names = CLASS_NAMES_BY_LANG.get(lang, CLASS_NAMES)

    rain_hover = "ฝนเฉลี่ย: %{y:.2f} มม./ชม." if lang == "th" else "Mean rain: %{y:.2f} mm/h"
    fig.add_trace(
        go.Bar(
            x=trend_df["hour_ts"],
            y=trend_df["mean_rain_mm"],
            name=tr("ts_rain_bar", lang),
            marker_color="rgba(91, 211, 221, 0.28)",
            hovertemplate=f"%{{x|%d %b %H:%M}}<br>{rain_hover}<extra></extra>",
        ),
        secondary_y=True,
    )
    dens_lbl = "ความหนาแน่นเฉลี่ย" if lang == "th" else "Mean density"
    unit_lbl = "คัน/เฟรม" if lang == "th" else "veh/frame"
    cam_lbl = "กล้องทำงาน" if lang == "th" else "Active cameras"
    wet_lbl = "ฝนตก" if lang == "th" else "Wet"
    for cls in metrics:
        cname = cls_names.get(cls, cls)
        fig.add_trace(
            go.Scatter(
                x=trend_df["hour_ts"],
                y=trend_df[cls],
                mode="lines+markers",
                name=cname,
                line=dict(width=2.5, color=colors.get(cls, "#ffffff")),
                marker=dict(size=5),
                customdata=np.column_stack([trend_df["cameras"], trend_df["wet_cameras"]]),
                hovertemplate=(
                    f"<b>{cname}</b><br>"
                    "%{x|%d %b %H:%M}<br>"
                    f"{dens_lbl}: %{{y:.2f}} {unit_lbl}<br>"
                    f"{cam_lbl}: %{{customdata[0]}} ({wet_lbl}: %{{customdata[1]}})<extra></extra>"
                ),
            ),
            secondary_y=False,
        )

    fig.update_yaxes(title_text=tr("ts_y1", lang), secondary_y=False, automargin=True)
    fig.update_yaxes(title_text=tr("ts_y2", lang), secondary_y=True, showgrid=False, automargin=True)
    fig.update_layout(
        title=tr("ts_title", lang),
        height=440,
        hovermode="x unified",
        margin=dict(l=20, r=20, t=68, b=68),
        legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def plot_rebound(rebound_df: pd.DataFrame, lang: str = "en") -> go.Figure:
    cls_names = CLASS_NAMES_BY_LANG.get(lang, CLASS_NAMES)
    view = rebound_df.copy()
    view["cls_name"] = view["cls"].map(lambda c: cls_names.get(c, c))
    fig = px.line(
        view,
        x="minute",
        y="ratio",
        color="cls_name",
        markers=True,
        color_discrete_map={cls_names["car"]: "#5bd3dd", cls_names["motorcycle"]: "#f7aa58"},
        custom_data=["n_events"],
        labels={"minute": tr("rebound_x", lang), "ratio": tr("rebound_y", lang), "cls_name": tr("rebound_cls", lang)},
        title=tr("rebound_title", lang),
    )
    fig.add_hline(y=1.0, line_dash="dash", line_color="#7993a9")
    fig.add_vline(x=0, line_dash="dot", line_color="#ff7887")
    min_u = "นาที" if lang == "th" else "min"
    ratio_u = "อัตราส่วน" if lang == "th" else "Ratio"
    ev_u = "เหตุการณ์" if lang == "th" else "events"
    fig.update_traces(hovertemplate=f"%{{x:+d}} {min_u} · {ratio_u} %{{y:.3f}}x ({ev_u}: %{{customdata[0]}})<extra></extra>")
    fig.update_layout(
        height=370,
        margin=dict(l=20, r=20, t=68, b=64),
        legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def make_district_pydeck_layer(geojson: dict) -> pdk.Layer:
    """Reusable pickable Bangkok district GeoJsonLayer with hover highlight & tooltip."""
    return pdk.Layer(
        "GeoJsonLayer",
        data=geojson,
        stroked=True,
        filled=True,
        get_fill_color=[56, 189, 248, 28],
        get_line_color=[148, 163, 184, 155],
        line_width_min_pixels=1.2,
        pickable=True,
        auto_highlight=True,
        highlight_color=[56, 189, 248, 85],
    )


def add_district_plotly_layer(fig: go.Figure, geojson: dict | None, lang: str = "en") -> None:
    """Add a subtle bottom-layer Bangkok district Choroplethmap with hover tooltips."""
    if not geojson or not geojson.get("features"):
        return
    feats = geojson["features"]
    locs = [str(f["properties"].get("DISTRICT_CODE", i)) for i, f in enumerate(feats)]
    hover_txts = [
        f"<b>{f['properties'].get('tooltip_title', f['properties'].get('DISTRICT_NAME_E', ''))}</b>"
        f"<br>{f['properties'].get('tooltip_body', '')}"
        for f in feats
    ]
    fig.add_trace(
        go.Choroplethmap(
            geojson=geojson,
            locations=locs,
            featureidkey="properties.DISTRICT_CODE",
            z=[1] * len(locs),
            colorscale=[[0, "rgba(56, 189, 248, 0.08)"], [1, "rgba(56, 189, 248, 0.08)"]],
            marker_line_color="rgba(148, 163, 184, 0.62)",
            marker_line_width=1.2,
            showscale=False,
            name="เขตกรุงเทพฯ" if lang == "th" else "Bangkok Districts",
            text=hover_txts,
            hovertemplate="%{text}<extra></extra>",
        )
    )


def build_pydeck_map(cameras_df: pd.DataFrame, rail_df: pd.DataFrame,
                     traffy_df: pd.DataFrame, traffy_layer_col: str | None,
                     show_rail: bool, show_districts: bool, map_height: int, lang: str = "en") -> pdk.Deck:
    layers = []
    if show_districts:
        geojson = load_districts_geojson()
        if geojson is not None:
            layers.append(make_district_pydeck_layer(geojson))

    if traffy_layer_col and not traffy_df.empty:
        heat = traffy_df[traffy_df[traffy_layer_col]][["longitude", "latitude"]]
        if not heat.empty:
            layers.append(pdk.Layer(
                "HeatmapLayer",
                data=heat,
                get_position=["longitude", "latitude"],
                opacity=0.6,
                radius_pixels=38,
            ))

    if show_rail and not rail_df.empty:
        rail_view = rail_df[["longitude", "latitude", "station_label", "network"]].copy()
        st_prefix = "สถานี: " if lang == "th" else "Station: "
        rail_view["tooltip_title"] = st_prefix + rail_view["station_label"].astype(str)
        rail_view["tooltip_body"] = rail_view["network"].fillna("BTS / MRT").astype(str)
        layers.append(pdk.Layer(
            "ScatterplotLayer",
            data=rail_view,
            get_position=["longitude", "latitude"],
            get_fill_color=[255, 209, 102, 190],
            get_radius=120,
            radius_min_pixels=3,
            radius_max_pixels=7,
            pickable=True,
        ))

    lbl_map = LABEL_TEXT_BY_LANG.get(lang, LABEL_TEXT)
    cam_view = cameras_df.copy()
    cam_view["fill_color"] = cam_view["label"].map(lambda x: LABEL_RGB.get(x, [119, 139, 160, 180]))
    cam_view["radius"] = np.where(cam_view["label"] == "denser", 260, 175)
    cam_prefix = "กล้อง #" if lang == "th" else "Cam #"
    cam_view["tooltip_title"] = cam_view.apply(
        lambda r: f"{cam_prefix}{int(r['camera_id'])}" + (
            f" · {r['location_th'] or r.get('location_en', '')}"
            if lang == "th"
            else f" · {r.get('location_en') or r.get('location_th', '')}"
        ),
        axis=1,
    )
    if lang == "th":
        cam_view["tooltip_body"] = cam_view.apply(
            lambda r: (
                f"สถานะ: {lbl_map.get(r.get('label'), r.get('label'))} | "
                f"ผลกระทบ: {pct(r.get('effect_pct'))} | "
                f"ชม.ฝน: {int(r.get('n_wet_hours', 0))} | "
                f"รถไฟฟ้า: {int(r.get('rail_dist_m', 0))} ม."
            ),
            axis=1,
        )
    else:
        cam_view["tooltip_body"] = cam_view.apply(
            lambda r: (
                f"Status: {lbl_map.get(r.get('label'), r.get('label'))} | "
                f"Effect: {pct(r.get('effect_pct'))} | "
                f"Wet hrs: {int(r.get('n_wet_hours', 0))} | "
                f"Rail: {int(r.get('rail_dist_m', 0))} m"
            ),
            axis=1,
        )
    layers.append(pdk.Layer(
        "ScatterplotLayer",
        data=cam_view,
        get_position=["longitude", "latitude"],
        get_fill_color="fill_color",
        get_line_color=[10, 20, 34, 230],
        line_width_min_pixels=1,
        stroked=True,
        get_radius="radius",
        radius_min_pixels=5,
        radius_max_pixels=14,
        pickable=True,
    ))

    center_lat = float(cam_view["latitude"].mean()) if not cam_view.empty else 13.7563
    center_lon = float(cam_view["longitude"].mean()) if not cam_view.empty else 100.5018
    return pdk.Deck(
        layers=layers,
        height=map_height,
        initial_view_state=pdk.ViewState(latitude=center_lat, longitude=center_lon, zoom=11.3, pitch=0),
        tooltip={"html": "<b>{tooltip_title}</b><br/>{tooltip_body}", "style": {"backgroundColor": "#122237", "color": "#eef5fa"}},
    )


def plot_traffic_heatmap(
    slot_df: pd.DataFrame,
    veh_col: str,
    zmax: float,
    radius_px: int = 38,
    show_rain: bool = True,
    rain_stations_slot: pd.DataFrame | None = None,
    districts_geojson: dict | None = None,
    lang: str = "en",
) -> go.Figure:
    """Interactive Bangkok space-time traffic density heatmap with optional rain indicator overlay."""
    fig = go.Figure()
    if slot_df.empty:
        fig.update_layout(height=600, margin=dict(l=0, r=0, t=10, b=0))
        return fig

    if districts_geojson is not None:
        add_district_plotly_layer(fig, districts_geojson, lang=lang)

    cls_names = CLASS_NAMES_BY_LANG.get(lang, CLASS_NAMES)
    cls_lbl = cls_names.get(veh_col, veh_col)
    cb_title = f"{cls_lbl}<br>(คัน/เฟรม)" if lang == "th" else f"{cls_lbl}<br>(veh/frame)"

    # 1. Thermal traffic density surface (fixed global zmax so time slider reflects true warming/cooling)
    fig.add_trace(
        go.Densitymap(
            lat=slot_df["latitude"],
            lon=slot_df["longitude"],
            z=slot_df[veh_col],
            radius=int(radius_px),
            zmin=0.0,
            zmax=max(float(zmax), 1.0),
            colorscale="Inferno",
            opacity=0.82,
            name="ความร้อนปริมาณรถ" if lang == "th" else "Traffic Heat",
            colorbar=dict(
                title=dict(text=cb_title, font=dict(color="#f8fafc", size=11)),
                tickfont=dict(color="#f8fafc", size=10),
                bgcolor="rgba(15, 23, 42, 0.72)",
                len=0.72,
                x=0.985,
            ),
            hoverinfo="skip",
        )
    )

    # 2. Active camera points (subtle dots providing exact per-camera hover telemetry)
    cam_hovers = []
    for r in slot_df.itertuples(index=False):
        loc = getattr(r, "location_th", "") or getattr(r, "location_en", "") or f"Cam #{int(r.camera_id)}"
        rain_val = float(getattr(r, "rain_mm", 0.0) or 0.0)
        is_wet = bool(getattr(r, "wet", False)) or rain_val > 0.0
        rain_badge = (
            (f"🌧️ ฝนตก ({rain_val:.1f} มม./ชม.)" if lang == "th" else f"🌧️ Wet ({rain_val:.1f} mm/h)")
            if is_wet
            else ("☀️ แห้ง (0.0 มม./ชม.)" if lang == "th" else "☀️ Dry (0.0 mm/h)")
        )
        base_col = f"{veh_col}_base"
        base_val = getattr(r, base_col, None)
        delta_line = ""
        if base_val is not None and not pd.isna(base_val) and float(base_val) > 0:
            diff_pct = (float(getattr(r, veh_col)) - float(base_val)) / float(base_val) * 100.0
            delta_lbl = "เทียบค่าฐานแห้ง" if lang == "th" else "vs Dry Baseline"
            delta_line = f"<br>{delta_lbl}: <b>{diff_pct:+.1f}%</b>"
        cam_hovers.append(
            f"<b>Cam #{int(r.camera_id)} — {loc}</b>"
            f"<br>{cls_lbl}: <b>{float(getattr(r, veh_col)):.2f}</b>"
            f"{delta_line}"
            f"<br>Total: {float(r.total):.1f} | Car: {float(r.car):.1f} | Moto: {float(r.motorcycle):.1f} | Bus: {float(r.bus):.1f} | Truck: {float(r.truck):.1f}"
            f"<br>{rain_badge}"
        )

    fig.add_trace(
        go.Scattermap(
            lat=slot_df["latitude"],
            lon=slot_df["longitude"],
            mode="markers",
            name="กล้อง CCTV" if lang == "th" else "CCTV Cameras",
            marker=dict(size=7, color="rgba(255, 255, 255, 0.72)"),
            text=cam_hovers,
            hovertemplate="%{text}<extra></extra>",
        )
    )

    # 3. Rain indicator overlay: wet cameras + active BMA rain gauges
    if show_rain:
        wet_cams = slot_df[(slot_df["rain_mm"].fillna(0.0) > 0.0) | (slot_df["wet"].fillna(False).astype(bool))]
        if not wet_cams.empty:
            wet_sizes = np.clip(12.0 + wet_cams["rain_mm"].fillna(0.5) * 1.4, 13.0, 32.0)
            wet_hovers = [
                f"<b>🌧️ Cam #{int(r.camera_id)}</b> ({getattr(r, 'location_th', '')})<br>"
                f"{'ปริมาณฝน' if lang == 'th' else 'Rain'}: <b>{float(r.rain_mm):.1f} mm/h</b><br>"
                f"{cls_lbl}: {float(getattr(r, veh_col)):.2f}"
                for r in wet_cams.itertuples(index=False)
            ]
            fig.add_trace(
                go.Scattermap(
                    lat=wet_cams["latitude"],
                    lon=wet_cams["longitude"],
                    mode="markers",
                    name="🌧️ กล้องที่มีฝนตก" if lang == "th" else "🌧️ Wet Cameras",
                    marker=dict(size=wet_sizes, color="rgba(56, 189, 248, 0.85)"),
                    text=wet_hovers,
                    hovertemplate="%{text}<extra></extra>",
                )
            )
        if rain_stations_slot is not None and not rain_stations_slot.empty:
            st_sizes = np.clip(9.0 + rain_stations_slot["rain_mm"].fillna(0.5) * 1.1, 10.0, 28.0)
            st_hovers = [
                f"<b>💧 {r.station}</b> ({r.station_code})<br>"
                f"{'สถานีวัดฝน กทม.' if lang == 'th' else 'BMA Rain Gauge'}: <b>{float(r.rain_mm):.1f} mm/h</b>"
                for r in rain_stations_slot.itertuples(index=False)
            ]
            fig.add_trace(
                go.Scattermap(
                    lat=rain_stations_slot["latitude"],
                    lon=rain_stations_slot["longitude"],
                    mode="markers",
                    name="💧 สถานีวัดฝน กทม. (>0 มม.)" if lang == "th" else "💧 Active BMA Rain Gauges (>0 mm)",
                    marker=dict(size=st_sizes, color="rgba(99, 102, 241, 0.72)"),
                    text=st_hovers,
                    hovertemplate="%{text}<extra></extra>",
                )
            )

    fig.update_layout(
        map=dict(
            style="carto-darkmatter",
            center=dict(lat=float(slot_df["latitude"].mean()), lon=float(slot_df["longitude"].mean())),
            zoom=11.15,
        ),
        height=640,
        margin=dict(l=0, r=0, t=10, b=0),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="left",
            x=0,
            bgcolor="rgba(15, 23, 42, 0.82)",
            font=dict(color="#f8fafc", size=12),
        ),
    )
    return fig


def plot_day_traffic_rain_strip(
    day_df: pd.DataFrame,
    veh_col: str,
    selected_hod: int,
    rain_stations_day: pd.DataFrame | None = None,
    lang: str = "en",
) -> go.Figure:
    """Compact hourly traffic + rainfall strip highlighting the currently selected clock hour."""
    cls_names = CLASS_NAMES_BY_LANG.get(lang, CLASS_NAMES)
    cls_lbl = cls_names.get(veh_col, veh_col)
    agg = day_df.groupby("hod", as_index=False).agg(
        mean_veh=(veh_col, "mean"),
        max_cam_rain=("rain_mm", "max"),
        wet_cams=("wet", "sum"),
    ).sort_values("hod")

    if rain_stations_day is not None and not rain_stations_day.empty:
        st_agg = rain_stations_day.groupby("hod", as_index=False).agg(
            max_st_rain=("rain_mm", "max"),
            wet_stns=("station_code", "nunique"),
        )
        agg = agg.merge(st_agg, on="hod", how="left")
        agg["max_rain"] = np.maximum(agg["max_cam_rain"].fillna(0.0), agg["max_st_rain"].fillna(0.0))
    else:
        agg["max_rain"] = agg["max_cam_rain"].fillna(0.0)

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Bar(
            x=agg["hod"],
            y=agg["max_rain"],
            name="ฝนสูงสุด (มม./ชม.)" if lang == "th" else "Peak Rain (mm/h)",
            marker_color="rgba(56, 189, 248, 0.48)",
            hovertemplate="%{x:02d}:00 | %{y:.1f} mm/h<extra></extra>",
        ),
        secondary_y=True,
    )
    fig.add_trace(
        go.Scatter(
            x=agg["hod"],
            y=agg["mean_veh"],
            mode="lines+markers",
            name=f"{cls_lbl} ({'เฉลี่ย/เฟรม' if lang == 'th' else 'mean/frame'})",
            line=dict(color="#f97316", width=2.8),
            marker=dict(size=7, color="#fb923c"),
            hovertemplate="%{x:02d}:00 | %{y:.2f}<extra></extra>",
        ),
        secondary_y=False,
    )
    fig.add_vline(
        x=int(selected_hod),
        line_dash="dash",
        line_width=2.2,
        line_color="#facc15",
        annotation_text=f"{int(selected_hod):02d}:00",
        annotation_position="top",
        annotation_font=dict(color="#facc15", size=12),
    )
    fig.update_xaxes(
        tickmode="array",
        tickvals=list(range(6, 22)),
        ticktext=[f"{h:02d}:00" for h in range(6, 22)],
        title_text="ชั่วโมงนาฬิกา" if lang == "th" else "Clock Hour",
    )
    fig.update_yaxes(title_text=cls_lbl, secondary_y=False)
    fig.update_yaxes(title_text="มม./ชม." if lang == "th" else "mm/h", secondary_y=True, rangemode="tozero")
    fig.update_layout(
        height=250,
        margin=dict(l=16, r=16, t=26, b=42),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


CITY_PULSE_PALETTE = [
    "#636EFA",  # 0: Indigo / Purple (AM peak)
    "#00CC96",  # 1: Emerald / Teal (Rail & Hospital)
    "#EF553B",  # 2: Orange-Red (Market & Footbridge)
    "#FF6692",  # 3: Pink / Magenta (Strong PM peak / Mall)
    "#19D3F3",  # 4: Sky Blue (Signals & School)
    "#84CC16",  # 5: Lime Green (Balanced / Mall & Bus)
    "#FFA15A",  # 6: Warm Apricot
    "#AB63FA",  # 7: Violet
]


def _hex_to_rgb(hex_color: str) -> list[int]:
    h = hex_color.lstrip("#")
    return [int(h[i:i + 2], 16) for i in (0, 2, 4)]


def _color_ramp_from_hex(hex_color: str) -> list[list[int]]:
    """Build a 6-stop Deck.gl HeatmapLayer color_range radiating in a single cluster's hue."""
    r, g, b = _hex_to_rgb(hex_color)
    return [
        [r, g, b, 30],
        [r, g, b, 85],
        [r, g, b, 145],
        [r, g, b, 200],
        [min(255, int(r + (255 - r) * 0.35)), min(255, int(g + (255 - g) * 0.35)), min(255, int(b + (255 - b) * 0.35)), 235],
        [min(255, int(r + (255 - r) * 0.65)), min(255, int(g + (255 - g) * 0.65)), min(255, int(b + (255 - b) * 0.65)), 255],
    ]


@st.cache_data(show_spinner=False)
def compute_city_pulse(
    hours_df: pd.DataFrame,
    cameras_df: pd.DataFrame,
    poi_df: pd.DataFrame,
    k: int = 6,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """K-Means zone clustering on dry weekday hourly curves."""
    from sklearn.cluster import KMeans

    wk = hours_df[(~hours_df["weekend"].astype(bool)) & (~hours_df["wet"].astype(bool))]
    prof = wk.pivot_table(index="camera_id", columns="hod", values="total", aggfunc="mean")
    prof = prof.dropna(thresh=13).interpolate(axis=1, limit_direction="both")
    if prof.empty or len(prof) < k:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    shape = prof.div(prof.mean(axis=1), axis=0)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="KMeans is known to have a memory leak")
        raw = KMeans(n_clusters=int(k), n_init=20, random_state=0).fit_predict(shape)

    # Order clusters consistently: for k=6 match the City Pulse screenshot ordering; otherwise sort by 08:00 peak
    raw_s = pd.Series(raw, index=shape.index)
    if int(k) == 6:
        # Match screenshot ordering: 0(3 cams, AM 2.05), 1(22 cams), 2(40 cams), 3(6 cams, PM 2.08), 4(12 cams), 5(14 cams)
        p08 = shape[8].groupby(raw_s).mean() if 8 in shape.columns else pd.Series(0.0, index=range(k))
        p18 = shape[18].groupby(raw_s).mean() if 18 in shape.columns else pd.Series(0.0, index=range(k))
        cnts = raw_s.value_counts()
        c_ids = list(cnts.index)
        c0 = int(p08.idxmax())
        rem = [c for c in c_ids if c != c0]
        c3 = int(p18.loc[rem].idxmax())
        rem = [c for c in rem if c != c3]
        c2 = int(cnts.loc[rem].idxmax())
        rem = [c for c in rem if c != c2]
        c1 = int(cnts.loc[rem].idxmax())
        rem = [c for c in rem if c != c1]
        # Between the remaining two (12 vs 14 cams), higher 08:00 peak is cluster 4, lower is cluster 5
        rem_sorted = sorted(rem, key=lambda c: float(p08.loc[c]), reverse=True)
        order = [c0, c1, c2, c3] + rem_sorted
    else:
        order = list(shape[8].groupby(raw_s).mean().sort_values(ascending=False).index) if 8 in shape.columns else list(range(k))
    remap = {old: idx for idx, old in enumerate(order)}
    lab = raw_s.map(remap).rename("cluster")

    # Camera table with cluster, weekday mean volume, coordinates, and names
    cam_idx = cameras_df.drop_duplicates("camera_id").set_index("camera_id")
    cam_out = cam_idx.loc[cam_idx.index.intersection(shape.index)].copy()
    cam_out["cluster"] = lab.reindex(cam_out.index).astype(int)
    cam_out["mean_total"] = prof.mean(axis=1).reindex(cam_out.index)
    cam_out["peak_08"] = shape[8].reindex(cam_out.index) if 8 in shape.columns else np.nan
    cam_out["peak_18"] = shape[18].reindex(cam_out.index) if 18 in shape.columns else np.nan
    cam_out = cam_out.reset_index()

    # Mean normalized curve per cluster (columns = hod 6..21)
    curves = shape.groupby(lab).mean()
    curves.index.name = "cluster"

    # Hour-standardized weekday motorcycle rain effect per cluster
    wet = hours_df[(~hours_df["weekend"].astype(bool)) & (hours_df["wet"].astype(bool))].copy()
    wet = wet.merge(lab.reset_index(), on="camera_id", how="inner")
    hod_weights = wet["hod"].value_counts()

    def _hstd_moto(sub: pd.DataFrame) -> float | None:
        if sub.empty:
            return None
        per = sub.groupby("hod").apply(
            lambda d: (d["motorcycle"].sum() / d["motorcycle_base"].sum() - 1.0) if d["motorcycle_base"].sum() > 0 else np.nan,
            include_groups=False,
        ).dropna()
        if per.empty:
            return None
        w = hod_weights.reindex(per.index).fillna(0.0)
        return float((per * w).sum() / w.sum()) if w.sum() > 0 else None

    # 500 m OSM POI lift per cluster
    top_poi_map: dict[int, str] = {}
    if not poi_df.empty and not cam_out.empty:
        cos_lat = np.cos(np.radians(13.75))
        c_lat = cam_out["latitude"].to_numpy()[:, None]
        c_lon = cam_out["longitude"].to_numpy()[:, None]
        poi_counts = {}
        for cat, grp in poi_df.groupby("category"):
            dy = (c_lat - grp["latitude"].to_numpy()[None, :]) * 111_000.0
            dx = (c_lon - grp["longitude"].to_numpy()[None, :]) * 111_000.0 * cos_lat
            poi_counts[cat] = ((dx * dx + dy * dy) < 500.0 ** 2).sum(axis=1)
        poi_cnt_df = pd.DataFrame(poi_counts, index=cam_out["camera_id"])
        mean_all = poi_cnt_df.mean()
        valid_cats = mean_all[mean_all > 0].index
        if len(valid_cats):
            lift_df = poi_cnt_df[valid_cats].groupby(cam_out.set_index("camera_id")["cluster"]).mean().div(mean_all[valid_cats], axis=1)
            for cid, row in lift_df.iterrows():
                top2 = row.sort_values(ascending=False).head(2)
                top_poi_map[int(cid)] = ", ".join(f"{cat} ×{val:.2f}" for cat, val in top2.items())

    # Build summary table matching screenshot columns
    rhythm_names_k3 = {
        0: "ย่านคนอยู่อาศัย (Residential AM Peak)",
        1: "ย่านธุรกิจ (Business / Mixed)",
        2: "ถนนสายหลักขาออก (Evening Gridlock)",
    }
    summary_rows = []
    for cid in range(int(k)):
        c_sub = cam_out[cam_out["cluster"] == cid]
        w_sub = wet[wet["cluster"] == cid]
        eff_val = _hstd_moto(w_sub)
        summary_rows.append({
            "cluster": cid,
            "zone_label": rhythm_names_k3.get(cid, f"Cluster {cid}") if int(k) == 3 else f"Cluster {cid}",
            "n_cams": int(len(c_sub)),
            "mean_total": round(float(c_sub["mean_total"].mean()), 1) if not c_sub.empty else 0.0,
            "peak_08": round(float(curves.loc[cid, 8]), 2) if (cid in curves.index and 8 in curves.columns) else np.nan,
            "peak_18": round(float(curves.loc[cid, 18]), 2) if (cid in curves.index and 18 in curves.columns) else np.nan,
            "rain_moto_pct": f"{eff_val * 100:+.0f}%" if eff_val is not None else "—",
            "wet_cams": int(w_sub["camera_id"].nunique()),
            "wet_hours": int(len(w_sub)),
            "top_poi": top_poi_map.get(cid, "—"),
        })
    summary_df = pd.DataFrame(summary_rows)
    return summary_df, curves, cam_out


def plot_city_pulse_curves(curves: pd.DataFrame, selected_clusters: list[int], lang: str = "en") -> go.Figure:
    """Mean hourly normalized traffic shape line chart per cluster (matching City Pulse screenshot)."""
    fig = go.Figure()
    for cid in selected_clusters:
        if cid not in curves.index:
            continue
        col_hex = CITY_PULSE_PALETTE[cid % len(CITY_PULSE_PALETTE)]
        fig.add_trace(
            go.Scatter(
                x=list(curves.columns),
                y=curves.loc[cid].values,
                mode="lines+markers",
                name=f"Cluster {cid}" if lang == "en" else f"กลุ่ม {cid}",
                line=dict(color=col_hex, width=2.8),
                marker=dict(size=5, color=col_hex),
                hovertemplate=f"<b>{'Cluster' if lang == 'en' else 'กลุ่ม'} {cid}</b><br>%{{x:02d}}:00 | %{{y:.2f}}x<extra></extra>",
            )
        )
    fig.add_hline(y=1.0, line_dash="dash", line_color="#64748b", line_width=1.0)
    fig.update_xaxes(
        title_text=tr("cp_x_hour", lang),
        tickmode="array",
        tickvals=list(range(6, 22)),
    )
    fig.update_yaxes(title_text=tr("cp_y_ratio", lang), rangemode="tozero")
    fig.update_layout(
        height=440,
        margin=dict(l=16, r=16, t=16, b=40),
        legend=dict(title="cluster"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def plot_city_pulse_map(
    cam_out: pd.DataFrame,
    selected_clusters: list[int],
    districts_geojson: dict | None = None,
    lang: str = "en",
) -> go.Figure:
    """Cluster-colored camera scatter map (matching City Pulse screenshot) with hoverable districts."""
    fig = go.Figure()
    if districts_geojson is not None:
        add_district_plotly_layer(fig, districts_geojson, lang=lang)

    view = cam_out[cam_out["cluster"].isin(selected_clusters)]
    for cid in selected_clusters:
        sub = view[view["cluster"] == cid]
        if sub.empty:
            continue
        col_hex = CITY_PULSE_PALETTE[cid % len(CITY_PULSE_PALETTE)]
        hovers = [
            f"<b>Cam #{int(r.camera_id)} — {getattr(r, 'location_th', '') or getattr(r, 'location_en', '')}</b>"
            f"<br>{'กลุ่ม' if lang == 'th' else 'Cluster'}: <b>#{cid}</b>"
            f"<br>{'รถเฉลี่ย/เฟรม' if lang == 'th' else 'Mean veh/frame'}: {float(r.mean_total):.1f}"
            f"<br>08:00: {float(r.peak_08):.2f}x | 18:00: {float(r.peak_18):.2f}x"
            for r in sub.itertuples(index=False)
        ]
        fig.add_trace(
            go.Scattermap(
                lat=sub["latitude"],
                lon=sub["longitude"],
                mode="markers",
                name=f"Cluster {cid}" if lang == "en" else f"กลุ่ม {cid}",
                marker=dict(size=13, color=col_hex, opacity=0.95),
                text=hovers,
                hovertemplate="%{text}<extra></extra>",
            )
        )

    center_lat = float(view["latitude"].mean()) if not view.empty else 13.7563
    center_lon = float(view["longitude"].mean()) if not view.empty else 100.5018
    fig.update_layout(
        map=dict(
            style="carto-darkmatter",
            center=dict(lat=center_lat, lon=center_lon),
            zoom=11.1,
        ),
        height=440,
        margin=dict(l=0, r=0, t=10, b=0),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="left",
            x=0,
            bgcolor="rgba(15, 23, 42, 0.80)",
            font=dict(color="#f8fafc", size=11),
        ),
    )
    return fig


def build_city_pulse_multicolor_heatmap(
    cam_out: pd.DataFrame,
    selected_clusters: list[int],
    radius_px: int = 65,
    districts_geojson: dict | None = None,
    lang: str = "en",
) -> pdk.Deck:
    """Multi-color spatial heatmap with one color-coded PyDeck HeatmapLayer per zone cluster."""
    layers = []
    if districts_geojson is not None:
        layers.append(make_district_pydeck_layer(districts_geojson))

    view = cam_out[cam_out["cluster"].isin(selected_clusters)].copy()
    for cid in selected_clusters:
        sub = view[view["cluster"] == cid].copy()
        if sub.empty:
            continue
        hex_col = CITY_PULSE_PALETTE[cid % len(CITY_PULSE_PALETTE)]
        sub["heat_weight"] = sub["mean_total"].fillna(1.0).astype(float).clip(lower=0.5)
        layers.append(
            pdk.Layer(
                "HeatmapLayer",
                data=sub,
                get_position=["longitude", "latitude"],
                get_weight="heat_weight",
                color_range=_color_ramp_from_hex(hex_col),
                radius_pixels=int(radius_px),
                intensity=1.25,
                threshold=0.05,
                opacity=0.72,
                pickable=False,
            )
        )

    # Pickable colored camera dots on top with white border
    if not view.empty:
        view["rgb"] = view["cluster"].map(lambda c: _hex_to_rgb(CITY_PULSE_PALETTE[int(c) % len(CITY_PULSE_PALETTE)]) + [240])
        view["tooltip_title"] = view.apply(
            lambda r: f"Cam #{int(r['camera_id'])} — {r.get('location_th') or r.get('location_en') or ''}",
            axis=1,
        )
        view["tooltip_body"] = view.apply(
            lambda r: (
                f"{'กลุ่มโซน' if lang == 'th' else 'Zone Cluster'}: <b>#{int(r['cluster'])}</b><br/>"
                f"{'รถเฉลี่ยวันธรรมดา' if lang == 'th' else 'Weekday Mean'}: <b>{float(r['mean_total']):.1f}</b> veh/frame<br/>"
                f"08:00: {float(r['peak_08']):.2f}x · 18:00: {float(r['peak_18']):.2f}x"
            ),
            axis=1,
        )
        layers.append(
            pdk.Layer(
                "ScatterplotLayer",
                data=view,
                get_position=["longitude", "latitude"],
                get_fill_color="rgb",
                get_line_color=[255, 255, 255, 230],
                get_radius=130,
                radius_min_pixels=5,
                radius_max_pixels=10,
                stroked=True,
                line_width_min_pixels=1.5,
                pickable=True,
            )
        )

    center_lat = float(view["latitude"].mean()) if not view.empty else 13.7563
    center_lon = float(view["longitude"].mean()) if not view.empty else 100.5018
    return pdk.Deck(
        layers=layers,
        initial_view_state=pdk.ViewState(latitude=center_lat, longitude=center_lon, zoom=11.15, pitch=0),
        map_style=pdk.map_styles.CARTO_DARK,
        tooltip={
            "html": "<b>{tooltip_title}</b><br/>{tooltip_body}",
            "style": {"backgroundColor": "#122237", "color": "#eef5fa"},
        },
    )


def build_combined_network_heatmap_fig(
    G,
    cent_df: pd.DataFrame,
    slot_df: pd.DataFrame,
    veh_col: str,
    zmax: float,
    communities: dict[str, int] | None = None,
    color_by: str = "community",
    size_by: str = "degree",
    min_component_size: int = 1,
    selected_community: int | None = None,
    show_heatmap: bool = True,
    show_rain: bool = True,
    show_network: bool = True,
    show_edges: bool = True,
    radius_px: int = 38,
    opacity: float = 0.82,
    rain_stations_slot: pd.DataFrame | None = None,
    districts_geojson: dict | None = None,
    lang: str = "en",
) -> go.Figure:
    """Combine the first-version Plotly Densitymap (Inferno) heatmap, rain indicators, and network overlay."""
    import networkx as nx
    from matplotlib import colormaps, colors as mcolors
    from scipy.stats import rankdata

    fig = go.Figure()
    if districts_geojson is not None:
        add_district_plotly_layer(fig, districts_geojson, lang=lang)

    cls_names = CLASS_NAMES_BY_LANG.get(lang, CLASS_NAMES)
    cls_lbl = cls_names.get(veh_col, veh_col)
    cb_title = f"{cls_lbl}<br>(คัน/เฟรม)" if lang == "th" else f"{cls_lbl}<br>(veh/frame)"

    # 1. First-version Traffic Density Heatmap (Densitymap, Inferno, fixed zmax)
    if show_heatmap and not slot_df.empty:
        fig.add_trace(
            go.Densitymap(
                lat=slot_df["latitude"],
                lon=slot_df["longitude"],
                z=slot_df[veh_col],
                radius=int(radius_px),
                zmin=0.0,
                zmax=max(float(zmax), 1.0),
                colorscale="Inferno",
                opacity=float(opacity),
                name="ความร้อนปริมาณรถ" if lang == "th" else "Traffic Heat",
                colorbar=dict(
                    title=dict(text=cb_title, font=dict(color="#f8fafc", size=11)),
                    tickfont=dict(color="#f8fafc", size=10),
                    bgcolor="rgba(15, 23, 42, 0.72)",
                    len=0.72,
                    x=0.985,
                ),
                hoverinfo="skip",
            )
        )

    # 2. Rain Indicator Overlays
    if show_rain:
        if not slot_df.empty:
            wet_cams = slot_df[(slot_df["rain_mm"].fillna(0.0) > 0.0) | (slot_df["wet"].fillna(False).astype(bool))]
            if not wet_cams.empty:
                wet_sizes = np.clip(13.0 + wet_cams["rain_mm"].fillna(0.5) * 1.4, 14.0, 32.0)
                wet_hovers = [
                    f"<b>🌧️ Cam #{int(r.camera_id)}</b> ({getattr(r, 'location_th', '')})<br>"
                    f"{'ปริมาณฝน' if lang == 'th' else 'Rain'}: <b>{float(r.rain_mm):.1f} mm/h</b><br>"
                    f"{cls_lbl}: {float(getattr(r, veh_col)):.2f}"
                    for r in wet_cams.itertuples(index=False)
                ]
                fig.add_trace(
                    go.Scattermap(
                        lat=wet_cams["latitude"],
                        lon=wet_cams["longitude"],
                        mode="markers",
                        name="🌧️ กล้องที่มีฝนตก" if lang == "th" else "🌧️ Wet Cameras",
                        marker=dict(size=wet_sizes, color="rgba(56, 189, 248, 0.85)"),
                        text=wet_hovers,
                        hovertemplate="%{text}<extra></extra>",
                    )
                )
        if rain_stations_slot is not None and not rain_stations_slot.empty:
            st_sizes = np.clip(9.0 + rain_stations_slot["rain_mm"].fillna(0.5) * 1.1, 10.0, 28.0)
            st_hovers = [
                f"<b>💧 {r.station}</b> ({r.station_code})<br>"
                f"{'สถานีวัดฝน กทม.' if lang == 'th' else 'BMA Rain Gauge'}: <b>{float(r.rain_mm):.1f} mm/h</b>"
                for r in rain_stations_slot.itertuples(index=False)
            ]
            fig.add_trace(
                go.Scattermap(
                    lat=rain_stations_slot["latitude"],
                    lon=rain_stations_slot["longitude"],
                    mode="markers",
                    name="💧 สถานีวัดฝน กทม. (>0 มม.)" if lang == "th" else "💧 Active BMA Rain Gauges (>0 mm)",
                    marker=dict(size=st_sizes, color="rgba(99, 102, 241, 0.72)"),
                    text=st_hovers,
                    hovertemplate="%{text}<extra></extra>",
                )
            )

    # 3. Network Graph Overlay (Edges + Diamond Stations + Circular Cameras)
    H = G
    if selected_community is not None and communities:
        keep = [n for n in G if communities.get(n) == selected_community]
        H = G.subgraph(keep).copy()
    elif min_component_size > 1 and len(G):
        keep = [n for c in nx.connected_components(nv.to_simple_undirected(G)) if len(c) >= min_component_size for n in c]
        H = G.subgraph(keep).copy()

    if show_network and len(H) > 0:
        if color_by == "community" and communities:
            node_color = {n: nv.COMMUNITY_PALETTE[communities.get(n, 0) % len(nv.COMMUNITY_PALETTE)] for n in H}
        elif color_by == "rain_effect":
            node_color = {n: nv.EFFECT_HEX.get(H.nodes[n].get("effect_label", ""), "#97c2fc") for n in H}
        elif color_by in nv.MEASURE_COLUMN:
            col = nv.MEASURE_COLUMN[color_by]
            m_map = {r.Node: float(getattr(r, col)) for r in cent_df.itertuples(index=False)}
            shown = list(H)
            vals = np.array([m_map[n] for n in shown])
            ranks = rankdata(vals)
            frac = (ranks - ranks.min()) / (ranks.max() - ranks.min()) if ranks.max() > ranks.min() else np.full(len(ranks), 0.5)
            node_color = {n: mcolors.to_hex(colormaps["viridis"](f)) for n, f in zip(shown, frac)}
        else:
            node_color = {n: "#38bdf8" for n in H}

        if show_edges:
            edges_by_color: dict[str, tuple[list, list]] = {}
            for u, v, _d in H.edges(data=True):
                ulat, ulon = H.nodes[u].get("lat"), H.nodes[u].get("lon")
                vlat, vlon = H.nodes[v].get("lat"), H.nodes[v].get("lon")
                if None in (ulat, ulon, vlat, vlon):
                    continue
                cu, cv = node_color.get(u, "#94a3b8"), node_color.get(v, "#94a3b8")
                e_hex = cu if cu == cv else "#cbd5e1"
                if e_hex not in edges_by_color:
                    edges_by_color[e_hex] = ([], [])
                edges_by_color[e_hex][0].extend([ulat, vlat, None])
                edges_by_color[e_hex][1].extend([ulon, vlon, None])
            first_edge = True
            for e_hex, (elats, elons) in edges_by_color.items():
                fig.add_trace(
                    go.Scattermap(
                        lat=elats,
                        lon=elons,
                        mode="lines",
                        name="เส้นเชื่อมโครงข่าย" if lang == "th" else "Network Edges",
                        legendgroup="edges",
                        showlegend=first_edge,
                        line=dict(width=3.2, color=e_hex),
                        opacity=0.88,
                        hoverinfo="skip",
                    )
                )
                first_edge = False

        # Rail stations as geometric diamonds
        rail_nodes = [n for n in H if H.nodes[n].get("kind") == "rail" and H.nodes[n].get("lat") is not None]
        if rail_nodes:
            d_deg = 0.00055
            first_rail = True
            for n in rail_nodes:
                rlat, rlon = H.nodes[n]["lat"], H.nodes[n]["lon"]
                r_hex = node_color.get(n, "#fbbf24")
                dark_hex = nv._darken_hex(r_hex, 0.55)
                comm_txt = f"<br>Community: #{communities[n]}" if communities and n in communities else ""
                fig.add_trace(
                    go.Scattermap(
                        lat=[rlat + d_deg, rlat, rlat - d_deg, rlat, rlat + d_deg],
                        lon=[rlon, rlon + d_deg, rlon, rlon - d_deg, rlon],
                        mode="lines",
                        fill="toself",
                        fillcolor=dark_hex,
                        line=dict(width=1.4, color="#ffffff"),
                        name="◆ สถานีรถไฟฟ้า" if lang == "th" else "◆ BTS / MRT Stations",
                        legendgroup="rail",
                        showlegend=first_rail,
                        text=f"<b>◆ {n}</b>{comm_txt}<br>Connected cameras: {H.degree(n)}",
                        hoverinfo="text",
                    )
                )
                first_rail = False

        # Camera nodes as bright community circles + white core
        cam_nodes = [n for n in H if H.nodes[n].get("kind") == "camera" and H.nodes[n].get("lat") is not None]
        if cam_nodes:
            slot_lookup = slot_df.set_index("camera_id") if not slot_df.empty else pd.DataFrame()
            cent_lookup = cent_df.set_index("Node")
            cam_lats = [H.nodes[n]["lat"] for n in cam_nodes]
            cam_lons = [H.nodes[n]["lon"] for n in cam_nodes]
            cam_hovers = []
            for n in cam_nodes:
                a = H.nodes[n]
                cid = int(a["camera_id"])
                comm_txt = f"<br>Community: #{communities[n]}" if communities and n in communities else ""
                eff = a.get("effect_pct")
                eff_txt = f"{eff:+.1f}%" if eff is not None else "n/a"
                btwn = float(cent_lookup.loc[n, "Betweenness"]) if n in cent_lookup.index else 0.0
                traf_line = ""
                if not slot_lookup.empty and cid in slot_lookup.index:
                    sr = slot_lookup.loc[cid]
                    if isinstance(sr, pd.DataFrame):
                        sr = sr.iloc[0]
                    traf_line = f"<br>{cls_lbl}: <b>{float(sr[veh_col]):.2f}</b> (Total {float(sr['total']):.1f})"
                cam_hovers.append(
                    f"<b>● {n} — {a.get('location_th', '')}</b>{comm_txt}"
                    f"<br>Links: {H.degree(n)} | Betweenness: {btwn:.3f}{traf_line}"
                    f"<br>Rain effect: {eff_txt}"
                )
            fig.add_trace(
                go.Scattermap(
                    lat=cam_lats,
                    lon=cam_lons,
                    mode="markers",
                    name="● กล้อง CCTV" if lang == "th" else "● CCTV Cameras",
                    legendgroup="cameras",
                    marker=dict(size=13, color=[node_color[n] for n in cam_nodes], opacity=0.96),
                    text=cam_hovers,
                    hovertemplate="%{text}<extra></extra>",
                )
            )
            fig.add_trace(
                go.Scattermap(
                    lat=cam_lats,
                    lon=cam_lons,
                    mode="markers",
                    name="CCTV Core",
                    legendgroup="cameras",
                    showlegend=False,
                    marker=dict(size=5, color="#ffffff", opacity=0.95),
                    hoverinfo="skip",
                )
            )
    elif not slot_df.empty:
        # Subtle hoverable camera dots when network overlay is turned off
        hovers = [
            f"<b>Cam #{int(r.camera_id)} — {getattr(r, 'location_th', '') or getattr(r, 'location_en', '')}</b><br>{cls_lbl}: <b>{float(getattr(r, veh_col)):.2f}</b>"
            for r in slot_df.itertuples(index=False)
        ]
        fig.add_trace(
            go.Scattermap(
                lat=slot_df["latitude"],
                lon=slot_df["longitude"],
                mode="markers",
                name="กล้อง CCTV" if lang == "th" else "CCTV Cameras",
                marker=dict(size=7, color="rgba(255, 255, 255, 0.78)"),
                text=hovers,
                hovertemplate="%{text}<extra></extra>",
            )
        )

    lats = [H.nodes[n]["lat"] for n in H if H.nodes[n].get("lat") is not None] if len(H) else []
    lons = [H.nodes[n]["lon"] for n in H if H.nodes[n].get("lon") is not None] if len(H) else []
    if not lats and not slot_df.empty:
        lats = slot_df["latitude"].tolist()
        lons = slot_df["longitude"].tolist()
    center_lat = float(np.mean(lats)) if lats else 13.7563
    center_lon = float(np.mean(lons)) if lons else 100.5018
    span = max((max(lats) - min(lats)) if len(lats) > 1 else 0.0, (max(lons) - min(lons)) if len(lons) > 1 else 0.0)
    zoom = 13.4 if span < 0.015 else (12.4 if span < 0.04 else (11.5 if span < 0.10 else 11.15))

    fig.update_layout(
        map=dict(
            style="carto-darkmatter",
            center=dict(lat=center_lat, lon=center_lon),
            zoom=zoom,
        ),
        height=640,
        margin=dict(l=0, r=0, t=10, b=0),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="left",
            x=0,
            bgcolor="rgba(15, 23, 42, 0.82)",
            font=dict(color="#f8fafc", size=12),
        ),
    )
    return fig


def render_dashboard() -> None:
    if len(UI["en"].get("tabs", [])) != 8 or "net_show_hm" not in UI["en"]:
        import importlib
        import DataAnalysis.i18n as _i18n
        importlib.reload(_i18n)
        UI.clear()
        UI.update(_i18n.UI)

    if "lang" not in st.session_state:
        st.session_state["lang"] = "en"
    lang = st.session_state["lang"]
    cls_names = CLASS_NAMES_BY_LANG.get(lang, CLASS_NAMES)
    lbl_map = LABEL_TEXT_BY_LANG.get(lang, LABEL_TEXT)
    seg_map = SEGMENT_NAMES_BY_LANG.get(lang, SEGMENT_NAMES)
    win_map = WINDOW_NAMES_BY_LANG.get(lang, WINDOW_NAMES)
    heat_options = HEAT_OPTIONS_BY_LANG.get(lang, HEAT_OPTIONS_BY_LANG["en"])

    st.set_page_config(page_title=tr("page_title", lang), layout="wide")
    hdr_col, lang_col = st.columns([6, 1])
    with hdr_col:
        st.title(tr("main_title", lang))
        st.caption(tr("subtitle", lang))
    with lang_col:
        st.write("")
        st.button(
            tr("toggle_btn", lang),
            key="lang_toggle_btn",
            on_click=_toggle_lang,
            help=tr("toggle_help", lang),
            width="stretch",
        )

    if not CATALOG_PATH.exists():
        st.error(f"PyDuckLake catalog not found at `{CATALOG_PATH}`. Run `python DataEngineering/lakehouse_pipeline.py` first.")
        st.stop()

    required = ["camera", "camera_hour", "city_effect", "camera_effect", "natural_experiment"]
    missing = [name for name in required if gold_table(name).empty]
    if missing:
        st.error("Missing Gold tables in PyDuckLake: " + ", ".join(missing) + ". Run `python -m DataAnalysis.rain.run_all`.")
        st.stop()

    city = gold_table("city_effect")
    stratified = gold_table("stratified_effects")
    timing = gold_table("rain_timing")
    overall = city[city["window"] == "all"].set_index("cls")
    hours = gold_table("camera_hour")
    hours["hour_ts"] = pd.to_datetime(hours["hour_ts"]).dt.tz_localize(None)
    hours["date"] = hours["hour_ts"].dt.date

    quality = load_frame_quality()
    if not quality.empty:
        hours = hours.merge(quality[["camera_id", "hour_ts", "avg_bytes"]], on=["camera_id", "hour_ts"], how="left")
    else:
        hours["avg_bytes"] = 20000.0
    hours["avg_bytes"] = hours["avg_bytes"].fillna(20000.0)

    cam_meta = load_cameras_silver()
    cameras = gold_table("camera").merge(gold_table("camera_effect"), on="camera_id", how="left")
    if "location_th" not in cameras.columns:
        cameras = cameras.merge(cam_meta, on="camera_id", how="left")
    elif not cam_meta.empty:
        meta_idx = cam_meta.set_index("camera_id")
        for col in ("location_th", "location_en"):
            cameras[col] = cameras[col].fillna(cameras["camera_id"].map(meta_idx[col]))
    cameras["label"] = cameras["label"].fillna("no matched rainy hours")
    cameras["n_wet_hours"] = cameras["n_wet_hours"].fillna(0).astype(int)
    for col in ("location_th", "location_en"):
        cameras[col] = cameras[col].fillna("") if col in cameras.columns else ""

    # ---------------- Sidebar Parameter Sliders ----------------
    with st.sidebar:
        st.header(tr("sidebar_header", lang))
        with st.expander(tr("exp_ts", lang), expanded=True):
            all_dates = sorted(hours["date"].unique())
            chosen_dates = st.multiselect(tr("dates", lang), all_dates, default=all_dates)
            chosen_classes = st.multiselect(
                tr("veh_classes", lang),
                ["motorcycle", "car", "total", "bus", "truck"],
                default=["motorcycle", "car"],
                format_func=lambda x: cls_names.get(x, x),
            )
            exclude_blank_hours = st.checkbox(
                tr("excl_blank", lang),
                value=True,
                help=tr("excl_blank_help", lang),
            )

        with st.expander(tr("exp_map", lang), expanded=True):
            map_height = st.slider(tr("map_height", lang), min_value=520, max_value=960, value=760, step=20)
            all_labels = sorted(cameras["label"].unique())
            selected_labels = st.multiselect(
                tr("cam_filter", lang),
                all_labels,
                default=all_labels,
                format_func=lambda x: lbl_map.get(x, x),
            )
            min_wet_slider = st.slider(tr("min_wet", lang), 0, int(cameras["n_wet_hours"].max()), 0)
            heat_choice = st.selectbox(tr("traffy_overlay", lang), list(heat_options.keys()))
            show_rail = st.checkbox(tr("show_rail", lang), value=True)
            show_districts = st.checkbox(tr("show_dist", lang), value=False)
            districts_geojson = load_districts_geojson() if show_districts else None

        with st.expander(tr("exp_net", lang), expanded=False):
            rail_radius = st.slider(tr("rail_rad", lang), 300, 1500, 800, step=100)
            cam_radius = st.slider(tr("cam_rad", lang), 400, 2000, 900, step=100)
            k_rail = st.slider(tr("k_rail", lang), 1, 3, 1, step=1)
            k_cam = st.slider(tr("k_cam", lang), 0, 3, 2, step=1)
            net_communities = st.checkbox(tr("net_comm", lang), value=True)
            net_layout = st.selectbox(tr("net_layout", lang), nv.LAYOUTS, index=0)
            net_size_by = st.selectbox(tr("net_size", lang), ["degree", "betweenness", "closeness", "pagerank", "single size"], index=0)
            net_color_by = st.selectbox(tr("net_color", lang), (["community"] if net_communities else []) + ["rain_effect", "degree", "betweenness", "closeness", "pagerank"])
            net_scale = st.slider(tr("net_scale", lang), 600, 2200, 1350, step=50)
            net_size_range = st.slider(tr("net_range", lang), 6, 48, (10, 30), step=2)
            net_noverlap = st.checkbox(tr("net_noverlap", lang), value=False)
            net_labels_n = st.slider(tr("net_labels_n", lang), 0, 100, 35, step=5)
            net_font_size = st.slider(tr("net_font", lang), 8, 28, 13, step=1)
            net_min_comp = st.slider(tr("net_min_comp", lang), 1, 15, 2, step=1)
            net_show_edges = st.checkbox(tr("net_edges", lang), value=True)

        with st.expander(tr("exp_sim", lang), expanded=False):
            sim_rain = st.slider(tr("sim_rain", lang), 0.0, 35.0, 5.0, step=0.5)
            sim_hod = st.slider(tr("sim_hod", lang), 6, 21, 17, step=1)
            sim_weekend = st.checkbox(tr("sim_weekend", lang), value=False)
            sim_rail_dist = st.slider(tr("sim_rail_dist", lang), 50, 3000, 450, step=50)
            sim_near_shelter = st.checkbox(tr("sim_shelter", lang), value=True)
            sim_base_total = st.slider(tr("sim_base", lang), 3.0, 35.0, 14.0, step=0.5)
            sim_temp = st.slider(tr("sim_temp", lang), 24.0, 36.0, 29.0, step=0.5)
            sim_vis = st.slider(tr("sim_vis", lang), 2.0, 12.0, 8.0, step=0.5)

    # ---------------- Executive KPI Strip ----------------
    st.info(tr("kpi_banner", lang))
    k1, k2, k3, k4 = st.columns(4)
    kpi_titles = (tr("kpi_all", lang), tr("kpi_cars", lang), tr("kpi_moto", lang))
    for col, cls, title in zip((k1, k2, k3), ("total", "car", "motorcycle"), kpi_titles):
        r = overall.loc[cls]
        col.metric(
            title,
            pct(r["effect_pct"]),
            help=tr("kpi_help", lang, lo=pct(r["ci_low"]), hi=pct(r["ci_high"]), n=int(r["n_wet_hours"])),
        )
    wd = set(timing[timing["day_type"] == "weekday"]["hour"]) if not timing.empty else set()
    we = set(timing[timing["day_type"] == "weekend"]["hour"]) if not timing.empty else set()
    k4.metric(tr("kpi_overlap", lang), tr("kpi_overlap_hrs", lang, n=len(wd & we)), help=tr("kpi_overlap_help", lang))

    tabs = st.tabs(UI[lang]["tabs"])

    # ---------------- TAB 1: OVERVIEW ----------------
    with tabs[0]:
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(plot_ci_forest(city, "window", win_map, tr("ci_title_win", lang), tr("ci_x", lang), lang=lang), width="stretch")
        with c2:
            if not stratified.empty:
                st.plotly_chart(plot_ci_forest(stratified, "segment", seg_map, tr("ci_title_seg", lang), tr("ci_x", lang), lang=lang), width="stretch")
        class_eff = gold_table("class_effect")
        if not class_eff.empty:
            st.plotly_chart(plot_ci_forest(class_eff, "cls", cls_names, tr("class_title", lang), tr("ci_x", lang), lang=lang),
                            width="stretch")
            st.caption(tr("class_note", lang))
        if not timing.empty:
            st.plotly_chart(plot_rain_timing(timing, lang=lang), width="stretch")
        st.warning(tr("timing_warn", lang))
        with st.expander(tr("why_dec_exp", lang)):
            st.markdown(tr("why_dec_md", lang))

    # ---------------- TAB 2: TIME SERIES & ANOMALIES ----------------
    with tabs[1]:
        subset = hours[hours["date"].isin(chosen_dates)].copy()
        if exclude_blank_hours:
            subset = subset[subset["avg_bytes"] >= 3000]
        if not subset.empty and chosen_classes:
            trend = subset.groupby("hour_ts", as_index=False).agg(
                total=("total", "mean"),
                car=("car", "mean"),
                motorcycle=("motorcycle", "mean"),
                bus=("bus", "mean"),
                truck=("truck", "mean"),
                mean_rain_mm=("rain_mm", "mean"),
                cameras=("camera_id", "nunique"),
                wet_cameras=("wet", "sum"),
                frames=("n_frames", "sum"),
            )
            st.plotly_chart(plot_hourly_dual_axis(trend, chosen_classes, lang=lang), width="stretch")
        else:
            st.info(tr("ts_empty", lang))

        rebound = gold_table("rebound")
        onset = gold_table("rain_onset")
        if not onset.empty:
            st.plotly_chart(plot_ci_forest(onset, "offset_h", tr("onset_groups", lang), tr("onset_title", lang),
                                           tr("onset_x", lang), lang=lang), width="stretch")
            st.caption(tr("onset_note", lang))

        if not rebound.empty:
            st.plotly_chart(plot_rebound(rebound, lang=lang), width="stretch")

        st.info(tr("outage_info", lang))

    # ---------------- TAB 3: TALL PYDECK SPATIAL MAP ----------------
    with tabs[2]:
        rail_df = load_rail_stations()
        traffy_df = load_traffy()
        filtered = cameras[cameras["label"].isin(selected_labels) & (cameras["n_wet_hours"] >= min_wet_slider)].copy()
        st.caption(tr("map_cap", lang, shown=len(filtered), total=len(cameras), h=map_height))
        if not filtered.empty:
            deck = build_pydeck_map(
                filtered, rail_df, traffy_df, heat_options[heat_choice], show_rail, show_districts, map_height, lang=lang,
            )
            st.pydeck_chart(deck, width="stretch", height=map_height)
            cols_show = ["camera_id", "location_th", "location_en", "label", "effect_pct", "ci_low", "ci_high",
                         "n_wet_hours", "gauge", "gauge_dist_m", "rail_dist_m", "near_rail", "near_shelter"]
            avail = [c for c in cols_show if c in filtered.columns]
            st.dataframe(filtered[avail].sort_values("effect_pct", na_position="last"), width="stretch", hide_index=True)
        else:
            st.info(tr("map_empty", lang))

    # ---------------- TAB 4: INTERACTIVE PYVIS + NETWORKX ----------------
    with tabs[3]:
        rail_df = load_rail_stations()
        st.subheader(tr("net_subhdr", lang))
        G = nv.build_bangkok_network(
            cameras, rail_df, rail_radius_m=rail_radius, cam_radius_m=cam_radius, k_rail=k_rail, k_cam=k_cam,
        )
        cent_df = nv.compute_centralities(G)
        communities = nv.detect_communities(G) if net_communities else None
        if communities:
            cent_df.insert(1, "Community", cent_df["Node"].map(communities))
        cam_links_df, comm_summary_df = nv.connection_summary_tables(G, communities)

        stats = nv.compute_basic_stats(G)
        s_cols = st.columns(6)
        m_lbls = UI[lang]["net_metrics"]
        s_cols[0].metric(m_lbls[0], stats["Nodes"])
        s_cols[1].metric(m_lbls[1], stats["Edges"])
        s_cols[2].metric(m_lbls[2], len(set(communities.values())) if communities else 0)
        s_cols[3].metric(m_lbls[3], stats["Diameter"])
        s_cols[4].metric(m_lbls[4], f"{stats['Avg Clustering']:.3f}")
        s_cols[5].metric(m_lbls[5], f"{stats['Avg Path Length']:.2f}")

        selected_comm = None
        all_cl_label = tr("net_all_clusters", lang)
        if communities and not comm_summary_df.empty:
            multi_comms = comm_summary_df[comm_summary_df["Cameras"] + comm_summary_df["Stations"] >= 2]
            labels_map = {
                tr(
                    "net_comm_fmt",
                    lang,
                    cid=int(r["Community"]),
                    cams=int(r["Cameras"]),
                    st=int(r["Stations"]),
                    hubs=r["Station Hubs"] or tr("net_corr_only", lang),
                ): int(r["Community"])
                for _, r in multi_comms.iterrows()
            }
            pick = st.selectbox(tr("net_zoom", lang), [all_cl_label] + list(labels_map.keys()))
            if pick != all_cl_label:
                selected_comm = labels_map[pick]

        html_content = nv.render_pyvis_html(
            G,
            cent_df,
            communities=communities,
            layout=net_layout,
            size_by=net_size_by,
            color_by=net_color_by,
            node_size_range=net_size_range,
            scale_factor=float(net_scale),
            no_overlap=net_noverlap,
            font_size=net_font_size,
            label_top_n=net_labels_n,
            min_component_size=net_min_comp,
            show_edges=net_show_edges,
            selected_community=selected_comm,
        )
        st.iframe(html_content, height=740)

        dl_col, rand_col = st.columns([1, 2])
        with dl_col:
            st.download_button(
                tr("net_dl", lang),
                data=html_content,
                file_name="bangkok_cctv_network.html",
                mime="text/html",
            )
        with rand_col:
            if st.checkbox(tr("net_rand", lang)):
                st.dataframe(nv.compare_with_random(G).round(3), width="stretch")

        st.subheader(tr("net_spatial_hdr", lang))
        st.caption(tr("net_spatial_cap", lang))

        hm_base = hours.copy()
        if exclude_blank_hours:
            hm_base = hm_base[hm_base["avg_bytes"] >= 3000]
        cam_geo = cameras[["camera_id", "latitude", "longitude", "location_th", "location_en"]].drop_duplicates("camera_id")
        hm_base = hm_base.merge(cam_geo, on="camera_id", how="inner").dropna(subset=["latitude", "longitude"])
        rain_stns = load_rain_stations_hourly()

        avail_dates = sorted(hm_base["date"].unique())
        all_dates_lbl = tr("hm_all_dates", lang)
        date_options = [all_dates_lbl] + list(avail_dates)

        def _fmt_date_opt(opt):
            return all_dates_lbl if opt == all_dates_lbl else pd.Timestamp(opt).strftime("%Y-%m-%d (%a)")

        c_date, c_cls, c_rad, c_op = st.columns([1.8, 1.6, 1.3, 1.2])
        with c_date:
            default_date_idx = min(len(date_options) - 1, 5)
            picked_date = st.selectbox(
                tr("hm_date", lang),
                date_options,
                index=default_date_idx,
                format_func=_fmt_date_opt,
                key="hm_date_sel",
            )
        with c_cls:
            hm_veh_cls = st.selectbox(
                tr("hm_cls", lang),
                ["total", "car", "motorcycle", "bus", "truck"],
                index=0,
                format_func=lambda x: cls_names.get(x, x),
                key="hm_cls_sel",
            )
        with c_rad:
            hm_radius = st.slider(tr("hm_radius", lang), min_value=18, max_value=64, value=38, step=2, key="hm_rad_sld")
        with c_op:
            hm_opacity = st.slider(
                "ความทึบแสง" if lang == "th" else "Opacity",
                min_value=0.2, max_value=1.0, value=0.82, step=0.05, key="hm_op_sld",
            )

        min_h = int(hm_base["hod"].min()) if not hm_base.empty else 6
        max_h = int(hm_base["hod"].max()) if not hm_base.empty else 21
        c_hr, c_t1, c_t2, c_t3 = st.columns([2.4, 1.1, 1.2, 1.4])
        with c_hr:
            hm_hod = st.slider(
                tr("hm_hour", lang),
                min_value=min_h, max_value=max_h, value=min(max(17, min_h), max_h),
                step=1, format="%02d:00", key="hm_hod_sld",
            )
        with c_t1:
            st.write(""); st.write("")
            show_hm_layer = st.checkbox(tr("net_show_hm", lang), value=True, key="net_hm_chk")
        with c_t2:
            st.write(""); st.write("")
            hm_show_rain = st.checkbox(tr("hm_rain_toggle", lang), value=True, key="hm_rain_chk")
        with c_t3:
            st.write(""); st.write("")
            show_net_layer = st.checkbox(tr("net_show_net", lang), value=True, key="net_ov_chk")

        if picked_date == all_dates_lbl:
            day_df = hm_base
            slot_raw = hm_base[hm_base["hod"] == hm_hod]
            slot_df = (
                slot_raw.groupby(["camera_id", "latitude", "longitude", "location_th", "location_en"], as_index=False)
                .agg(
                    total=("total", "mean"), car=("car", "mean"), motorcycle=("motorcycle", "mean"),
                    bus=("bus", "mean"), truck=("truck", "mean"), rain_mm=("rain_mm", "mean"),
                    wet=("wet", "any"), total_base=("total_base", "mean"),
                    car_base=("car_base", "mean"), motorcycle_base=("motorcycle_base", "mean"),
                )
            )
            rain_stns_day = rain_stns
            rain_stns_slot = (
                rain_stns[rain_stns["hod"] == hm_hod]
                .groupby(["station_code", "station", "latitude", "longitude"], as_index=False)["rain_mm"]
                .mean()
                if not rain_stns.empty else rain_stns
            )
        else:
            day_df = hm_base[hm_base["date"] == picked_date]
            slot_df = day_df[day_df["hod"] == hm_hod].copy()
            rain_stns_day = rain_stns[rain_stns["date"] == picked_date] if not rain_stns.empty else rain_stns
            rain_stns_slot = rain_stns_day[rain_stns_day["hod"] == hm_hod] if not rain_stns_day.empty else rain_stns_day

        if not slot_df.empty:
            n_wet_cams = int(((slot_df["rain_mm"].fillna(0.0) > 0.0) | (slot_df["wet"].fillna(False).astype(bool))).sum())
            max_cam_mm = float(slot_df["rain_mm"].fillna(0.0).max())
            max_stn_mm = float(rain_stns_slot["rain_mm"].max()) if not rain_stns_slot.empty else 0.0
            peak_mm = max(max_cam_mm, max_stn_mm)
            n_wet_stns = int(rain_stns_slot["station_code"].nunique()) if not rain_stns_slot.empty else 0
            mean_v = float(slot_df[hm_veh_cls].mean())

            base_col = f"{hm_veh_cls}_base"
            delta_str = None
            if base_col in slot_df.columns and slot_df[base_col].notna().any():
                b_mean = float(slot_df[base_col].mean())
                if b_mean > 0:
                    delta_str = f"{(mean_v - b_mean) / b_mean * 100.0:+.1f}% vs dry base"

            top_row = slot_df.sort_values(hm_veh_cls, ascending=False).iloc[0]
            top_name = str(top_row["location_th"] or top_row["location_en"] or f"Cam #{int(top_row['camera_id'])}")
            top_short = top_name[:22] + ("…" if len(top_name) > 22 else "")

            mk1, mk2, mk3, mk4 = st.columns([1.0, 1.3, 1.9, 1.6])
            mk1.metric(tr("hm_kpi_cams", lang), f"{len(slot_df)} / 100")
            mk2.metric(tr("hm_kpi_mean", lang, cls=cls_names.get(hm_veh_cls, hm_veh_cls)), f"{mean_v:.2f}", delta=delta_str)
            if n_wet_cams > 0 or n_wet_stns > 0:
                rain_status = f"🌧️ {tr('hm_raining', lang, n_wet=n_wet_cams, max_mm=peak_mm)}"
                rain_sub = f"{n_wet_stns} BMA gauges > 0 mm" if lang == "en" else f"สถานีวัดฝนเปียก {n_wet_stns} แห่ง"
                mk3.metric(tr("hm_kpi_rain", lang), rain_status, delta=rain_sub, delta_color="inverse")
            else:
                mk3.metric(tr("hm_kpi_rain", lang), f"☀️ {tr('hm_dry', lang)}")
            mk4.metric(
                tr("hm_kpi_peak", lang),
                f"{float(top_row[hm_veh_cls]):.1f} veh",
                delta=f"#{int(top_row['camera_id'])} {top_short}",
                delta_color="off",
            )

        zmax_global = float(hm_base[hm_veh_cls].quantile(0.98)) if not hm_base.empty else 25.0
        fig_combined = build_combined_network_heatmap_fig(
            G=G,
            cent_df=cent_df,
            slot_df=slot_df,
            veh_col=hm_veh_cls,
            zmax=zmax_global,
            communities=communities,
            color_by=net_color_by,
            size_by=net_size_by,
            min_component_size=net_min_comp,
            selected_community=selected_comm,
            show_heatmap=show_hm_layer,
            show_rain=hm_show_rain,
            show_network=show_net_layer,
            show_edges=net_show_edges,
            radius_px=hm_radius,
            opacity=hm_opacity,
            rain_stations_slot=rain_stns_slot,
            districts_geojson=districts_geojson,
            lang=lang,
        )
        st.plotly_chart(fig_combined, width="stretch")

        if not day_df.empty:
            st.subheader(tr("hm_strip_hdr", lang))
            fig_strip = plot_day_traffic_rain_strip(
                day_df,
                veh_col=hm_veh_cls,
                selected_hod=hm_hod,
                rain_stations_day=rain_stns_day,
                lang=lang,
            )
            st.plotly_chart(fig_strip, width="stretch")

        raw_links = cam_links_df if selected_comm is None else cam_links_df[cam_links_df["Community"] == selected_comm]
        view_links, view_comms = localize_network_tables(raw_links, comm_summary_df, lang)

        st.subheader(tr("net_links_hdr", lang))
        st.dataframe(view_links, width="stretch", height=320, hide_index=True)

        if not comm_summary_df.empty:
            st.subheader(tr("net_comms_hdr", lang))
            st.dataframe(view_comms, width="stretch", height=260, hide_index=True)

        left_n, right_n = st.columns(2)
        with left_n:
            st.subheader(tr("net_deg_hdr", lang))
            scale_opts = UI[lang]["net_scale_opts"]
            scale_mode = st.radio(tr("net_scale_radio", lang), scale_opts, horizontal=True)
            fig_deg = nv.plot_degree_distribution(G, log_log=(scale_mode == scale_opts[1]))
            st.pyplot(fig_deg, width="stretch")
        with right_n:
            st.subheader(tr("net_cent_hdr", lang))
            st.dataframe(cent_df.sort_values("Betweenness", ascending=False), width="stretch", height=400, hide_index=True)

    # ---------------- TAB 5: SUPERVISED ML & CORRELATIONS ----------------
    with tabs[4]:
        st.subheader(tr("ml_subhdr", lang))
        ml_metrics = gold_table("ml_metrics")
        ml_imp = gold_table("ml_feature_importance")
        ml_preds = gold_table("ml_predictions")
        corr_df = gold_table("rain_correlations")

        if ml_metrics.empty:
            st.warning(tr("ml_missing", lang))
        else:
            st.markdown(tr("ml_desc", lang))
            st.dataframe(ml_metrics, width="stretch", hide_index=True)

            m_left, m_right = st.columns(2)
            with m_left:
                if not ml_imp.empty:
                    imp_target = st.selectbox(tr("ml_imp_sel", lang), sorted(ml_imp["target"].unique()))
                    sub_imp = ml_imp[ml_imp["target"] == imp_target].head(10).sort_values("importance_mean")
                    fig_imp = px.bar(
                        sub_imp, x="importance_mean", y="feature", orientation="h",
                        error_x="importance_std",
                        labels={"importance_mean": tr("ml_imp_x", lang), "feature": tr("ml_imp_y", lang)},
                        title=tr("ml_imp_title", lang, tgt=imp_target),
                    )
                    fig_imp.update_layout(height=380, margin=dict(l=15, r=20, t=58, b=36),
                                          paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
                    st.plotly_chart(fig_imp, width="stretch")
            with m_right:
                if not ml_preds.empty:
                    wet_tag = tr("ml_pred_wet", lang)
                    dry_tag = tr("ml_pred_dry", lang)
                    ml_preds["weather"] = np.where(ml_preds["rain_mm"] >= 1.0, wet_tag, dry_tag)
                    fig_pred = px.scatter(
                        ml_preds, x="actual", y="predicted", color="weather", opacity=0.65,
                        color_discrete_map={dry_tag: "#5bd3dd", wet_tag: "#f7aa58"},
                        hover_data=["camera_id", "hod", "rain_mm"],
                        labels={"actual": tr("ml_pred_x", lang), "predicted": tr("ml_pred_y", lang)},
                        title=tr("ml_pred_title", lang),
                    )
                    max_v = float(max(ml_preds["actual"].max(), ml_preds["predicted"].max(), 1.0))
                    fig_pred.add_shape(type="line", x0=0, y0=0, x1=max_v, y1=max_v, line=dict(dash="dash", color="#7993a9"))
                    fig_pred.update_layout(height=380, margin=dict(l=15, r=20, t=58, b=48),
                                           legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5),
                                           paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
                    st.plotly_chart(fig_pred, width="stretch")

            st.subheader(tr("sim_subhdr", lang))
            feat_df, sim_models = load_scenario_models()
            ratio_m = float(feat_df["motorcycle_base"].sum() / max(feat_df["total_base"].sum(), 1e-6))
            ratio_c = float(feat_df["car_base"].sum() / max(feat_df["total_base"].sum(), 1e-6))
            sim_row = pd.DataFrame([{
                "hod": sim_hod,
                "weekend": int(sim_weekend),
                "is_rush": int(sim_hod in {7, 8, 9, 17, 18, 19, 20}),
                "rain_mm": sim_rain,
                "wet": int(sim_rain >= 1.0),
                "heavy": int(sim_rain >= 5.0),
                "temperature_2m": sim_temp,
                "relative_humidity_2m": float(feat_df["relative_humidity_2m"].median()),
                "cloud_cover": 90.0 if sim_rain >= 1.0 else 45.0,
                "visibility_km": sim_vis,
                "wind_kt": float(feat_df["wind_kt"].median()),
                "latitude": float(feat_df["latitude"].median()),
                "longitude": float(feat_df["longitude"].median()),
                "rail_dist_m": sim_rail_dist,
                "gauge_dist_m": float(feat_df["gauge_dist_m"].median()),
                "near_rail": int(sim_rail_dist <= 500),
                "near_shelter": int(sim_near_shelter),
                "in_flood_area": 0,
                "max_flood_cm": 5.0 if sim_rain >= 10.0 else 0.0,
                "fm91_rain": 2.0 if sim_rain >= 1.0 else 0.0,
                "fm91_congestion": 2.0 if sim_rain >= 5.0 else 0.0,
                "total_base": sim_base_total,
                "car_base": sim_base_total * ratio_c,
                "motorcycle_base": sim_base_total * ratio_m,
            }])[WITH_BASELINE_FEATURES]
            dry_row = sim_row.copy()
            dry_row["rain_mm"], dry_row["wet"], dry_row["heavy"], dry_row["max_flood_cm"] = 0.0, 0, 0, 0.0
            sc1, sc2, sc3 = st.columns(3)
            for col, tgt, label in zip((sc1, sc2, sc3), ("total", "car", "motorcycle"), UI[lang]["sim_cards"]):
                pw = float(sim_models[tgt].predict(sim_row)[0])
                pdry = float(sim_models[tgt].predict(dry_row)[0])
                delta = 100.0 * (pw / max(pdry, 0.01) - 1.0)
                col.metric(label, tr("sim_unit", lang, val=pw), tr("sim_delta", lang, delta=delta))

        if not corr_df.empty:
            st.subheader(tr("corr_subhdr", lang))
            scope_choice = st.radio(
                tr("corr_scope", lang),
                ["hourly_camera", "camera_effect"],
                horizontal=True,
                format_func=lambda s: tr("corr_hourly", lang) if s == "hourly_camera" else tr("corr_cam", lang),
            )
            sub_c = corr_df[corr_df["scope"] == scope_choice].copy()
            fig_corr = px.bar(
                sub_c, x="pearson_r", y="feature_label", color="target", barmode="group", orientation="h",
                labels={"pearson_r": tr("corr_x", lang), "feature_label": tr("corr_y", lang), "target": tr("corr_t", lang)},
                title=tr("corr_title", lang),
            )
            fig_corr.add_vline(x=0, line_dash="dash", line_color="#7993a9")
            fig_corr.update_layout(height=450, margin=dict(l=20, r=20, t=58, b=48),
                                   paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_corr, width="stretch")

    # ---------------- TAB 6: HYPOTHESES, FLOOD & NEWS ----------------
    with tabs[5]:
        nat = gold_table("natural_experiment")
        if not nat.empty:
            st.subheader(tr("hyp_1", lang))
            st.plotly_chart(
                plot_ci_forest(nat, "cls", cls_names, tr("hyp_1_title", lang), tr("hyp_1_x", lang), lang=lang),
                width="stretch",
            )
            st.caption(tr("hyp_1_cap", lang))

        h1, h2 = st.columns(2)
        with h1:
            st.subheader(tr("hyp_2", lang))
            denser_share = gold_table("denser_share")
            if not denser_share.empty:
                m = denser_share.melt(id_vars="feature", value_vars=["denser_share", "other_share"], var_name="group", value_name="share")
                m["share_pct"] = m["share"] * 100.0
                feat_lbls = (
                    {"near_rail": "ใกล้ BTS/MRT (<=500 ม.)", "near_shelter": "ใกล้จุดหลบฝน (<=150 ม.)", "in_flood_area": "ในกลุ่มจุดน้ำท่วม (<=100 ม.)"}
                    if lang == "th"
                    else {"near_rail": "Near BTS/MRT (<=500 m)", "near_shelter": "Near Shelter (<=150 m)", "in_flood_area": "In Flood Cluster (<=100 m)"}
                )
                grp_lbls = (
                    {"denser_share": "5 กล้องที่รถแน่นขึ้น", "other_share": "71 กล้องที่เหลือ"}
                    if lang == "th"
                    else {"denser_share": "5 Denser Cameras", "other_share": "71 Other Cameras"}
                )
                m["feature_label"] = m["feature"].map(feat_lbls).fillna(m["feature"])
                m["group_label"] = m["group"].map(grp_lbls)
                y_pct_lbl = "% ของกล้อง" if lang == "th" else "% of Cameras"
                fig_d = px.bar(m, x="feature_label", y="share_pct", color="group_label", barmode="group",
                               color_discrete_map={grp_lbls["denser_share"]: "#ff7887", grp_lbls["other_share"]: "#5bd3dd"},
                               labels={"feature_label": "", "share_pct": y_pct_lbl, "group_label": ""})
                fig_d.update_layout(height=340, margin=dict(l=15, r=15, t=24, b=64),
                                    legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5),
                                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig_d, width="stretch")

        with h2:
            st.subheader(tr("hyp_3", lang))
            flood = gold_table("flood_sensor_hours")
            if not flood.empty:
                flood_cp = flood.copy()
                flood_cp["hour_ts"] = pd.to_datetime(flood_cp["hour_ts"]).dt.tz_localize(None)
                phet = hours[hours["camera_id"].isin([250, 256])].merge(flood_cp[["hour_ts", "flood_cm"]], on="hour_ts", how="inner")
                if not phet.empty:
                    comp = phet.groupby("camera_id", as_index=False)[["car", "car_base", "motorcycle", "motorcycle_base"]].mean()
                    cm = comp.melt(id_vars="camera_id", var_name="series", value_name="avg_vehicles")
                    cm["camera_label"] = cm["camera_id"].map(
                        {250: "กล้อง 250 (เพชรบุรี 38)", 256: "กล้อง 256 (เพชรบุรี 27)"}
                        if lang == "th"
                        else {250: "Cam 250 (Phetchaburi 38)", 256: "Cam 256 (Phetchaburi 27)"}
                    )
                    cm["series_name"] = cm["series"].map(
                        {"car": "รถยนต์ (น้ำท่วม >=5 ซม.)", "car_base": "รถยนต์ (ค่าฐานแห้ง)",
                         "motorcycle": "มอเตอร์ไซค์ (น้ำท่วม >=5 ซม.)", "motorcycle_base": "มอเตอร์ไซค์ (ค่าฐานแห้ง)"}
                        if lang == "th"
                        else {"car": "Cars (Flood >= 5cm)", "car_base": "Cars (Dry Base)",
                              "motorcycle": "Motorcycles (Flood >= 5cm)", "motorcycle_base": "Motorcycles (Dry Base)"}
                    )
                    y_avg_lbl = "รถเฉลี่ย / เฟรม" if lang == "th" else "Mean vehicles/frame"
                    fig_p = px.bar(cm, x="camera_label", y="avg_vehicles", color="series_name", barmode="group",
                                   labels={"camera_label": "", "avg_vehicles": y_avg_lbl, "series_name": ""})
                    fig_p.update_layout(height=340, margin=dict(l=15, r=15, t=24, b=64),
                                        legend=dict(orientation="h", yanchor="top", y=-0.20, xanchor="center", x=0.5),
                                        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
                    st.plotly_chart(fig_p, width="stretch")
                st.caption(tr("hyp_3_cap", lang))

        f1, f2 = st.columns(2)
        with f1:
            st.subheader(tr("hyp_4", lang))
            traffy_df = load_traffy()
            if not traffy_df.empty:
                cats = (
                    ["ถนน (is_road)", "รถติด (is_traffic)", "น้ำท่วม (is_flood)", "ทางเท้า (is_sidewalk)"]
                    if lang == "th"
                    else ["Road (is_road)", "Traffic (is_traffic)", "Flood (is_flood)", "Sidewalk (is_sidewalk)"]
                )
                cat_lbl = "หมวดหมู่" if lang == "th" else "Category"
                cnt_lbl = "จำนวนเรื่อง" if lang == "th" else "Count"
                t_counts = pd.DataFrame({
                    cat_lbl: cats,
                    cnt_lbl: [int(traffy_df[c].sum()) for c in ("is_road", "is_traffic", "is_flood", "is_sidewalk")],
                })
                fig_t = px.bar(t_counts, x=cnt_lbl, y=cat_lbl, orientation="h", color=cat_lbl, text_auto=True)
                fig_t.update_layout(height=300, showlegend=False, margin=dict(l=15, r=25, t=20, b=30),
                                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig_t, width="stretch")
        with f2:
            st.subheader(tr("hyp_5", lang))
            fm_df = load_fm91()
            if not fm_df.empty:
                daily = fm_df.groupby("date", as_index=False)[["mentions_rain", "mentions_flood", "mentions_congestion", "mentions_accident"]].sum()
                dm = daily.melt(id_vars="date", var_name="topic", value_name="articles")
                topic_lbls = (
                    {"mentions_rain": "ฝนตก", "mentions_flood": "น้ำท่วม", "mentions_congestion": "รถติด", "mentions_accident": "อุบัติเหตุ"}
                    if lang == "th"
                    else {"mentions_rain": "Rain", "mentions_flood": "Flood", "mentions_congestion": "Congestion", "mentions_accident": "Accident"}
                )
                dm["Topic"] = dm["topic"].map(topic_lbls)
                fig_fm = px.line(
                    dm, x="date", y="articles", color="Topic", markers=True,
                    labels={"date": "วันที่" if lang == "th" else "Date", "articles": "จำนวนข่าว" if lang == "th" else "News Articles", "Topic": ""},
                )
                fig_fm.update_layout(height=300, margin=dict(l=15, r=15, t=20, b=56),
                                     legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5),
                                     paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig_fm, width="stretch")

    # ---------------- TAB 7: DATA QUALITY & CAUSAL AUDIT ----------------
    with tabs[6]:
        src_name, n_imgs = get_lake_counts_total()
        c_cols = st.columns(3)
        c_cols[0].metric(tr("audit_rows", lang), f"{n_imgs:,}", help=f"Source: lake.{src_name}")
        c_cols[1].metric(tr("audit_cams", lang), f"{int(overall.loc['total', 'n_cameras']):,} / 100")
        c_cols[2].metric(tr("audit_wet", lang), f"{int(overall.loc['total', 'n_wet_hours']):,}")

        st.subheader(tr("audit_hdr", lang))
        st.dataframe(pd.DataFrame(UI[lang]["scorecard"]), width="stretch", hide_index=True)

        with st.expander(tr("audit_exp", lang)):
            g1, g2 = st.columns(2)
            for idx, fname in enumerate(("city_effect", "camera_map", "rebound", "natural_experiment", "denser_share", "mealtime")):
                fp = FIGURES / f"{fname}.png"
                if fp.is_file():
                    (g1 if idx % 2 == 0 else g2).image(str(fp), caption=fp.name, width="stretch")

        st.caption(tr("audit_footer", lang))

    # ---------------- TAB 8: CITY PULSE & ZONE CLASSIFICATION ----------------
    with tabs[7]:
        st.subheader(tr("cp_subhdr", lang))
        st.caption(tr("cp_cap", lang))

        cp_c1, cp_c2, cp_c3 = st.columns([1.4, 1.4, 2.4])
        with cp_c1:
            cp_k = st.slider(tr("cp_k_slider", lang), min_value=2, max_value=8, value=6, step=1, key="cp_k_sld")
        with cp_c2:
            cp_rad = st.slider(tr("cp_rad_slider", lang), min_value=30, max_value=120, value=65, step=5, key="cp_rad_sld")

        poi_df = load_osm_poi()
        cp_hours = hours[hours["avg_bytes"] >= 3000] if exclude_blank_hours else hours
        summary_df, curves_df, cam_pulse_df = compute_city_pulse(cp_hours, cameras, poi_df, k=cp_k)

        if summary_df.empty:
            st.warning(tr("hm_empty", lang))
        else:
            all_cluster_ids = list(range(cp_k))
            with cp_c3:
                picked_clusters = st.multiselect(
                    tr("cp_filter", lang),
                    all_cluster_ids,
                    default=all_cluster_ids,
                    format_func=lambda c: f"{'กลุ่ม' if lang == 'th' else 'Cluster'} {c}",
                    key="cp_filter_ms",
                )
            if not picked_clusters:
                picked_clusters = all_cluster_ids

            # 1. Summary Table matching the City Pulse image
            disp_tbl = summary_df[summary_df["cluster"].isin(picked_clusters)].copy()
            if lang == "th":
                cols_map = {
                    "cluster": "กลุ่ม",
                    "n_cams": "กล้อง",
                    "mean_total": "รถ/เฟรม เฉลี่ย",
                    "peak_08": "พีค 08:00",
                    "peak_18": "พีค 18:00",
                    "rain_moto_pct": "ฝน: มอไซค์ (คุมชั่วโมง)",
                    "wet_cams": "กล้องที่โดนฝน",
                    "wet_hours": "ชม.ฝน",
                    "top_poi": "POI เด่น",
                }
            else:
                cols_map = {
                    "cluster": "Cluster",
                    "n_cams": "Cameras",
                    "mean_total": "Mean Veh/Frame",
                    "peak_08": "Peak 08:00",
                    "peak_18": "Peak 18:00",
                    "rain_moto_pct": "Rain: Moto (Hour-Std)",
                    "wet_cams": "Wet Cameras",
                    "wet_hours": "Wet Hours",
                    "top_poi": "Top POIs (500m Lift)",
                }
            if cp_k == 3:
                cols_map = {
                    "cluster": cols_map["cluster"],
                    "zone_label": "ชื่อจังหวะโซน" if lang == "th" else "Zone Rhythm",
                    **{k_: v_ for k_, v_ in cols_map.items() if k_ != "cluster"},
                }
            st.dataframe(
                disp_tbl[list(cols_map.keys())].rename(columns=cols_map),
                width="stretch",
                hide_index=True,
            )

            # 2. Side-by-side: Mean Hourly Curve + Zone Classification Camera Map (from image)
            left_cp, right_cp = st.columns([1.05, 1.0])
            with left_cp:
                st.subheader(tr("cp_curve_hdr", lang))
                st.plotly_chart(
                    plot_city_pulse_curves(curves_df, picked_clusters, lang=lang),
                    width="stretch",
                )
            with right_cp:
                st.subheader(tr("cp_map_hdr", lang))
                st.plotly_chart(
                    plot_city_pulse_map(cam_pulse_df, picked_clusters, districts_geojson=districts_geojson, lang=lang),
                    width="stretch",
                )

            # 3. Multi-Color Spatial Zone Heatmap (one color-matched GPU HeatmapLayer per cluster)
            st.subheader(tr("cp_heat_hdr", lang))
            st.caption(tr("cp_heat_cap", lang))
            cp_deck = build_city_pulse_multicolor_heatmap(
                cam_pulse_df,
                picked_clusters,
                radius_px=cp_rad,
                districts_geojson=districts_geojson,
                lang=lang,
            )
            st.pydeck_chart(cp_deck, width="stretch", height=620)


if __name__ == "__main__":
    render_dashboard()
