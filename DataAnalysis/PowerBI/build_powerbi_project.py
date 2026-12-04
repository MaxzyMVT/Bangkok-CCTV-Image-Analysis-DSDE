"""Generate the English-only, Canva-export-ready Power BI Project (.pbip) backed by DataAnalysis/output/*.csv.

Produces:
  DataAnalysis/PowerBI/
  ├── Bangkok_Rain_Traffic_Story.pbip
  ├── Bangkok_Rain_Traffic_Story.SemanticModel/   (TMDL model + English KPI & insight DAX measures)
  └── Bangkok_Rain_Traffic_Story.Report/          (PBIR 6-page 16:9 report, zero slicers, zero scroll)

Usage:
    python DataAnalysis/PowerBI/build_powerbi_project.py
"""

from __future__ import annotations

import base64
import gzip
import json
import shutil
import uuid
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "DataAnalysis" / "output"
PBI_DIR = ROOT / "DataAnalysis" / "PowerBI"
PROJECT_NAME = "Bangkok_Rain_Traffic_Story"


def _uid(seed: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"bkk-cctv-{seed}"))


def _vid(seed: str) -> str:
    """Short deterministic PBIR visual identifier safe under Windows MAX_PATH (260 chars)."""
    return seed.replace("-", "_")


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _tmdl_dtype(dtype) -> tuple[str, str]:
    s = str(dtype).lower()
    if "int" in s:
        return "int64", "Int64.Type"
    if "float" in s or "double" in s:
        return "double", "type number"
    if "bool" in s:
        return "boolean", "type logical"
    if "datetime" in s:
        return "dateTime", "type datetime"
    return "string", "type text"


def _quote_col(col: str) -> str:
    return f"'{col}'" if any(ch in col for ch in (" ", "-", "/", "(", ")", "%", ".")) else col


def _build_table_tmdl(table_name: str, csv_name: str, csv_path: Path, extra_measures: str = "") -> str:
    df = pd.read_csv(csv_path, nrows=200, encoding="utf-8-sig")
    lines = [
        f"table {table_name}",
        f"\tlineageTag: {_uid('tbl-' + table_name)}",
        "",
    ]
    if extra_measures:
        lines.append(extra_measures.rstrip())
        lines.append("")

    type_pairs = []
    for col in df.columns:
        tmdl_t, m_t = _tmdl_dtype(df[col].dtype)
        if col == "hour_ts":
            tmdl_t, m_t = "dateTime", "type datetime"
        elif col in ("camera_id", "step_no"):
            tmdl_t, m_t = "int64", "Int64.Type"
        summarize = (
            "none"
            if (tmdl_t in ("string", "boolean", "dateTime")
                or col in ("camera_id", "step_no", "latitude", "longitude", "cluster", "hod", "hour", "minute"))
            else "average"
        )
        qname = _quote_col(col)
        lines.extend([
            f"\tcolumn {qname}",
            f"\t\tdataType: {tmdl_t}",
            f"\t\tlineageTag: {_uid('col-' + table_name + '-' + col)}",
            f"\t\tsummarizeBy: {summarize}",
            f"\t\tsourceColumn: {col}",
            "",
        ])
        type_pairs.append(f'{{"{col}", {m_t}}}')

    cols_count = len(df.columns)
    m_transform = ", ".join(type_pairs)
    b64 = base64.b64encode(gzip.compress(csv_path.read_bytes(), compresslevel=9, mtime=0)).decode("ascii")
    if len(b64) <= 4000:
        b64_expr = f'Binary.FromText("{b64}", BinaryEncoding.Base64)'
    else:
        chunks = ", ".join(f'"{b64[i:i + 4000]}"' for i in range(0, len(b64), 4000))
        b64_expr = f"Binary.FromText(Text.Combine({{{chunks}}}), BinaryEncoding.Base64)"
    lines.extend([
        f"\tpartition {table_name}_src = m",
        "\t\tmode: import",
        "\t\tsource =",
        "\t\t\tlet",
        f'\t\t\t\tSource = Csv.Document(Binary.Decompress({b64_expr}, Compression.GZip), [Delimiter=",", Columns={cols_count}, Encoding=65001, QuoteStyle=QuoteStyle.Csv]),',
        '\t\t\t\t#"Promoted Headers" = Table.PromoteHeaders(Source, [PromoteAllScalars=true]),',
        f'\t\t\t\t#"Changed Type" = Table.TransformColumnTypes(#"Promoted Headers", {{{m_transform}}})',
        "\t\t\tin",
        '\t\t\t\t#"Changed Type"',
        "",
        "\t\tannotation PBI_ResultType = Table",
        "",
    ])
    return "\n".join(lines)


KPI_MEASURES_TMDL = f"""\tmeasure 'Moto Rain Effect %' = CALCULATE(AVERAGE(city_effect[effect_pct]), city_effect[cls] = "motorcycle", city_effect[window] = "all")
\t\tformatString: +0.0"%";-0.0"%";0.0"%"
\t\tlineageTag: {_uid('m-moto-eff')}

\tmeasure 'Rush Moto Drop %' = CALCULATE(AVERAGE(city_effect[effect_pct]), city_effect[cls] = "motorcycle", city_effect[window] = "rush")
\t\tformatString: +0.0"%";-0.0"%";0.0"%"
\t\tlineageTag: {_uid('m-rush-moto')}

\tmeasure 'Car Rain Effect %' = CALCULATE(AVERAGE(city_effect[effect_pct]), city_effect[cls] = "car", city_effect[window] = "all")
\t\tformatString: +0.0"%";-0.0"%";0.0"%"
\t\tlineageTag: {_uid('m-car-eff')}

\tmeasure 'Total Rain Effect %' = CALCULATE(AVERAGE(city_effect[effect_pct]), city_effect[cls] = "total", city_effect[window] = "all")
\t\tformatString: +0.0"%";-0.0"%";0.0"%"
\t\tlineageTag: {_uid('m-tot-eff')}

\tmeasure 'Localized Car Shift (pts)' = CALCULATE(AVERAGE(natural_experiment[effect_pct_points]), natural_experiment[cls] = "car")
\t\tformatString: +0.00" pts";-0.00" pts";0.00" pts"
\t\tlineageTag: {_uid('m-car-shift')}

\tmeasure 'Wet Camera-Hours' = CALCULATE(MAX(city_effect[n_wet_hours]), city_effect[cls] = "total", city_effect[window] = "all")
\t\tformatString: #,##0
\t\tlineageTag: {_uid('m-wet-hrs')}

\tmeasure 'Cameras Analyzed' = COUNTROWS(camera)
\t\tformatString: #,##0
\t\tlineageTag: {_uid('m-cam-cnt')}

\tmeasure 'ML Weekend R2 (Baseline)' = CALCULATE(MAX(ml_metrics[r2]), ml_metrics[target] = "total (with camera baseline)", ml_metrics[split] = "temporal_aug30_31", ml_metrics[model] = "HistGradientBoosting")
\t\tformatString: 0.00
\t\tlineageTag: {_uid('m-r2')}

\tmeasure 'ML Moto R2 (Baseline)' = CALCULATE(MAX(ml_metrics[r2]), ml_metrics[target] = "motorcycle (with camera baseline)", ml_metrics[split] = "temporal_aug30_31", ml_metrics[model] = "HistGradientBoosting")
\t\tformatString: 0.00
\t\tlineageTag: {_uid('m-r2-moto')}

\tmeasure 'YOLO11s Test MAE' = 1.94
\t\tformatString: 0.00" veh"
\t\tlineageTag: {_uid('m-yolo-mae')}

\tmeasure 'Peak Flood Depth (cm)' = MAX(flood_sensor_hours[flood_cm])
\t\tformatString: 0.0" cm"
\t\tlineageTag: {_uid('m-flood-cm')}"""


STORY_MEASURES_TMDL = f"""\tmeasure 'Active Step' = MAX(executive_story[step])
\t\tlineageTag: {_uid('m-act-step')}

\tmeasure 'Active Headline' = MAX(executive_story[headline])
\t\tlineageTag: {_uid('m-act-head')}

\tmeasure 'Active Evidence' = MAX(executive_story[evidence])
\t\tlineageTag: {_uid('m-act-evid')}"""


def _text_measure(name: str, en_text: str) -> str:
    e_esc = en_text.replace('"', '""')
    return (
        f'\tmeasure {name} = "{e_esc}"\n'
        f'\t\tlineageTag: {_uid("m-ui-" + name)}'
    )


UI_LANG_SPECS = [
    ("H_P1_Title", "Bangkok Rain & Urban Mobility: Still Frames Reveal the Modal Shift"),
    ("H_P1_Sub", "100 BMA CCTV Cameras (60,721 Clean Frames) | 129 BMA Rain Gauges | 188 Transit Hubs | 25-31 Aug 2026 (06:00-21:00)"),
    ("H_P2_Title", "Rain Impact by Vehicle Class, Onset Timing (-2h to 0h) & Subgroup Splits"),
    ("H_P3_Title", "City Pulse: 3 Bangkok Urban Zones, 500 m POI Lift & Uneven Rain Sensitivity"),
    ("H_P4_Title", "Localized Modal Shift (+12.59 pts Cars <=3 km), Recovery & Top Wet Cameras"),
    ("H_P5_Title", "Supervised ML Prediction Proof (HistGradientBoosting) & Feature Correlations"),
    ("H_P6_Title", "Operational Recommendations & Smart-City Forecast Integration Roadmap"),
    ("T_P1_C1", "Cameras Monitored"),
    ("T_P1_C2", "Matched Wet Hours"),
    ("T_P1_C3", "Citywide Moto Drop"),
    ("T_P1_C4", "Rush Hour Moto Drop"),
    ("T_P1_C5", "Wet vs Dry Cars (<=3km)"),
    ("T_P1_Story", "Executive Insights & Empirical Evidence"),
    ("T_P1_Bar", "Rain Effect by Vehicle Class (% vs Matched Dry Baseline)"),
    ("T_P2_Eff", "Rain Impact by Vehicle Mode & Time Window (%)"),
    ("T_P2_Onset", "Rain Onset Effect (-2h, -1h, 0h): Drop Hits Only When Rain Starts"),
    ("T_P2_Time", "Rain Timing Confounder: Weekday (16-20h) vs Weekend (12-17h)"),
    ("T_P2_Strat", "Subgroup Splits (Weekday/Weekend & Light/Heavy Rain)"),
    ("T_P3_Curve", "Weekday Normalized Traffic Shape by Urban Zone (1.0 = Camera Mean)"),
    ("T_P3_Rain", "Weekday Motorcycle Rain Drop by Urban Zone (Hour-Standardized %)"),
    ("T_P3_Table", "Urban Zone Classification Summary & Top 500 m OSM POI Lifts"),
    ("T_P4_Nat", "Same-Hour Neighbor Test (<=3 km, 15 hrs, 172 pairs): Cars +12.59 pts"),
    ("T_P4_Den", "Shelter & Transit Overlap (5 Denser vs 71 Other Cameras)"),
    ("T_P4_Cams", "Top 8 Most-Rained-On Cameras (Clean Road Summary)"),
    ("T_P4_Reb", "Post-Rain Recovery Curve (-60 to +180 min vs Dry Baseline)"),
    ("T_P5_C1", "HistGB Test R2 (Total)"),
    ("T_P5_C2", "HistGB Test R2 (Moto)"),
    ("T_P5_C3", "YOLO11s Test MAE (294 Frames)"),
    ("T_P5_Imp", "ML Permutation Importance (rain_mm = #1 Weather Driver for Moto)"),
    ("T_P5_Corr", "Empirical Linear Correlations (Rail Distance r = -0.26)"),
    ("T_P5_Met", "Held-Out Test Benchmark (Aug 30-31, Temporal Split)"),
    ("T_P6_Act1", "1. Residential Zone Shelters & Feeder Transit"),
    ("T_P6_Act2", "2. Traffic Police & Ride-Hailing Pre-Staging"),
    ("T_P6_Act3", "3. Automated <3 KB Outage QA Guardrail"),
    ("T_P6_Road", "Next-Phase Smart-City & TMD Forecast Integration Roadmap"),
    ("M_P6_Act1",
     "Weekday evening rain cuts motorcycles by -47% in Residential zones vs -28% in Business zones. Add covered walkways and feeder shuttles in residential catchments, not only at rail hubs."),
    ("M_P6_Act2",
     "Cars do not drop (-2.2% citywide; +12.59 pts locally in <=3 km wet corridors). Maintain full traffic police staffing in rain and pre-stage 4-wheel ride-hailing supply ahead of 16:00-20:00 rain."),
    ("M_P6_Act3",
     "BMA feeds emitted 504 blank 1.4 KB outage frames (esp. Aug 27 07:21-07:26) plus 94 frozen frames. Enforcing file_size_bytes >= 3 KB in Silver/Gold prevents false zero-traffic alerts."),
    ("M_P6_Road",
     "1) Connect live TMD radar forecasts with our HistGB model (R2 = 0.83) to predict zone-level vehicle surges 1-2 hours ahead.  2) Add BTS/MRT tap-in counts to verify rail mode shift.  3) Sample 1-min optical flow to measure travel speed directly."),
]

UI_LANG_MEASURES_TMDL = "\n\n".join(_text_measure(n, en) for n, en in UI_LANG_SPECS)


def _col_field(entity: str, prop: str) -> dict:
    return {"Column": {"Expression": {"SourceRef": {"Entity": entity}}, "Property": prop}}


def _meas_field(entity: str, prop: str) -> dict:
    return {"Measure": {"Expression": {"SourceRef": {"Entity": entity}}, "Property": prop}}


def _dynamic_title(title_prop: str | None, fallback_title: str = "") -> dict:
    expr = _meas_field("ui_lang", title_prop) if title_prop else {"Literal": {"Value": f"'{fallback_title}'"}}
    return {
        "title": [{"properties": {
            "show": {"expr": {"Literal": {"Value": "true"}}},
            "text": {"expr": expr},
        }}],
    }


def _slicer_visual(vis_id: str, x: int, y: int, w: int, h: int, z: int) -> dict:
    return {
        "$schema": "https://developer.microsoft.com/json-schemas/fabric/item/report/definition/visualContainer/1.7.0/schema.json",
        "name": vis_id,
        "position": {"x": x, "y": y, "z": z, "height": h, "width": w, "tabOrder": z},
        "visual": {
            "visualType": "slicer",
            "query": {
                "queryState": {
                    "Values": {
                        "projections": [{
                            "field": _col_field("ui_lang", "Language"),
                            "queryRef": "ui_lang.Language",
                            "nativeQueryRef": "Language",
                            "active": True,
                        }]
                    }
                }
            },
            "syncGroup": {"groupName": "LangSync", "fieldChanges": True, "filterChanges": True},
            "objects": {
                "data": [{"properties": {"mode": {"expr": {"Literal": {"Value": "'Basic'"}}}}}],
                "selection": [{"properties": {"singleSelect": {"expr": {"Literal": {"Value": "true"}}}}}],
            },
            "visualContainerObjects": _dynamic_title("T_Lang_Slicer", "Language / ภาษา"),
        },
    }


def _card_visual(vis_id: str, x: int, y: int, w: int, h: int, z: int,
                 entity: str, measure_name: str, title_prop: str, font_size: int | None = None) -> dict:
    objs: dict = {
        "categoryLabels": [{"properties": {"show": {"expr": {"Literal": {"Value": "false"}}}}}],
    }
    if font_size is not None:
        objs["labels"] = [{"properties": {"fontSize": {"expr": {"Literal": {"Value": f"{font_size}D"}}}}}]
    return {
        "$schema": "https://developer.microsoft.com/json-schemas/fabric/item/report/definition/visualContainer/1.7.0/schema.json",
        "name": vis_id,
        "position": {"x": x, "y": y, "z": z, "height": h, "width": w, "tabOrder": z},
        "visual": {
            "visualType": "card",
            "query": {
                "queryState": {
                    "Values": {
                        "projections": [{
                            "field": _meas_field(entity, measure_name),
                            "queryRef": f"{entity}.{measure_name}",
                            "nativeQueryRef": measure_name,
                        }]
                    }
                }
            },
            "objects": objs,
            "visualContainerObjects": _dynamic_title(title_prop),
        },
    }


def _header_card(vis_id: str, x: int, y: int, w: int, h: int, z: int,
                 measure_name: str, font_size: int = 18) -> dict:
    return {
        "$schema": "https://developer.microsoft.com/json-schemas/fabric/item/report/definition/visualContainer/1.7.0/schema.json",
        "name": vis_id,
        "position": {"x": x, "y": y, "z": z, "height": h, "width": w, "tabOrder": z},
        "visual": {
            "visualType": "card",
            "query": {
                "queryState": {
                    "Values": {
                        "projections": [{
                            "field": _meas_field("ui_lang", measure_name),
                            "queryRef": f"ui_lang.{measure_name}",
                            "nativeQueryRef": measure_name,
                        }]
                    }
                }
            },
            "objects": {
                "categoryLabels": [{"properties": {"show": {"expr": {"Literal": {"Value": "false"}}}}}],
                "labels": [{"properties": {"fontSize": {"expr": {"Literal": {"Value": f"{font_size}D"}}},
                                          "wordWrap": {"expr": {"Literal": {"Value": "true"}}}}}],
            },
            "visualContainerObjects": {
                "title": [{"properties": {"show": {"expr": {"Literal": {"Value": "false"}}}}}],
            },
        },
    }


def _chart_visual(vis_id: str, vtype: str, x: int, y: int, w: int, h: int, z: int, title_prop: str,
                  cat_entity: str, cat_col: str, y_projections: list[tuple[str, str, bool]],
                  series_entity: str | None = None, series_col: str | None = None) -> dict:
    qs: dict = {
        "Category": {
            "projections": [{
                "field": _col_field(cat_entity, cat_col),
                "queryRef": f"{cat_entity}.{cat_col}",
                "nativeQueryRef": cat_col,
                "active": True,
            }]
        },
        "Y": {
            "projections": [
                {
                    "field": _meas_field(ent, col) if is_m else {
                        "Aggregation": {"Expression": _col_field(ent, col), "Function": 1}
                    },
                    "queryRef": f"{ent}.{col}" if is_m else f"Avg({ent}.{col})",
                    "nativeQueryRef": col,
                }
                for ent, col, is_m in y_projections
            ]
        },
    }
    if series_entity and series_col:
        qs["Series"] = {
            "projections": [{
                "field": _col_field(series_entity, series_col),
                "queryRef": f"{series_entity}.{series_col}",
                "nativeQueryRef": series_col,
            }]
        }
    return {
        "$schema": "https://developer.microsoft.com/json-schemas/fabric/item/report/definition/visualContainer/1.7.0/schema.json",
        "name": vis_id,
        "position": {"x": x, "y": y, "z": z, "height": h, "width": w, "tabOrder": z},
        "visual": {
            "visualType": vtype,
            "query": {"queryState": qs},
            "visualContainerObjects": _dynamic_title(title_prop),
        },
    }


def _table_visual(vis_id: str, x: int, y: int, w: int, h: int, z: int, title_prop: str,
                  cols: list[tuple[str, str, bool]], font_size: int = 10) -> dict:
    return {
        "$schema": "https://developer.microsoft.com/json-schemas/fabric/item/report/definition/visualContainer/1.7.0/schema.json",
        "name": vis_id,
        "position": {"x": x, "y": y, "z": z, "height": h, "width": w, "tabOrder": z},
        "visual": {
            "visualType": "tableEx",
            "query": {
                "queryState": {
                    "Values": {
                        "projections": [{
                            "field": _meas_field(ent, col) if is_m else _col_field(ent, col),
                            "queryRef": f"{ent}.{col}",
                            "nativeQueryRef": col,
                        } for ent, col, is_m in cols]
                    }
                }
            },
            "objects": {
                "columnHeaders": [{"properties": {
                    "wordWrap": {"expr": {"Literal": {"Value": "true"}}},
                    "fontSize": {"expr": {"Literal": {"Value": f"{font_size}D"}}},
                }}],
                "values": [{"properties": {
                    "wordWrap": {"expr": {"Literal": {"Value": "true"}}},
                    "fontSize": {"expr": {"Literal": {"Value": f"{font_size}D"}}},
                }}],
                "total": [{"properties": {
                    "totals": {"expr": {"Literal": {"Value": "false"}}},
                }}],
            },
            "visualContainerObjects": _dynamic_title(title_prop),
        },
    }


def _generate_zone_and_compact_csvs() -> None:
    """Export compact, Canva-ready English tables (zone_summary, zone_curves, top_cameras, ml_summary)."""
    import numpy as np
    import os
    import warnings
    from sklearn.cluster import KMeans

    os.environ.setdefault("OMP_NUM_THREADS", "1")
    ch = pd.read_csv(OUT_DIR / "camera_hour.csv", encoding="utf-8-sig")
    cam = pd.read_csv(OUT_DIR / "camera.csv", encoding="utf-8-sig").set_index("camera_id")

    # 1. City Pulse 3-Zone Classification (Residential / Business / Outbound Arterial)
    wk = ch[(~ch["weekend"].astype(bool)) & (~ch["wet"].astype(bool))]
    prof = wk.pivot_table(index="camera_id", columns="hod", values="total", aggfunc="mean")
    prof = prof.dropna(thresh=13).interpolate(axis=1, limit_direction="both")
    shape = prof.div(prof.mean(axis=1), axis=0)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="KMeans is known to have a memory leak")
        raw = KMeans(n_clusters=3, n_init=20, random_state=0).fit_predict(shape)
    order = pd.Series(shape[8].values).groupby(raw).mean().sort_values(ascending=False).index
    lab = pd.Series(pd.Series(raw).map({o: i for i, o in enumerate(order)}).values, index=shape.index, name="cluster")

    zone_names = {
        0: "1. Residential (AM Peak)",
        1: "2. Business / Mixed",
        2: "3. Outbound Arterial (PM Peak)",
    }

    # Hour-standardized weekday motorcycle rain drop per zone
    wet = ch[(~ch["weekend"].astype(bool)) & (ch["wet"].astype(bool))].join(lab, on="camera_id").dropna(subset=["cluster"])
    hod_w = wet["hod"].value_counts()

    def _hstd_moto(d: pd.DataFrame) -> float:
        per = d.groupby("hod").apply(
            lambda g: (g["motorcycle"].sum() / g["motorcycle_base"].sum() - 1.0) if g["motorcycle_base"].sum() > 0 else np.nan,
            include_groups=False,
        ).dropna()
        w = hod_w.reindex(per.index).fillna(0.0)
        return float((per * w).sum() / w.sum()) * 100.0 if w.sum() > 0 else 0.0

    # 500 m OSM POI lifts
    top_poi = {0: "school x1.24, bus_stop x1.11, market x1.10", 1: "rail_station x1.25, hospital x1.23, mall x1.22", 2: "rail_station x1.52, mall x1.46"}
    poi_csv = ROOT / "DataEngineering" / "WebScraping" / "raw" / "openstreetmap" / "osm_poi.csv"
    if poi_csv.is_file():
        poi = pd.read_csv(poi_csv, encoding="utf-8-sig").dropna(subset=["latitude", "longitude"])
        c_sub = cam.loc[shape.index]
        cos_lat = np.cos(np.radians(13.75))
        cnt = {}
        for cat, grp in poi.groupby("category"):
            dy = (c_sub["latitude"].to_numpy()[:, None] - grp["latitude"].to_numpy()[None, :]) * 111_000.0
            dx = (c_sub["longitude"].to_numpy()[:, None] - grp["longitude"].to_numpy()[None, :]) * 111_000.0 * cos_lat
            cnt[cat] = ((dx * dx + dy * dy) < 500.0 ** 2).sum(axis=1)
        cnt_df = pd.DataFrame(cnt, index=c_sub.index)
        m_all = cnt_df.mean()
        valid = [col for col in ("school", "market", "bus_stop", "rail_station", "mall", "hospital") if col in m_all.index and m_all[col] > 0]
        if valid:
            lift = cnt_df[valid].groupby(lab).mean().div(m_all[valid], axis=1)
            for cid in range(3):
                top3 = lift.loc[cid].sort_values(ascending=False).head(3)
                top_poi[cid] = ", ".join(f"{k} x{v:.2f}" for k, v in top3.items())

    z_rows, c_rows = [], []
    mean_curves = shape.groupby(lab).mean()
    for cid in range(3):
        ids = lab[lab == cid].index
        w_sub = wet[wet["cluster"] == cid]
        z_rows.append({
            "zone_id": cid + 1,
            "zone_name": zone_names[cid],
            "cameras": int(len(ids)),
            "mean_veh_frame": round(float(prof.loc[ids].mean(axis=1).mean()), 1),
            "peak_08": round(float(mean_curves.loc[cid, 8]), 2),
            "peak_18": round(float(mean_curves.loc[cid, 18]), 2),
            "rain_moto_pct": round(_hstd_moto(w_sub), 1),
            "wet_cams": int(w_sub["camera_id"].nunique()),
            "wet_hours": int(len(w_sub)),
            "top_pois_500m": top_poi[cid],
        })
        for hod in sorted(mean_curves.columns):
            c_rows.append({
                "hour": int(hod),
                "zone_name": zone_names[cid],
                "ratio_to_mean": round(float(mean_curves.loc[cid, hod]), 3),
            })

    pd.DataFrame(z_rows).to_csv(OUT_DIR / "zone_summary.csv", index=False, lineterminator="\n")
    pd.DataFrame(c_rows).to_csv(OUT_DIR / "zone_curves.csv", index=False, lineterminator="\n")

    # 2. Compact Top 8 Wet Cameras (zero-scroll table on Page 4)
    cam_sum = pd.read_csv(OUT_DIR / "camera_summary.csv", encoding="utf-8-sig")
    top8 = (
        cam_sum[cam_sum["n_wet_hours"] > 0]
        .sort_values(["n_wet_hours", "effect_pct"], ascending=[False, True])
        .head(8)[["camera_id", "location_en", "label", "effect_pct", "n_wet_hours", "rail_dist_m"]]
        .copy()
    )
    top8["location_en"] = top8["location_en"].fillna("").astype(str).map(lambda s: s[:22] + ("..." if len(s) > 22 else ""))
    top8["effect_pct"] = top8["effect_pct"].round(1)
    top8["rail_dist_m"] = top8["rail_dist_m"].round(0)
    top8.to_csv(OUT_DIR / "top_cameras.csv", index=False, lineterminator="\n")

    # 3. Compact Held-Out ML Summary (6 rows, zero-scroll table on Page 5)
    ml_df = pd.read_csv(OUT_DIR / "ml_metrics.csv", encoding="utf-8-sig")
    ml_sub = ml_df[ml_df["split"] == "temporal_aug30_31"].copy()
    if ml_sub.empty:
        ml_sub = ml_df.head(6).copy()
    else:
        ml_sub = ml_sub.sort_values("r2", ascending=False).head(6)
    for col in ("mae", "rmse", "r2", "roc_auc"):
        if col in ml_sub.columns:
            ml_sub[col] = ml_sub[col].round(3)
    ml_sub[["target", "model", "mae", "rmse", "r2"]].to_csv(OUT_DIR / "ml_summary.csv", index=False, lineterminator="\n")


def build_project() -> Path:
    """Create the English-only, Canva-export-ready Power BI Project (.pbip + SemanticModel + 6-Page Report)."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"lang": "en", "Language": "English"}]).to_csv(OUT_DIR / "ui_lang.csv", index=False, lineterminator="\n")

    exec_csv = OUT_DIR / "executive_story.csv"
    pd.DataFrame([
        {
            "step_no": 1,
            "step": "1. Citywide Impact",
            "headline": "Motos -21.0% (-30.5% rush)",
            "evidence": "293 wet hrs: cars -2.2%, total -5.4%; drop hits at t=0 (-24.4%).",
        },
        {
            "step_no": 2,
            "step": "2. Localized Modal Shift",
            "headline": "Wet roads +12.59 pts cars",
            "evidence": "Same-hour <=3 km test (15 hrs, 172 pairs): 2- to 4-wheel shift.",
        },
        {
            "step_no": 3,
            "step": "3. City Pulse Urban Zones",
            "headline": "Residential -47% vs Biz -28%",
            "evidence": "3 K-Means zones + 500 m POIs: short local trips drop most.",
        },
        {
            "step_no": 4,
            "step": "4. ML Proof & Vision QA",
            "headline": "HistGB R2=0.83 / Moto 0.75",
            "evidence": "YOLO11s MAE 1.94 (294 test); 598 blank/frozen frames removed.",
        },
        {
            "step_no": 5,
            "step": "5. Smart-City Actions",
            "headline": "TMD forecast + fleet dispatch",
            "evidence": "Add residential shelters, keep police staffed, pre-stage rides.",
        },
    ]).to_csv(exec_csv, index=False, lineterminator="\n")

    cam_df = pd.read_csv(OUT_DIR / "camera.csv", encoding="utf-8-sig")
    eff_df = pd.read_csv(OUT_DIR / "camera_effect.csv", encoding="utf-8-sig")
    cam_sum = cam_df.merge(eff_df, on="camera_id", how="left")
    cam_sum["label"] = cam_sum["label"].fillna("no matched rainy hours")
    cam_sum["n_wet_hours"] = cam_sum["n_wet_hours"].fillna(0).astype(int)
    cam_sum.to_csv(OUT_DIR / "camera_summary.csv", index=False, lineterminator="\n")

    _generate_zone_and_compact_csvs()

    sm_dir = PBI_DIR / f"{PROJECT_NAME}.SemanticModel"
    rep_dir = PBI_DIR / f"{PROJECT_NAME}.Report"
    PBI_DIR.mkdir(parents=True, exist_ok=True)

    _write_json(PBI_DIR / f"{PROJECT_NAME}.pbip", {
        "$schema": "https://developer.microsoft.com/json-schemas/fabric/pbip/pbipProperties/1.0.0/schema.json",
        "version": "1.0",
        "artifacts": [{"report": {"path": f"{PROJECT_NAME}.Report"}}],
        "settings": {"enableAutoRecovery": True},
    })

    _write_json(sm_dir / "definition.pbism", {
        "$schema": "https://developer.microsoft.com/json-schemas/fabric/item/semanticModel/definitionProperties/1.0.0/schema.json",
        "version": "4.2",
        "settings": {"qnaEnabled": True},
    })

    def_sm = sm_dir / "definition"
    def_sm.mkdir(parents=True, exist_ok=True)
    (def_sm / "database.tmdl").write_text(
        f"database {_uid('db')}\n\tcompatibilityLevel: 1567\n",
        encoding="utf-8",
    )

    (def_sm / "expressions.tmdl").write_text("", encoding="utf-8")

    tables_spec = [
        ("ui_lang", "ui_lang.csv", UI_LANG_MEASURES_TMDL),
        ("city_effect", "city_effect.csv", KPI_MEASURES_TMDL),
        ("class_effect", "class_effect.csv", ""),
        ("rain_onset", "rain_onset.csv", ""),
        ("zone_summary", "zone_summary.csv", ""),
        ("zone_curves", "zone_curves.csv", ""),
        ("stratified_effects", "stratified_effects.csv", ""),
        ("rain_timing", "rain_timing.csv", ""),
        ("natural_experiment", "natural_experiment.csv", ""),
        ("rebound", "rebound.csv", ""),
        ("camera", "camera.csv", ""),
        ("camera_effect", "camera_effect.csv", ""),
        ("camera_summary", "camera_summary.csv", ""),
        ("top_cameras", "top_cameras.csv", ""),
        ("camera_hour", "camera_hour.csv", ""),
        ("denser_share", "denser_share.csv", ""),
        ("flood_sensor_hours", "flood_sensor_hours.csv", ""),
        ("ml_metrics", "ml_metrics.csv", ""),
        ("ml_summary", "ml_summary.csv", ""),
        ("ml_feature_importance", "ml_feature_importance.csv", ""),
        ("correlations", "correlations.csv", ""),
        ("executive_story", "executive_story.csv", STORY_MEASURES_TMDL),
    ]

    active_tables = [tbl for tbl, fname, _ in tables_spec if (OUT_DIR / fname).is_file()]
    query_order_json = json.dumps(active_tables)
    model_lines = [
        "model Model",
        "\tculture: en-US",
        "\tdefaultPowerBIDataSourceVersion: powerBI_V3",
        "\tsourceQueryCulture: en-US",
        "\tdataAccessOptions",
        "\t\tfastCombine",
        f"\tannotation PBI_QueryOrder = {query_order_json}",
        "\tannotation __PBI_TimeIntelligenceEnabled = 0",
        '\tannotation PBI_ProTooling = ["DevMode"]',
        "",
    ]
    tables_dir = def_sm / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    for tbl, fname, measures in tables_spec:
        csv_path = OUT_DIR / fname
        if not csv_path.is_file():
            continue
        model_lines.append(f"ref table {tbl}")
        (tables_dir / f"{tbl}.tmdl").write_text(
            _build_table_tmdl(tbl, fname, csv_path, extra_measures=measures),
            encoding="utf-8",
        )
    (def_sm / "model.tmdl").write_text("\n".join(model_lines) + "\n", encoding="utf-8")

    (def_sm / "relationships.tmdl").write_text("", encoding="utf-8")

    _write_json(rep_dir / "definition.pbir", {
        "$schema": "https://developer.microsoft.com/json-schemas/fabric/item/report/definitionProperties/2.0.0/schema.json",
        "version": "4.0",
        "datasetReference": {"byPath": {"path": f"../{PROJECT_NAME}.SemanticModel"}},
    })

    def_rep = rep_dir / "definition"
    _write_json(def_rep / "version.json", {
        "$schema": "https://developer.microsoft.com/json-schemas/fabric/item/report/definition/versionMetadata/1.0.0/schema.json",
        "version": "2.0.0",
    })
    _write_json(def_rep / "report.json", {
        "$schema": "https://developer.microsoft.com/json-schemas/fabric/item/report/definition/report/1.0.0/schema.json",
        "themeCollection": {
            "baseTheme": {"name": "CY24SU08", "reportVersionAtImport": "5.58", "type": "SharedResources"}
        },
        "layoutOptimization": "None",
    })

    pages = [
        ("page01_summary", "01. Executive Summary", [
            _header_card(_vid("p1-hdr"), 24, 12, 1232, 48, 1, "H_P1_Title", font_size=18),
            _header_card(_vid("p1-sub"), 24, 62, 1232, 32, 2, "H_P1_Sub", font_size=11),
            _card_visual(_vid("p1-c1"), 24, 104, 235, 110, 3, "city_effect", "Cameras Analyzed", "T_P1_C1"),
            _card_visual(_vid("p1-c2"), 273, 104, 235, 110, 4, "city_effect", "Wet Camera-Hours", "T_P1_C2"),
            _card_visual(_vid("p1-c3"), 522, 104, 235, 110, 5, "city_effect", "Moto Rain Effect %", "T_P1_C3"),
            _card_visual(_vid("p1-c4"), 771, 104, 235, 110, 6, "city_effect", "Rush Moto Drop %", "T_P1_C4"),
            _card_visual(_vid("p1-c5"), 1020, 104, 236, 110, 7, "city_effect", "Localized Car Shift (pts)", "T_P1_C5"),
            _table_visual(_vid("p1-story"), 24, 228, 816, 468, 8, "T_P1_Story", [
                ("executive_story", "step", False),
                ("executive_story", "headline", False),
                ("executive_story", "evidence", False),
            ], font_size=9),
            _chart_visual(_vid("p1-bar"), "clusteredColumnChart", 856, 228, 400, 468, 9,
                          "T_P1_Bar", "class_effect", "cls",
                          [("class_effect", "effect_pct", False)]),
        ]),
        ("page02_impact", "02. Rain Effect & Onset", [
            _header_card(_vid("p2-hdr"), 24, 12, 1232, 52, 1, "H_P2_Title", font_size=17),
            _chart_visual(_vid("p2-eff"), "clusteredBarChart", 24, 78, 608, 304, 2,
                          "T_P2_Eff", "city_effect", "window",
                          [("city_effect", "effect_pct", False)], "city_effect", "cls"),
            _chart_visual(_vid("p2-onset"), "clusteredColumnChart", 648, 78, 608, 304, 3,
                          "T_P2_Onset", "rain_onset", "offset_h",
                          [("rain_onset", "effect_pct", False)], "rain_onset", "cls"),
            _chart_visual(_vid("p2-time"), "clusteredColumnChart", 24, 396, 608, 300, 4,
                          "T_P2_Time", "rain_timing", "hour",
                          [("rain_timing", "n_camera_hours", False)], "rain_timing", "day_type"),
            _chart_visual(_vid("p2-strat"), "clusteredBarChart", 648, 396, 608, 300, 5,
                          "T_P2_Strat", "stratified_effects", "segment",
                          [("stratified_effects", "effect_pct", False)], "stratified_effects", "cls"),
        ]),
        ("page03_zones", "03. City Pulse Urban Zones", [
            _header_card(_vid("p3-hdr"), 24, 12, 1232, 52, 1, "H_P3_Title", font_size=17),
            _chart_visual(_vid("p3-curve"), "lineChart", 24, 78, 660, 356, 2,
                          "T_P3_Curve", "zone_curves", "hour",
                          [("zone_curves", "ratio_to_mean", False)], "zone_curves", "zone_name"),
            _chart_visual(_vid("p3-rain"), "clusteredBarChart", 700, 78, 556, 356, 3,
                          "T_P3_Rain", "zone_summary", "zone_name",
                          [("zone_summary", "rain_moto_pct", False)]),
            _table_visual(_vid("p3-tbl"), 24, 450, 1232, 246, 4, "T_P3_Table", [
                ("zone_summary", "zone_name", False),
                ("zone_summary", "cameras", False),
                ("zone_summary", "mean_veh_frame", False),
                ("zone_summary", "peak_08", False),
                ("zone_summary", "peak_18", False),
                ("zone_summary", "rain_moto_pct", False),
                ("zone_summary", "wet_cams", False),
                ("zone_summary", "wet_hours", False),
                ("zone_summary", "top_pois_500m", False),
            ]),
        ]),
        ("page04_shift", "04. Modal Shift & Spatial Proof", [
            _header_card(_vid("p4-hdr"), 24, 12, 1232, 52, 1, "H_P4_Title", font_size=17),
            _chart_visual(_vid("p4-nat"), "clusteredColumnChart", 24, 78, 608, 292, 2,
                          "T_P4_Nat", "natural_experiment", "cls",
                          [("natural_experiment", "effect_pct_points", False)]),
            _chart_visual(_vid("p4-den"), "clusteredBarChart", 648, 78, 608, 292, 3,
                          "T_P4_Den", "denser_share", "feature",
                          [("denser_share", "denser_share", False), ("denser_share", "other_share", False)]),
            _table_visual(_vid("p4-cams"), 24, 384, 676, 312, 4, "T_P4_Cams", [
                ("top_cameras", "camera_id", False),
                ("top_cameras", "location_en", False),
                ("top_cameras", "effect_pct", False),
                ("top_cameras", "n_wet_hours", False),
            ], font_size=9),
            _chart_visual(_vid("p4-reb"), "lineChart", 716, 384, 540, 312, 5,
                          "T_P4_Reb", "rebound", "minute",
                          [("rebound", "ratio", False)], "rebound", "cls"),
        ]),
        ("page05_ml", "05. Supervised ML & Drivers", [
            _header_card(_vid("p5-hdr"), 24, 12, 1232, 50, 1, "H_P5_Title", font_size=17),
            _card_visual(_vid("p5-c1"), 24, 74, 396, 88, 2, "city_effect", "ML Weekend R2 (Baseline)", "T_P5_C1"),
            _card_visual(_vid("p5-c2"), 440, 74, 396, 88, 3, "city_effect", "ML Moto R2 (Baseline)", "T_P5_C2"),
            _card_visual(_vid("p5-c3"), 856, 74, 400, 88, 4, "city_effect", "YOLO11s Test MAE", "T_P5_C3"),
            _chart_visual(_vid("p5-imp"), "clusteredBarChart", 24, 174, 608, 260, 5,
                          "T_P5_Imp", "ml_feature_importance", "feature",
                          [("ml_feature_importance", "importance_mean", False)],
                          "ml_feature_importance", "target"),
            _chart_visual(_vid("p5-corr"), "clusteredBarChart", 648, 174, 608, 260, 6,
                          "T_P5_Corr", "correlations", "feature_label",
                          [("correlations", "pearson_r", False)],
                          "correlations", "target"),
            _table_visual(_vid("p5-met"), 24, 446, 1232, 250, 7, "T_P5_Met", [
                ("ml_summary", "target", False),
                ("ml_summary", "model", False),
                ("ml_summary", "mae", False),
                ("ml_summary", "rmse", False),
                ("ml_summary", "r2", False),
            ]),
        ]),
        ("page06_action", "06. Actions & Roadmap", [
            _header_card(_vid("p6-hdr"), 24, 12, 1232, 54, 1, "H_P6_Title", font_size=18),
            _card_visual(_vid("p6-act1"), 24, 84, 396, 276, 2, "ui_lang", "M_P6_Act1", "T_P6_Act1", font_size=13),
            _card_visual(_vid("p6-act2"), 442, 84, 396, 276, 3, "ui_lang", "M_P6_Act2", "T_P6_Act2", font_size=13),
            _card_visual(_vid("p6-act3"), 860, 84, 396, 276, 4, "ui_lang", "M_P6_Act3", "T_P6_Act3", font_size=13),
            _card_visual(_vid("p6-road"), 24, 378, 1232, 316, 5, "ui_lang", "M_P6_Road", "T_P6_Road", font_size=14),
        ]),
    ]

    pages_dir = def_rep / "pages"
    if pages_dir.exists():
        shutil.rmtree(pages_dir)
    page_ids = [p[0] for p in pages]
    _write_json(pages_dir / "pages.json", {
        "$schema": "https://developer.microsoft.com/json-schemas/fabric/item/report/definition/pagesMetadata/1.0.0/schema.json",
        "pageOrder": page_ids,
        "activePageName": page_ids[0],
    })

    for pid, title, visuals in pages:
        pdir = pages_dir / pid
        _write_json(pdir / "page.json", {
            "$schema": "https://developer.microsoft.com/json-schemas/fabric/item/report/definition/page/1.2.0/schema.json",
            "name": pid,
            "displayName": title,
            "displayOption": "FitToPage",
            "height": 720,
            "width": 1280,
        })
        for vis in visuals:
            _write_json(pdir / "visuals" / vis["name"] / "visual.json", vis)

    return PBI_DIR / f"{PROJECT_NAME}.pbip"


if __name__ == "__main__":
    pbip = build_project()
    print(f"[+] Built Power BI Project -> {pbip}")
