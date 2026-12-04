"""Two rain checks the other tables leave out.

rain_onset:   motorcycles and cars in the 2 hours before rain starts and in the first wet hour. Do people leave
              before the rain, or only once it falls? (rebound covers the time after rain stops.)
class_effect: the city-wide rain effect for every class, buses and trucks included. Do buses change when
              motorcyclists drop out?

Both use the same matched baseline as city_effect: the camera's mean over its dry hours at the same hour of day
on the same kind of day. Bus and truck baselines are built here the same way, so camera_hour keeps its columns.
Run on its own (reads DataAnalysis/output/camera_hour.csv, writes the two CSVs and Gold tables):
    python -m DataAnalysis.rain.onset_bus
"""
import pandas as pd

from DataAnalysis.rain.common import OUT_DIR, bootstrap_ci

KEYS = ["camera_id", "hod", "weekend"]   # same baseline cells as prepare.add_baseline
CLASSES = ["motorcycle", "car", "bus", "truck", "total"]
ONSET_CLASSES = ["motorcycle", "car"]
OFFSETS = (-2, -1, 0)                    # hours relative to the first wet hour of a rain event


def _pct(groups) -> float:
    """groups: (count_sum, base_sum) pairs -> % change of the pooled sums."""
    count = sum(g[0] for g in groups)
    base = sum(g[1] for g in groups)
    return float("nan") if base == 0 else 100 * (count / base - 1)


def _effect(rows: pd.DataFrame, cls: str) -> dict:
    """Pooled change against the baseline, with a 95 % CI from resampling cameras."""
    rows = rows.dropna(subset=[cls + "_base"])
    sums = rows.groupby("camera_id")[[cls, cls + "_base"]].sum().to_numpy()
    low, high = bootstrap_ci(list(sums), _pct)
    return {"cls": cls, "effect_pct": _pct(sums), "ci_low": low, "ci_high": high,
            "n_cameras": int(rows["camera_id"].nunique()), "n_hours": len(rows)}


def with_all_baselines(ch: pd.DataFrame) -> pd.DataFrame:
    """Add bus_base and truck_base (dry-hour mean per camera, hour of day and kind of day) where missing."""
    missing = [c for c in ("bus", "truck") if c + "_base" not in ch.columns]
    if not missing:
        return ch
    base = ch[~ch["wet"]].groupby(KEYS)[missing].mean().add_suffix("_base")
    return ch.join(base, on=KEYS)


def class_effect(ch: pd.DataFrame) -> pd.DataFrame:
    """Rain effect for every vehicle class over all wet camera-hours."""
    ch = with_all_baselines(ch)
    wet = ch[ch["wet"]]
    out = pd.DataFrame([_effect(wet, c) for c in CLASSES])
    return out.rename(columns={"n_hours": "n_wet_hours"})


def onset_hours(ch: pd.DataFrame) -> pd.DataFrame:
    """First wet hour of each rain event per camera (the hour before is dry or not recorded)."""
    ch = ch.sort_values(["camera_id", "hour_ts"])
    prev_ts = ch.groupby("camera_id")["hour_ts"].shift(1)
    prev_wet = ch.groupby("camera_id")["wet"].shift(1, fill_value=False).astype(bool)
    continuous = (ch["hour_ts"] - prev_ts) == pd.Timedelta(hours=1)
    return ch.loc[ch["wet"] & ~(prev_wet & continuous), ["camera_id", "hour_ts"]]


def rain_onset(ch: pd.DataFrame) -> pd.DataFrame:
    """Change against the baseline 2 h before, 1 h before, and in the first hour of rain.
    The hours before must be dry at that camera, so they show behaviour before any rain fell there."""
    onsets = onset_hours(ch)
    by_hour = ch.set_index(["camera_id", "hour_ts"])
    out = []
    for k in OFFSETS:
        keys = pd.MultiIndex.from_arrays([onsets["camera_id"], onsets["hour_ts"] + pd.Timedelta(hours=k)])
        rows = by_hour.reindex(keys).dropna(subset=["wet"]).reset_index()
        if k < 0:
            rows = rows[~rows["wet"].astype(bool)]
        for cls in ONSET_CLASSES:
            out.append({"offset_h": k, **_effect(rows, cls)})
    return pd.DataFrame(out)


def main() -> None:
    from DataAnalysis.rain.run_all import write_tables

    ch = pd.read_csv(OUT_DIR / "camera_hour.csv", parse_dates=["hour_ts"])
    tables = {"rain_onset": rain_onset(ch), "class_effect": class_effect(ch)}
    write_tables(tables, OUT_DIR, write_lake=True)
    pd.set_option("display.width", 160)
    for name, t in tables.items():
        print(f"[+] {name}\n{t.round(1).to_string(index=False)}")


if __name__ == "__main__":
    main()
