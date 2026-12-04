"""Extra insight from the camera counts. Summary: docs/insights-extra_th.md

1 morning peak = motorcycles: in-frame count per hour vs 11-13h at the same camera, by class, day type and rhythm.

Rain hours and the 2 hours after rain at the same camera are left out (motorcycles stay low then, rebound.csv).
Writes DataAnalysis/output/insight1_*.csv and DataAnalysis/figures/insight1_*.png. Needs output/rhythm_camera.csv (rhythm.py).
Run from the repo root:  python -m DataAnalysis.rain.insights_extra
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from DataAnalysis.rain.common import FIG_DIR, OUT_DIR, bootstrap_ci

plt.rcParams["font.family"] = ["Leelawadee UI", "Tahoma", "DejaVu Sans"]
MOTO, CAR, GREY = "#D85A30", "#534AB7", "#888888"

ch = pd.read_csv(OUT_DIR / "camera_hour.csv", parse_dates=["hour_ts"])
cam = pd.read_csv(OUT_DIR / "camera.csv").set_index("camera_id")
rhythm = pd.read_csv(OUT_DIR / "rhythm_camera.csv").set_index("camera_id").rhythm
wet = ch.loc[ch.wet, ["camera_id", "hour_ts"]]
after = pd.concat([wet.assign(hour_ts=wet.hour_ts + pd.Timedelta(hours=k)) for k in (1, 2)])
ch["after_rain"] = pd.MultiIndex.from_frame(ch[["camera_id", "hour_ts"]]).isin(pd.MultiIndex.from_frame(after))
clean = ch[~ch.wet & ~ch.after_rain]


def ci(rows: list, f) -> tuple:
    """Point estimate and camera-bootstrap 95% CI of f(per-camera rows)."""
    return (f(rows), *bootstrap_ci(rows, f))


def sums(rows):
    return np.sum(rows, axis=0)


def save(df: pd.DataFrame, name: str) -> pd.DataFrame:
    df.to_csv(OUT_DIR / f"{name}.csv", index=False)
    return df


# ---- 1. morning peak = motorcycles --------------------------------------------------------------------------
def change_rows(d: pd.DataFrame, cls: str, hod: int) -> list:
    """Per camera [sum at hod, n at hod, sum midday 11-13, n midday]."""
    at = d[d.hod == hod].groupby("camera_id")[cls].agg(["sum", "count"])
    mid = d[d.hod.between(11, 13)].groupby("camera_id")[cls].agg(["sum", "count"])
    return list(at.join(mid, rsuffix="_mid", how="inner").to_numpy(float))


def peak_change(rows) -> float:
    s = sums(rows)
    return (s[0] / s[1]) / (s[2] / s[3]) - 1


def morning_peak() -> pd.DataFrame:
    rows = []
    for wk, d in clean.groupby("weekend"):
        for cls in ("motorcycle", "car"):
            for h in range(6, 22):
                rows.append(("weekend" if wk else "weekday", "all", cls, h, *ci(change_rows(d, cls, h), peak_change)))
    wd = clean[~clean.weekend].join(rhythm, on="camera_id").dropna(subset=["rhythm"])
    for k, d in wd.groupby("rhythm"):
        for cls in ("motorcycle", "car"):
            rows.append(("weekday", k, cls, 8, *ci(change_rows(d, cls, 8), peak_change)))
    t = save(pd.DataFrame(rows, columns=["day", "rhythm", "cls", "hod", "change", "lo", "hi"]), "insight1_morning_peak")

    fig, ax = plt.subplots(figsize=(8, 4.2))
    for cls, col, name in [("motorcycle", MOTO, "มอไซค์"), ("car", CAR, "รถยนต์")]:
        for day, ls in [("weekday", "-"), ("weekend", ":")]:
            s = t[(t.day == day) & (t.rhythm == "all") & (t.cls == cls)]
            ax.plot(s.hod, s.change * 100, ls, color=col, lw=2.4 if day == "weekday" else 1.4,
                    label=f"{name} {'วันธรรมดา' if day == 'weekday' else 'วันหยุด'}")
            if day == "weekday":
                ax.fill_between(s.hod, s.lo * 100, s.hi * 100, color=col, alpha=0.15, lw=0)
    ax.axvspan(18.5, 21.2, color=GREY, alpha=0.12)
    ax.text(18.6, ax.get_ylim()[1] * 0.9, "มืด: นับมอไซค์\nได้ต่ำกว่าจริง", fontsize=8, color="#555")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(range(6, 22, 2), [f"{h:02d}:00" for h in range(6, 22, 2)])
    ax.set_ylabel("รถในภาพ เทียบช่วง 11-13 น. ของกล้องเดียวกัน (%)")
    ax.set_title("พีคเช้าเป็นของมอไซค์ ส่วนพีคเย็นเป็นของทุกคน", loc="left", fontsize=13)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(FIG_DIR / "insight1_morning_peak.png", dpi=160); plt.close(fig)
    return t


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    t = morning_peak()
    print(t[(t.hod.isin([8, 17])) | (t.rhythm != "all")].round(3).to_string(index=False))
