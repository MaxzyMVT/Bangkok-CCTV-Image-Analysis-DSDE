"""Road rhythms: cluster cameras by weekday hourly shape, then rain effect and nearby POI per rhythm.

Usage (after run_all.py):  python DataAnalysis/rain/rhythm.py
Writes DataAnalysis/figures/rhythm_*.png and DataAnalysis/output/rhythm_*.csv. Summary: docs/road-rhythms_th.md
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from sklearn.cluster import KMeans

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "DataAnalysis" / "figures"
TAB = ROOT / "DataAnalysis" / "output"
OUT.mkdir(exist_ok=True)
plt.rcParams["font.family"] = ["Leelawadee UI", "Tahoma", "DejaVu Sans"]
NAMES = ["ย่านคนอยู่อาศัย", "ย่านธุรกิจ", "ถนนสายหลักขาออก"]
COL = ["#534AB7", "#1D9E75", "#D85A30"]

ch = pd.read_csv(ROOT / "DataAnalysis/output/camera_hour.csv")
cam = pd.read_csv(ROOT / "DataAnalysis/output/camera.csv").set_index("camera_id")
poi = pd.read_csv(ROOT / "DataEngineering/WebScraping/raw/openstreetmap/osm_poi.csv")

wk = ch[~ch.weekend & ~ch.wet]
prof = wk.pivot_table(index="camera_id", columns="hod", values="total", aggfunc="mean")
prof = prof.dropna(thresh=13).interpolate(axis=1, limit_direction="both")
shape = prof.div(prof.mean(axis=1), axis=0)
raw = KMeans(3, n_init=20, random_state=0).fit_predict(shape)
order = pd.Series(shape[8].values).groupby(raw).mean().sort_values(ascending=False).index  # 0 = strongest 08:00 peak
lab = pd.Series(pd.Series(raw).map({o: i for i, o in enumerate(order)}).values, index=shape.index)
assert lab.value_counts().sum() == len(shape)

# 1. rhythm curves
fig, ax = plt.subplots(figsize=(8, 4.2))
for c in range(3):
    ids = lab[lab == c].index
    for i in ids:
        ax.plot(shape.columns, shape.loc[i], color=COL[c], alpha=0.07, lw=1)
    ax.plot(shape.columns, shape.loc[ids].mean(), color=COL[c], lw=3.2, label=f"{NAMES[c]} ({len(ids)} กล้อง)")
ax.axhline(1, color="#888", lw=0.8, ls="--")
ax.set_xticks(range(6, 22, 2), [f"{h:02d}:00" for h in range(6, 22, 2)])
ax.set_ylabel("รถในภาพ เทียบค่าเฉลี่ยของกล้องนั้น")
ax.set_title("ถนนกรุงเทพฯ มี 3 จังหวะ (วันธรรมดา ไม่มีฝน)", loc="left", fontsize=13)
ax.legend(frameon=False, fontsize=9, loc="upper left")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(OUT / "rhythm_curves.png", dpi=160); plt.close(fig)

# 2. map
rail = poi[poi.category == "rail_station"]
c = cam.loc[shape.index]
fig, ax = plt.subplots(figsize=(7, 7))
ax.scatter(rail.longitude, rail.latitude, s=5, c="#999", marker="s", alpha=0.4, label="สถานีรถไฟ/รถไฟฟ้า")
for k in range(3):
    d = c[lab == k]
    ax.scatter(d.longitude, d.latitude, s=70, c=COL[k], edgecolors="white", linewidths=0.8, label=NAMES[k])
pad = 0.03
ax.set_xlim(c.longitude.min() - pad, c.longitude.max() + pad); ax.set_ylim(c.latitude.min() - pad, c.latitude.max() + pad)
ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
ax.set_title("จังหวะของถนน บนแผนที่", loc="left", fontsize=13)
ax.legend(loc="lower left", fontsize=9, frameon=True)
fig.tight_layout(); fig.savefig(OUT / "rhythm_map.png", dpi=160); plt.close(fig)

# 3. rain effect per rhythm (weekday, motorcycles, hour-standardised, bootstrap by camera)
wet = ch[~ch.weekend & ch.wet].join(lab.rename("cl"), on="camera_id").dropna(subset=["cl"])
W = wet.hod.value_counts()
eff = lambda d: d.motorcycle.sum() / d.motorcycle_base.sum() - 1
def hstd(d):
    per = d.groupby("hod").apply(eff, include_groups=False); w = W.reindex(per.index)
    return (per * w).sum() / w.sum()
rng = np.random.default_rng(0); rows = []
for k in range(3):
    g = wet[wet.cl == k]; parts = {i: d for i, d in g.groupby("camera_id")}
    bs = [hstd(pd.concat([parts[i] for i in rng.choice(list(parts), len(parts))])) for _ in range(2000)]
    rows.append((hstd(g), *np.percentile(bs, [2.5, 97.5]), len(parts), len(g)))
r = pd.DataFrame(rows, columns=["e", "lo", "hi", "cams", "hours"])
print(r.round(3))
r.assign(rhythm=NAMES).to_csv(TAB / "rhythm_rain.csv", index=False)
fig, ax = plt.subplots(figsize=(7.5, 4.2))
x = np.arange(3)
ax.bar(x, r.e * 100, color=COL, yerr=[(r.e - r.lo) * 100, (r.hi - r.e) * 100], capsize=5, width=0.6)
for i, row in r.iterrows():
    ax.text(i, row.e * 100 / 2, f"{row.e:+.0%}", ha="center", va="center", color="white", fontsize=15, weight="bold")
    ax.text(i, 4, f"{int(row.cams)} กล้อง · {int(row.hours)} ชม.ฝน", ha="center", fontsize=8, color="#555")
ax.axhline(0, color="black", lw=0.8)
ax.set_xticks(x, NAMES); ax.set_ylim(-65, 10)
ax.set_ylabel("มอไซค์ เทียบชั่วโมงเดียวกันวันไม่มีฝน (%)")
ax.set_title("ฝนตก (วันธรรมดา): มอไซค์หายไปเท่าไหร่ ในแต่ละจังหวะ", loc="left", fontsize=13)
ax.text(0, -63, "เส้นดำ = ช่วงความเชื่อมั่น 95% · ส่วนต่างระหว่างกลุ่มยังไม่มีนัยสำคัญ (แนวโน้ม)", fontsize=8, color="#555")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(OUT / "rhythm_rain.png", dpi=160); plt.close(fig)

# 4. POI lift
cos = np.cos(np.radians(13.75)); cnt = {}
TH = {"school": "โรงเรียน", "market": "ตลาด", "bus_stop": "ป้ายรถเมล์", "rail_station": "รถไฟฟ้า",
      "mall": "ห้าง", "hospital": "โรงพยาบาล", "footbridge": "สะพานลอย", "traffic_signals": "สัญญาณไฟ"}
for cat, p in poi.groupby("category"):
    dy = (c.latitude.values[:, None] - p.latitude.values[None]) * 111_000
    dx = (c.longitude.values[:, None] - p.longitude.values[None]) * 111_000 * cos
    cnt[cat] = ((dx**2 + dy**2) < 500**2).sum(1)
cnt = pd.DataFrame(cnt, index=c.index)
lift = (cnt.groupby(lab).mean() / cnt.mean())[["school", "market", "bus_stop", "rail_station", "mall", "hospital"]]
fig, ax = plt.subplots(figsize=(8, 3.2))
im = ax.imshow(lift.values, cmap="RdBu_r", vmin=0.4, vmax=1.6, aspect="auto")
ax.set_xticks(range(lift.shape[1]), [TH[k] for k in lift.columns]); ax.set_yticks(range(3), NAMES)
for i in range(3):
    for j in range(lift.shape[1]):
        ax.text(j, i, f"×{lift.iat[i, j]:.2f}", ha="center", va="center", fontsize=10)
ax.set_title("รอบกล้อง 500 ม. มีอะไร (เทียบค่าเฉลี่ยทุกกล้อง, 1.00 = เท่าค่าเฉลี่ย)", loc="left", fontsize=12)
fig.tight_layout(); fig.savefig(OUT / "rhythm_poi.png", dpi=160); plt.close(fig)
lift.round(3).assign(rhythm=NAMES).to_csv(TAB / "rhythm_poi.csv", index=False)
c[["latitude", "longitude", "location_en"]].assign(rhythm=lab.map(dict(enumerate(NAMES)))).to_csv(TAB / "rhythm_camera.csv")
print("saved figures to", OUT)
