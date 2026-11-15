"""Charts for the explainer doc. usage: python charts.py <data folder> <out folder>"""
import sys, os, numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

BLUE, ORANGE = "#2a78d6", "#eb6834"      # dataviz slots 1 and 2
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#dcdcd8"

for f in os.listdir(os.path.expandvars(r"%LOCALAPPDATA%\Microsoft\Windows\Fonts")):
    if f.startswith("THSarabun"):
        font_manager.fontManager.addfont(
            os.path.expandvars(r"%LOCALAPPDATA%\Microsoft\Windows\Fonts\\" + f))
plt.rcParams.update({
    "font.family": "TH Sarabun PSK", "font.size": 15,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": "white", "axes.facecolor": "white",
})


def finish(ax, title, out, sub=None):
    ax.set_title(title, fontsize=19, weight="bold", loc="left", pad=34 if sub else 10)
    if sub:
        ax.text(0, 1.035, sub, transform=ax.transAxes, fontsize=14, color=MUTED)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}" if v >= 1000 else f"{v:g}")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    plt.tight_layout()
    plt.savefig(out, dpi=200)
    plt.close()
    print("wrote", out)


def chart_popularity(h, out):
    """Lorenz-style curve: how concentrated listening is on a few songs."""
    c = h.groupby("track_id").size().sort_values(ascending=False).to_numpy()
    x = np.arange(1, len(c) + 1) / len(c) * 100
    y = np.cumsum(c) / c.sum() * 100
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.plot(x, y, color=BLUE, lw=2)
    ax.plot([0, 100], [0, 100], color=MUTED, lw=1.2, ls=(0, (4, 4)))
    ax.text(62, 52, "ถ้าทุกเพลงถูกฟังเท่ากัน\nเส้นจะเป็นแนวนี้", color=MUTED, fontsize=13)
    at1 = np.interp(1, x, y)
    ax.plot([1], [at1], "o", ms=9, color=ORANGE, zorder=5)
    ax.annotate(f"เพลงดัง 1% แรก\nกินการฟังไป {at1:.0f}%",
                xy=(1, at1), xytext=(11, at1 - 20), fontsize=14, color=INK,
                arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.6))
    ax.set_xlabel("เพลง เรียงจากดังที่สุดไปหาดังน้อยที่สุด (%)")
    ax.set_ylabel("สัดส่วนการฟังสะสม (%)")
    ax.set_xlim(0, 100); ax.set_ylim(0, 100)
    finish(ax, "เพลงดังไม่กี่เพลง กินการฟังไปเกือบหมด", out,
           "เส้นยิ่งโก่งขึ้นซ้ายมาก ยิ่งแปลว่าการฟังกระจุกอยู่กับเพลงไม่กี่เพลง")


def chart_songs_per_user(h, out):
    per = h.groupby("user_id").size()
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    bins = np.arange(1, 62)
    ax.hist(per.clip(upper=60), bins=bins, color=BLUE, rwidth=0.82)
    med = per.median()
    ax.axvline(med, color=ORANGE, lw=2)
    ax.annotate(f"ครึ่งหนึ่งของคน\nฟังไม่ถึง {med:.0f} เพลง", xy=(med, ax.get_ylim()[1] * 0.62),
                xytext=(14, ax.get_ylim()[1] * 0.68), fontsize=14, color=INK,
                arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.6))
    ax.set_xlabel("จำนวนเพลงที่ฟัง (รวมทุกคนที่ฟังเกิน 60 เพลงไว้ที่ช่องสุดท้าย)")
    ax.set_ylabel("จำนวนคน")
    finish(ax, "คนส่วนใหญ่ฟังเพลงน้อยมาก", out,
           "นี่คือเหตุผลที่ต้องคัดเอาเฉพาะคนที่ฟังตั้งแต่ 10 เพลงขึ้นไปมาวิเคราะห์")


def chart_models(out):
    names = ["Popularity", "BPR-MF", "Same-artist", "Item-CF"]
    vals = [0.0273, 0.1053, 0.1205, 0.2129]
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    colors = [BLUE] * 3 + [ORANGE]
    ax.barh(names, vals, color=colors, height=0.62)
    for n, v in zip(names, vals):
        ax.text(v + 0.004, n, f"{v:.4f}", va="center", fontsize=15, color=INK)
    ax.set_xlim(0, 0.245)
    ax.set_xlabel("mAP@500  (ยิ่งสูงยิ่งดี)")
    ax.grid(axis="x", color=GRID, lw=0.8); ax.grid(axis="y", lw=0)
    ax.set_axisbelow(True)
    ax.set_title("Item-CF ชนะขาด แต่ไม่ได้อยู่ในเปเปอร์", fontsize=19, weight="bold", loc="left", pad=34)
    ax.text(0, 1.05, "สามตัวบนคือ baseline ของเปเปอร์ ตัวล่างคือตัวที่ใส่เพิ่มเอง",
            transform=ax.transAxes, fontsize=14, color=MUTED)
    plt.tight_layout(); plt.savefig(out, dpi=200); plt.close(); print("wrote", out)


def chart_lambda(out):
    lam = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1]
    m = [0.1053, 0.1015, 0.0897, 0.0781, 0.0141, 0.0003]
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.plot(lam, m, color=BLUE, lw=2, marker="o", ms=8)
    ax.set_xscale("log")
    ax.plot([lam[0]], [m[0]], "o", ms=11, color=ORANGE, zorder=5)
    ax.annotate("ค่าที่ดีที่สุด", xy=(lam[0], m[0]), xytext=(3e-5, 0.062), fontsize=14,
                color=INK, arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.6))
    ax.set_xlabel("ค่า lambda (มาตราส่วนลอการิทึม)")
    ax.set_ylabel("mAP@500")
    ax.set_ylim(0, 0.125)
    finish(ax, "ตั้งค่า lambda ผิด ผลพังทันที", out,
           "ตั้งแต่ 0.1 ขึ้นไป โมเดลแทบทายอะไรไม่ถูกเลย")


def chart_explorer(h, m, out):
    g = m.set_index("track_id").tags.fillna("unknown").str.split(",").str[0].str.strip()
    per = h.groupby("user_id").size()
    keep = h[h.user_id.isin(per[per >= 10].index)]
    x = keep.assign(g=keep.track_id.map(g).fillna("unknown")).groupby(["user_id", "g"]).playcount.sum()
    p = x / x.groupby(level=0).transform("sum")
    ent = -(p * np.log2(p)).groupby(level=0).sum()
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    ax.hist(ent, bins=45, color=BLUE)
    q = ent.quantile([1 / 3, 2 / 3]).to_numpy()
    for v in q:
        ax.axvline(v, color=ORANGE, lw=2)
    top = ax.get_ylim()[1]
    ax.set_ylim(0, top * 1.16)
    for lab, xpos in zip(["ฟังแนวเดียว", "ปานกลาง", "สายสำรวจ"],
                         [q[0] / 2, q.mean(), (q[1] + ent.max()) / 2]):
        ax.text(xpos, top * 1.05, lab, ha="center", fontsize=14, color=INK)
    ax.set_xlabel("คะแนน explorer (entropy ของ tags ยิ่งสูงยิ่งฟังหลากหลาย)")
    ax.set_ylabel("จำนวนคน")
    finish(ax, "คะแนน explorer แยกคนออกจากกันได้จริง", out,
           "เส้นส้มคือจุดที่จะใช้แบ่งผู้ใช้เป็นสามกลุ่ม นับเฉพาะคนที่ฟังตั้งแต่ 10 เพลงขึ้นไป")


if __name__ == "__main__":
    data, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    h = pd.read_csv(f"{data}/User Listening History.csv", encoding="utf-8-sig")
    m = pd.read_csv(f"{data}/Music Info.csv", encoding="utf-8-sig")
    chart_popularity(h, f"{out}/c1_popularity.png")
    chart_songs_per_user(h, f"{out}/c2_songs_per_user.png")
    chart_models(f"{out}/c3_models.png")
    chart_lambda(f"{out}/c4_lambda.png")
    chart_explorer(h, m, f"{out}/c5_explorer.png")
