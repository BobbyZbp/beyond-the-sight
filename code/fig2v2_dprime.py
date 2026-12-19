"""fig2v2_dprime (card FIGV2, Dec 18): only the row label "tuned (LoRA)" -> "tuned on / real footage" (and a little more space around that row, gap after "prompted" 0.2 -> 0.35 and after "tuned" 0 -> 0.3 row units, so that the two-line labels do not touch); writes fig2_dprime_v2.
Based on: fig2_dprime: sensitivity d' with 95 % intervals at the short look, development (126) and test (47).

Reads (nothing typed in):
  tables/postfix/R1_which_objects_fall.csv   point +0, group ALL126 (development)
  tables/night/test_rows.csv                 point +0, group ALL47  (test, finished table; verified V42)
Writes report2/common/fig2_dprime.pdf (vector) and .png (200 dpi preview).
Rerunnable: overwrites only its own two outputs.
FIGFIX: "prompted" relabelled "prompted (one prompt)" (row P1 only); tick "0" printed as "0.0".
"""
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OO = "/pscratch/sd/b/bobby/rfr_b/oov2"
DEV = f"{OO}/tables/postfix/R1_which_objects_fall.csv"
TST = f"{OO}/tables/night/test_rows.csv"
OUT = f"{OO}/report2/common/fig2_dprime_v2"

PURPLE, BLUE, ORANGE, GREY = "#483e8c", "#1b76d2", "#dc8969", "#7a7a7a"
PRIME = "′"

plt.rcParams.update({
    "font.family": "Liberation Sans", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.5,
    "pdf.fonttype": 42, "ps.fonttype": 42, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.unicode_minus": True,
})

# rows top to bottom (story spec order); (label, csv row id, colour)
ROWS = [
    ("real frames", "REAL", "black"),
    ("base video model", "BASE", ORANGE),
    ("prompted\n(one prompt)", "P1", ORANGE),
    ("tuned on\nreal footage", "LORA_D", ORANGE),
    ("VACE-14B", "VACE14B", ORANGE),
    ("LTX-Video", "LTXV4", ORANGE),
    ("last-frame copy", "FROZEN_VIDEO", GREY),
    ("physics without\nthe selector", "NAIVE", BLUE),
    ("ours", "METHOD", PURPLE),
]


def load(path, group):
    d = pd.read_csv(path, dtype={"point": str})
    d = d[(d["point"] == "+0") & (d["group"] == group)]
    d = d.drop_duplicates(subset=["point", "group", "row"])
    assert not d.duplicated(subset=["row"]).any()
    return d.set_index("row")


dev = load(DEV, "ALL126")
tst = load(TST, "ALL47")
# cross-check: the test table carries the development d' it was joined to
for _, rid, _ in ROWS:
    assert rid in dev.index and rid in tst.index, rid
    assert abs(dev.loc[rid, "dprime"] - tst.loc[rid, "dev_dprime"]) < 1e-4, rid
n_dev = int(dev.loc["METHOD", "n_rec"])
n_tst = int(tst.loc["METHOD", "n_rec"])

# y positions with small gaps between groups (real | video models | memory + physics)
gap_after = {"REAL": 0.45, "BASE": 0.2, "P1": 0.35, "LORA_D": 0.3, "LTXV4": 0.45, "FROZEN_VIDEO": 0.2, "NAIVE": 0.2}
ys, y = {}, 0.0
for _, rid, _ in ROWS:
    ys[rid] = y
    y -= 1.0 + gap_after.get(rid, 0.0)

XMAX = 1.75
fig, ax = plt.subplots(figsize=(3.25, 2.6))
off = 0.17
for label, rid, col in ROWS:
    yc = ys[rid]
    for df, dy, filled in ((dev, +off, True), (tst, -off, False)):
        r = df.loc[rid]
        d, lo, hi = r["dprime"], r["d_lo"], r["d_hi"]
        if rid == "REAL":
            continue
        ax.plot([lo, hi], [yc + dy] * 2, color=col, lw=1.0, solid_capstyle="butt", zorder=2)
        ax.plot(d, yc + dy, marker="o" if filled else "D", ms=4.0 if filled else 3.6,
                mfc=col if filled else "white", mec=col, mew=1.0, zorder=3)
    if rid == "REAL":
        # off-scale reference: values read from the csv
        txt = f"{dev.loc[rid, 'dprime']:.2f} dev., {tst.loc[rid, 'dprime']:.2f} test"
        ax.annotate("", xy=(XMAX - 0.02, yc), xytext=(XMAX - 0.22, yc),
                    arrowprops=dict(arrowstyle="-|>", color="black", lw=0.8, mutation_scale=7))
        ax.text(XMAX - 0.25, yc, txt, ha="right", va="center", fontsize=7.5)
    hf0 = (tst.loc[rid, "H3"] == 0) and (tst.loc[rid, "F3"] == 0) and (dev.loc[rid, "H3"] == 0) and (dev.loc[rid, "F3"] == 0)
    if hf0:
        hi = max(dev.loc[rid, "d_hi"], tst.loc[rid, "d_hi"])
        ax.text(hi + 0.08, yc, "moves nothing", ha="left", va="center", fontsize=7.5, color="black")

ax.axvline(0, color="black", lw=0.7, ls=(0, (3, 2)), zorder=1)
ax.text(0.04, ys["REAL"] + 0.6, "chance", ha="left", va="bottom", fontsize=7.5)

ax.set_yticks([ys[r] for _, r, _ in ROWS])
ax.set_yticklabels([l for l, _, _ in ROWS])
for t, (_, _, col) in zip(ax.get_yticklabels(), ROWS):
    t.set_color("black")
ax.set_ylim(ys["METHOD"] - 0.65, ys["REAL"] + 1.25)
ax.set_xlim(-0.75, XMAX)
ax.set_xticks([-0.5, 0, 0.5, 1.0, 1.5])
ax.set_xticklabels(["\u22120.5", "0.0", "0.5", "1.0", "1.5"])
ax.set_xlabel(f"sensitivity d{PRIME}, short look")
ax.grid(axis="x", color="0.85", lw=0.5, ls=(0, (3, 3)), zorder=0)
ax.tick_params(axis="y", length=0)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)

# two-entry key, lower right (empty region)
from matplotlib.lines import Line2D
h = [Line2D([], [], color="0.25", marker="o", ms=4.0, mfc="0.25", lw=1.0, label=f"development ({n_dev})"),
     Line2D([], [], color="0.25", marker="D", ms=3.6, mfc="white", lw=1.0, label=f"test ({n_tst})")]
ax.legend(handles=h, loc="center left", bbox_to_anchor=(0.52, (ys["VACE14B"] + ys["LTXV4"]) / 2),
          bbox_transform=ax.transData, frameon=False, handlelength=1.6, borderaxespad=0.0, labelspacing=0.35)

fig.subplots_adjust(left=0.285, right=0.965, top=0.99, bottom=0.165)
fig.savefig(OUT + ".pdf")
fig.savefig(OUT + ".png", dpi=200)
print("wrote", OUT + ".pdf", OUT + ".png")
