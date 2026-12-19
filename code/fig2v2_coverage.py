"""fig2v2_coverage (card FIGV2, Dec 18): only the y label -> "state coverage" and the star legend title -> "frame coverage,
<K> futures:"; writes fig2_coverage_v2. Based on: fig2_coverage: coverage against the number of futures K (1, 2, 4, 8, 16), short look (top) and long look (bottom).

Development, 126 recordings. Every number is read at run time (nothing typed in):
  tables/night/e1_coverage_at_k.csv  rows METHOD (ours, state level), NAIVE (physics without the selector, weighted draw),
                                     B (chance: K guesses from the base rate), SUMMARY (1,000 rollouts contain the real outcome;
                                     chance_B = as many base-rate guesses as the rollouts hold distinct outcomes)
  tables/night/e1_control.csv        per-recording control; used only to check the SUMMARY means
  tables/postfix/R2_coverage.csv     rows BASE and METHOD at K = 4 (base video model, four samples; ours, four futures;
                                     both PICTURES through the read-out, drawn as stars, dodged right of K = 4)
FIGFIX: the "as many base-rate guesses" value is no longer printed in the figure (it goes in the caption);
ours on pictures is added beside the base video model; rollout label names "the real outcome"; stars dodged.
Writes report2/common/fig2_coverage.pdf (vector) and .png (200 dpi preview). Rerunnable.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OO = "/pscratch/sd/b/bobby/rfr_b/oov2"
E1 = f"{OO}/tables/night/e1_coverage_at_k.csv"
CTL = f"{OO}/tables/night/e1_control.csv"
R2 = f"{OO}/tables/postfix/R2_coverage.csv"
OUT = f"{OO}/report2/common/fig2_coverage_v2"

PURPLE, BLUE, ORANGE, GREY = "#483e8c", "#1b76d2", "#dc8969", "#8a8a8a"

plt.rcParams.update({
    "font.family": "Liberation Sans", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
})

e1 = pd.read_csv(E1, dtype={"point": str})
ctl = pd.read_csv(CTL, dtype={"point": str})
r2 = pd.read_csv(R2, dtype={"point": str}).drop_duplicates(subset=["point", "row", "K"])


def curve(point, row):
    d = e1[(e1["point"] == point) & (e1["row"] == row) & (e1["quantity"] == "coverage@K")].copy()
    d["K"] = d["K"].astype(float).astype(int)
    d = d.sort_values("K")
    assert d["K"].duplicated().sum() == 0
    return d["K"].to_numpy(), d["value"].to_numpy(), d["lo"].to_numpy(), d["hi"].to_numpy()


def summary(point, prefix):
    d = e1[(e1["point"] == point) & (e1["row"] == "SUMMARY") & (e1["quantity"].str.startswith(prefix))]
    assert len(d) == 1, (point, prefix)
    return float(d["value"].iloc[0])


def base_point(point, row="BASE"):
    d = r2[(r2["point"] == point) & (r2["row"] == row)]
    K = int(d["K_available"].max())          # the base video model's samples (4)
    d = d[d["K"] == K]
    assert len(d) == 1
    return float(d["coverage"].iloc[0]), int(d["n_rec"].iloc[0]), K


def n_rollouts(point):
    d = r2[(r2["point"] == point) & (r2["row"] == "UPPER_BOUND")]
    return int(d["K"].iloc[0])               # 1000


fig, axes = plt.subplots(2, 1, figsize=(3.25, 3.15), sharex=True)
for ax, point, title in ((axes[0], "+0", "short look"), (axes[1], "+2", "long look")):
    up = summary(point, "particles_hold_truth")
    chB = summary(point, "chance_B")
    c = ctl[ctl["point"] == point]
    assert abs(c["particles_hold_truth"].mean() - up) < 1e-3 and abs(c["chance_B"].mean() - chB) < 1e-3
    n_rec = len(c)

    xs = {}
    for row, col, mk in (("B", GREY, "s"), ("NAIVE", BLUE, "o"), ("METHOD", PURPLE, "o")):
        K, v, lo, hi = curve(point, row)
        x = np.log2(K)
        xs[row] = (x, v)
        if row == "METHOD":
            ax.fill_between(x, lo, hi, color=col, alpha=0.15, lw=0, zorder=1)
        ax.plot(x, v, color=col, lw=1.3, marker=mk, ms=3.2, zorder=3, clip_on=False)
    # level: the 1,000 rollouts contain the real outcome (as many base-rate guesses printed beside it)
    ax.axhline(up, color="black", lw=0.9, ls=(0, (4, 2)), zorder=2)
    bv, bn, bK = base_point(point)
    assert bn == n_rec
    nroll = n_rollouts(point)
    mv, mn, mK = base_point(point, "METHOD")
    assert mn == n_rec and mK == bK
    # picture-level points, dodged to the right of K so they do not sit on the state-level markers
    DODGE = 0.22
    star = ax.plot(np.log2(bK) + DODGE, bv, marker="*", ms=6.5, mfc=ORANGE, mec="black", mew=0.5, zorder=4, ls="none")[0]
    mstar = ax.plot(np.log2(mK) + DODGE, mv, marker="*", ms=6.5, mfc=PURPLE, mec="black", mew=0.5, zorder=4, ls="none")[0]
    print(point, "rollouts", up, "chance_B", chB, "ours pictures K4", mv, "base pictures K4", bv)

    ax.set_ylim(0, 1.0)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0", "0.25", "0.50", "0.75", "1.00"])
    ax.set_xlim(-0.2, np.log2(curve(point, "METHOD")[0][-1]) + 0.2)
    ax.grid(color="0.85", lw=0.5, ls=(0, (3, 3)), zorder=0)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    ax.text(0.0, 1.03, title, transform=ax.transAxes, ha="left", va="bottom", fontsize=8)
    ax.set_ylabel("state coverage")

    lab = dict(fontsize=7.5, zorder=5, clip_on=False)
    ax.text(-0.12, up + 0.02, f"{nroll:,} rollouts contain the real outcome: {up:.2f}", ha="left", va="bottom",
            bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none"), **lab)
    # end labels in the right gutter
    xe = ax.get_xlim()[1] + 0.12
    ends = [("METHOD", PURPLE, "ours", 1), ("NAIVE", BLUE, "physics without\nthe selector", 2), ("B", "0.3", "chance", 1)]
    # place end labels at their last value, pushed apart (top to bottom) so that no two overlap
    line_h = 0.095  # one 7.5 pt line in data units of this panel
    ypos, prev_bottom = [], None
    for row, col, txt, nl in ends:
        yv = xs[row][1][-1]
        if prev_bottom is not None and yv + nl * line_h / 2 > prev_bottom:
            yv = prev_bottom - nl * line_h / 2
        ypos.append(yv)
        prev_bottom = yv - nl * line_h / 2
    for (row, col, txt, nl), yv in zip(ends, ypos):
        ax.text(xe, yv, txt, ha="left", va="center", color=col, linespacing=1.0, **lab)
    if point == "+0":
        ax.legend([mstar, star], ["ours", "base video model"], loc="upper left",
                  title=f"frame coverage, {bK} futures:", title_fontsize=7.5, alignment="left",
                  bbox_to_anchor=(-0.17, up - 0.05), bbox_transform=ax.transData, frameon=False,
                  handlelength=1.0, handletextpad=0.4, borderaxespad=0.0, labelspacing=0.2, fontsize=7.5)

Ks = curve("+0", "METHOD")[0]
axes[1].set_xticks(np.log2(Ks))
axes[1].set_xticklabels([str(k) for k in Ks])
axes[1].set_xlabel("number of futures K")
fig.subplots_adjust(left=0.155, right=0.735, top=0.94, bottom=0.115, hspace=0.32)
fig.savefig(OUT + ".pdf")
fig.savefig(OUT + ".png", dpi=200)
print("wrote", OUT + ".pdf", OUT + ".png")
