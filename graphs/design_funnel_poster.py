"""Design funnel for the poster: 26,866 -> 4,817 -> 571 -> 526.

Run:  python design_funnel_poster.py
Out:  design_funnel_poster.png (transparent, 9 x 8 in, 600 dpi) + design_funnel_poster.pdf (vector)
"""

import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib import font_manager

# ---- data (labels + colors match the slide) ---------------------------
stages = [
    "Peptides\ndesigned",
    "Second model\nagrees",
    "Pass all\nquality checks",
    "Sit in the\ndrug's spot",
]
counts = [26866, 4817, 571, 526]
colors = ["#9AA8BA", "#6FA8C7", "#1F8A84", "#E2572B"]

# ---- style ------------------------------------------------------------
font = (
    "Roboto"
    if any("Roboto" in f.name for f in font_manager.fontManager.ttflist)
    else "DejaVu Sans"
)
sns.set_theme(style="white", context="poster", font=font)
INK, GREY = "#1E2A38", "#5B6573"
SMALL, BIG = 26, 32  # pt
BAR_H = 0.56  # bar thickness (rows are 1 unit apart)

fig, ax = plt.subplots(figsize=(9, 8))
total = counts[0]
ys = [3, 2, 1, 0]  # top to bottom

# soft "flow" wedge from each bar into the next one
for i in range(len(counts) - 1):
    w0, w1 = counts[i] / total, counts[i + 1] / total
    y0, y1 = ys[i] - BAR_H / 2, ys[i + 1] + BAR_H / 2
    ax.fill([0, w0, w1, 0], [y0, y0, y1, y1], color=colors[i + 1], alpha=0.2, lw=0)

for y, name, n, c in zip(ys, stages, counts, colors):
    w = n / total
    pct = n / total * 100
    pct_txt = f"{pct:.0f}%" if pct >= 10 else f"{pct:.1f}%"
    ax.barh(y, w, height=BAR_H, color=c, lw=0)
    ax.text(
        -0.04,
        y,
        name,
        ha="right",
        va="center",
        fontsize=SMALL,
        color=GREY,
        linespacing=1.05,
    )
    if w > 0.5:  # wide bar: number and % inside
        ax.text(
            0.04,
            y,
            f"{n:,}",
            ha="left",
            va="center",
            fontsize=BIG,
            fontweight="bold",
            color="white",
        )
        ax.text(
            0.96,
            y,
            pct_txt,
            ha="right",
            va="center",
            fontsize=BIG,
            fontweight="bold",
            color="white",
        )
    else:  # narrow bar: number, then % in the bar's color
        ax.text(
            w + 0.04,
            y,
            f"{n:,}",
            ha="left",
            va="center",
            fontsize=BIG,
            fontweight="bold",
            color=INK,
        )
        ax.text(
            0.96,
            y,
            pct_txt,
            ha="right",
            va="center",
            fontsize=BIG,
            fontweight="bold",
            color=c,
        )

ax.set_title(
    "Strict filtering keeps the best 2%",
    fontsize=BIG,
    fontweight="bold",
    color=INK,
    loc="right",
    pad=14,
)
ax.set_xlim(0, 1)
ax.set_ylim(-0.4, 3.4)
ax.axis("off")

# leave room on the left for the stage names, keep the canvas exactly 9 x 8 in
fig.subplots_adjust(left=0.36, right=0.98, top=0.9, bottom=0.03)
fig.savefig("design_funnel_poster.png", dpi=600, transparent=True)
fig.savefig("design_funnel_poster.pdf", transparent=True)
