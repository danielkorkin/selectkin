"""Design funnel for the poster: 26,866 -> 4,817 -> 571 -> 526.

Run:  python design_funnel.py
Out:  design_funnel.png (transparent, 600 dpi) + design_funnel.pdf (vector)
"""

import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib import font_manager

# ---- data -------------------------------------------------------------
stages = ["Generated", "Refold ≤ 2 Å", "Passed filters", "In drug site"]
counts = [26866, 4817, 571, 526]
colors = [
    "#BDBDBD",
    "#9EBBD8",
    "#3B75AF",
    "#1F4E79",
]  # bar colors (same as notebook fig1)
pct_colors = ["#757575", "#3B75AF", "#3B75AF", "#1F4E79"]  # darker, readable text

# ---- style ------------------------------------------------------------
font = (
    "Roboto"
    if any("Roboto" in f.name for f in font_manager.fontManager.ttflist)
    else "DejaVu Sans"
)
sns.set_theme(style="white", context="poster", font=font)
INK = "#222222"
SMALL, BIG = 26, 32  # pt

# ---- plot -------------------------------------------------------------
fig, ax = plt.subplots(figsize=(9, 8))
total = counts[0]
row = [3, 2, 1, 0]  # top to bottom

for y, name, n, c, pc in zip(row, stages, counts, colors, pct_colors):
    w = n / total
    # centred bar, PowerPoint-funnel style
    ax.barh(y, w, left=-w / 2, height=0.5, color=c)
    # stage name above the bar
    ax.text(0, y + 0.42, name, ha="center", va="center", fontsize=SMALL, color=INK)
    pct = f"{100 * n / total:.0f}%" if n / total >= 0.1 else f"{100 * n / total:.1f}%"
    if w > 0.35:  # wide bar: count inside, % to the right
        ax.text(
            0,
            y,
            f"{n:,}",
            ha="center",
            va="center",
            fontsize=BIG,
            fontweight="bold",
            color="white" if c != "#BDBDBD" else INK,
        )
        ax.text(
            w / 2 + 0.03,
            y,
            pct,
            ha="left",
            va="center",
            fontsize=BIG,
            fontweight="bold",
            color=pc,
        )
    else:  # narrow bar: count left, % right
        ax.text(
            -w / 2 - 0.03,
            y,
            f"{n:,}",
            ha="right",
            va="center",
            fontsize=BIG,
            fontweight="bold",
            color=INK,
        )
        ax.text(
            w / 2 + 0.03,
            y,
            pct,
            ha="left",
            va="center",
            fontsize=BIG,
            fontweight="bold",
            color=pc,
        )

ax.set_title(
    "Strict filtering: 2% kept", fontsize=BIG, fontweight="bold", color=INK, pad=10
)
ax.set_xlim(-0.62, 0.62)
ax.set_ylim(-0.45, 3.8)
ax.axis("off")

fig.tight_layout()
fig.savefig("design_funnel.png", dpi=600, transparent=True, bbox_inches="tight")
fig.savefig("design_funnel.pdf", transparent=True, bbox_inches="tight")
