"""Poster graph: successful peptides per protein vs. how much of the drug's pocket they fill.

Each dot = one kinase (about 1,000 peptides designed for each).
  x = successful peptides (passed every check AND sit in the drug's spot)
  y = how much of the drug's space those peptides fill (median)

Run:  python hits_per_protein_poster.py
Out:  hits_per_protein_poster.png (transparent, 9 x 8 in, 600 dpi) + .pdf (vector)
"""

import os
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter

RESULTS = Path(
    os.environ.get("BG_RESULTS", "~/boltzgen_results/11_27_26")
).expanduser()  # <- change if needed
DATA = RESULTS / "analysis_11_27_26" / "all_designs_scored.csv"

GENE = {  # UniProt ID -> gene name
    "P12931": "SRC",
    "P31749": "AKT1",
    "P10721": "KIT",
    "O60674": "JAK2",
    "P29597": "TYK2",
    "Q04771": "ACVR1",
    "P11362": "FGFR1",
    "P08581": "MET",
    "P00533": "EGFR",
    "P23458": "JAK1",
    "Q02750": "MEK1",
    "P00519": "ABL1",
    "P15056": "BRAF",
    "Q13464": "ROCK1",
    "P07949": "RET",
    "Q9UM73": "ALK",
    "P21802": "FGFR2",
    "Q06187": "BTK",
    "P04629": "NTRK1",
    "P08922": "ROS1",
    "P36888": "FLT3",
    "Q00534": "CDK6",
    "P11802": "CDK4",
    "P04626": "ERBB2",
    "P35968": "KDR",
    "P52333": "JAK3",
    "P07333": "CSF1R",
}

# ---- data: one row per protein ---------------------------------------------
d = pd.read_csv(DATA)
d["gene"] = d["pocket"].str.split("_").str[0].map(GENE)
d["candidate"] = d["candidate"].astype(bool)
hits = d[d["candidate"]]
prot = pd.DataFrame(
    {
        "designed": d.groupby("gene").size(),
        "hits": hits.groupby("gene").size(),
        "fill": hits.groupby("gene")["drug_overlap"].median() * 100,
    }
).dropna()  # keep proteins with at least one hit
n_designed = round(d.groupby("gene").size().mean(), -2)  # ~1,000 per protein
typical_fill = hits["drug_overlap"].median() * 100  # all hits pooled

# ---- style -----------------------------------------------------------------
font = (
    "Roboto"
    if any("Roboto" in f.name for f in font_manager.fontManager.ttflist)
    else "DejaVu Sans"
)
sns.set_theme(style="white", context="poster", font=font)
INK, GREY, ORANGE = "#1E2A38", "#5B6573", "#E2572B"  # same colors as the funnel graph
SMALL, BIG = 26, 32
cmap = LinearSegmentedColormap.from_list("fill", ["#B7C7D9", "#6FA8C7", "#1F8A84"])

fig, ax = plt.subplots(figsize=(9, 8))

# typical fill line
ax.axhline(typical_fill, color=GREY, lw=2, ls=(0, (4, 4)), zorder=1)
ax.text(
    148,
    typical_fill - 1.5,
    f"typical: {typical_fill:.0f}%",
    ha="right",
    va="top",
    fontsize=SMALL,
    color=GREY,
)

# dots (colored by fill, top protein in orange)
top = prot["hits"].idxmax()
rest = prot.drop(top)
ax.scatter(
    rest["hits"],
    rest["fill"],
    s=700,
    c=rest["fill"],
    cmap=cmap,
    vmin=30,
    vmax=100,
    edgecolor="white",
    linewidth=2.5,
    alpha=0.95,
    zorder=3,
)
ax.scatter(
    prot.loc[top, "hits"],
    prot.loc[top, "fill"],
    s=1100,
    color=ORANGE,
    edgecolor="white",
    linewidth=3,
    zorder=4,
)

# name the standout protein
ax.text(
    prot.loc[top, "hits"] - 8,
    prot.loc[top, "fill"],
    top,
    ha="right",
    va="center",
    fontsize=BIG,
    fontweight="bold",
    color=ORANGE,
)

# axes
ax.set_xlim(-5, 150)
ax.set_ylim(40, 103)
ax.set_yticks([50, 100])
ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
ax.set_xticks([0, 50, 100, 150])
ax.tick_params(labelsize=SMALL, colors=GREY, length=0, pad=10)
ax.set_xlabel(
    "Successful peptides per protein",
    fontsize=BIG,
    fontweight="bold",
    color=INK,
    labelpad=12,
)
ax.set_ylabel(
    "Drug pocket filled", fontsize=BIG, fontweight="bold", color=INK, labelpad=12
)
ax.grid(axis="y", color="#D5DBE3", lw=1.5)
sns.despine(left=True)
ax.spines["bottom"].set_color("#B0B8C4")
ax.spines["bottom"].set_linewidth(2)

ax.set_title(
    f"{int(n_designed):,} peptides designed per protein",
    fontsize=BIG,
    fontweight="bold",
    color=INK,
    loc="left",
    pad=20,
)

fig.subplots_adjust(left=0.2, right=0.96, top=0.88, bottom=0.17)
out = Path(__file__).with_suffix("")
fig.savefig(f"{out}.png", dpi=600, transparent=True)
fig.savefig(f"{out}.pdf", transparent=True)
print(prot.sort_values("hits", ascending=False).round(1).to_string())
