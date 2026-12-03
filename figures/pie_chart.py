#%%
import matplotlib.pyplot as plt
from matplotlib.patches import ConnectionPatch

total = 228
overlap = 101
non_overlap = 127

negative = 91
positive = 10

fig, (ax1, ax2) = plt.subplots(
    1, 2,
    figsize=(12, 6),
    gridspec_kw={"width_ratios": [1.3, 0.8]}
)

ax1.pie(
    [overlap, non_overlap],
    labels=[
        f"Overlap\n{overlap} ({overlap/total*100:.1f}%)",
        f"Not Overlapping\n{non_overlap} ({non_overlap/total*100:.1f}%)"
    ],
    startangle=90,
    counterclock=False,
    explode=[0.06, 0],
    wedgeprops={
        "edgecolor": "white",
        "linewidth": 2
    },
    textprops={
        "fontsize": 12,
        "weight": "bold"
    }
)

ax1.set_title(
    "CPTAC–TCGA BRCA Cohort Overlap",
    fontsize=17,
    fontweight="bold",
    pad=18
)

ax2.pie(
    [negative, positive],
    labels=[
        f"Negative\n{negative} ({negative/overlap*100:.1f}%)",
        f"Positive\n{positive} ({positive/overlap*100:.1f}%)"
    ],
    startangle=90,
    counterclock=False,
    explode=[0, 0.08],
    wedgeprops={
        "edgecolor": "white",
        "linewidth": 2
    },
    textprops={
        "fontsize": 11,
        "weight": "bold"
    }
)

ax2.set_title(
    "Surgical Margin Status\n(n = 101)",
    fontsize=14,
    fontweight="bold",
    pad=15
)

con1 = ConnectionPatch(
    xyA=(0.75, 0.45),
    coordsA=ax1.transData,
    xyB=(-0.85, 0.5),
    coordsB=ax2.transData,
    linewidth=1.5
)

con2 = ConnectionPatch(
    xyA=(0.75, -0.45),
    coordsA=ax1.transData,
    xyB=(-0.85, -0.45),
    coordsB=ax2.transData,
    linewidth=1.5
)

fig.add_artist(con1)
fig.add_artist(con2)

fig.text(
    0.5,
    0.03,
    "228 total samples  →  101 overlapping patients (3 duplicate's) →  91 negative / 10 positive",
    ha="center",
    fontsize=12,
    fontweight="bold"
)

plt.tight_layout(rect=[0, 0.07, 1, 1])

plt.savefig(
    "CPTAC_TCGA_margin_overlap.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()