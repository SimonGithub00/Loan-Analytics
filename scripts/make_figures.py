"""Generate the README figures from Loan_Default.csv.

Usage (from the repository root):
    python scripts/make_figures.py
Figures are written to assets/figures/.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# Palette: series blue/orange, recessive grays, diverging blue <-> gray <-> red
BLUE, ORANGE, RED = "#257de0", "#f47230", "#ec4647"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"
DIVERGING = LinearSegmentedColormap.from_list("div", [BLUE, "#efefef", RED])
DIVERGING.set_bad("#d9d9d9")

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": TEXT,
    "axes.labelcolor": TEXT2, "axes.edgecolor": GRID, "axes.titleweight": "bold",
    "axes.titlesize": 11, "axes.titlelocation": "left", "axes.spines.top": False,
    "axes.spines.right": False, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.dpi": 150,
})


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)


df = pd.read_csv(ROOT / "Loan_Default.csv")
overall = df["Status"].mean()

# 1. Missing values per column
miss = (df.isna().mean() * 100).loc[lambda s: s > 0].sort_values()
fig, ax = plt.subplots(figsize=(8, 4.6))
ax.barh(miss.index, miss.values, color=BLUE, height=0.7)
ax.grid(axis="y", visible=False)
for y, v in enumerate(miss.values):
    ax.text(v + 0.4, y, f"{v:.1f}%" if v >= 0.1 else "<0.1%", va="center", fontsize=8.5, color=TEXT2)
ax.set_xlabel("Share of rows missing (%)")
ax.set_title("Missing values per column")
save(fig, "01-missing-by-column.png")

# 2. Default rate by category (small multiples)
cats = [("credit_type", "Credit bureau"), ("loan_type", "Loan type"),
        ("Region", "Region"), ("age", "Applicant age")]
fig, axes = plt.subplots(2, 2, figsize=(10, 6.4))
for ax, (col, title) in zip(axes.flat, cats):
    rate = df.groupby(col)["Status"].mean().mul(100)
    rate = rate.sort_index() if col == "age" else rate.sort_values()
    ax.barh(rate.index.astype(str), rate.values, color=BLUE, height=0.65)
    ax.axvline(overall * 100, color=TEXT2, linestyle="--", linewidth=1)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, 105)
    for y, v in enumerate(rate.values):
        ax.text(v + 1.2, y, f"{v:.0f}%", va="center", fontsize=8.5, color=TEXT2)
    ax.set_title(title)
    ax.set_xlabel("Default rate (%)")
fig.suptitle(f"Default rate by category (dashed line = overall {overall:.1%})",
             x=0.01, ha="left", fontweight="bold", fontsize=12)
fig.tight_layout()
save(fig, "02-default-rate-by-category.png")

# 3. Distributions of key numerical features, defaulted vs repaid
feats = [("income", "Monthly income (k)"), ("LTV", "Loan-to-value (%)"),
         ("dtir1", "Debt-to-income ratio"), ("loan_amount", "Loan amount (k)")]
fig, axes = plt.subplots(2, 2, figsize=(10, 6.4))
for ax, (col, label) in zip(axes.flat, feats):
    s = df[[col, "Status"]].dropna()
    if col in ("loan_amount", "income"):
        s[col] = s[col] / 1000
    lo, hi = s[col].quantile([0.01, 0.99])
    bins = np.linspace(lo, hi, 40)
    for status, color, name in [(0, BLUE, "Repaid"), (1, ORANGE, "Defaulted")]:
        ax.hist(s.loc[s["Status"] == status, col], bins=bins, density=True,
                histtype="step", linewidth=2, color=color, label=name)
    ax.set_xlabel(label)
    ax.set_yticks([])
    ax.grid(axis="y", visible=False)
handles, labels = axes.flat[0].get_legend_handles_labels()
fig.legend(handles, labels, frameon=False, loc="upper right", ncol=2)
fig.suptitle("Feature distributions: repaid vs defaulted loans (1st-99th percentile)",
             x=0.01, ha="left", fontweight="bold", fontsize=12)
fig.tight_layout()
save(fig, "03-distributions-by-status.png")

# 4. Correlation heatmap of numerical features
num = df.select_dtypes("number").drop(columns=["ID", "year"])
corr = num.corr()
fig, ax = plt.subplots(figsize=(8.4, 7))
im = ax.imshow(np.ma.masked_invalid(corr.values), cmap=DIVERGING, vmin=-1, vmax=1)
ax.grid(False)
ax.set_xticks(range(len(corr)), corr.columns, rotation=45, ha="right")
ax.set_yticks(range(len(corr)), corr.columns)
for i in range(len(corr)):
    for j in range(len(corr)):
        v = corr.values[i, j]
        ax.text(j, i, "n/a" if np.isnan(v) else f"{v:.2f}", ha="center", va="center", fontsize=7.5,
                color="white" if abs(v) > 0.6 else TEXT)
for spine in ax.spines.values():
    spine.set_visible(False)
cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
cb.outline.set_visible(False)
ax.set_title("Correlation matrix of numerical features (Pearson)")
fig.text(0.01, -0.1, "n/a: Interest_rate_spread is missing for every defaulted loan, so no correlation with Status exists.",
         fontsize=8.5, color=TEXT2)
save(fig, "04-correlation-heatmap.png")

print(f"Figures written to {OUT}")
