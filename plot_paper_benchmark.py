"""
Generates a clean, slide-ready chart of Chronos Benchmark II (Zero-Shot, 27 datasets)
using the exact Aggregated Relative WQL and MASE values from Figure 5 of Ansari et al. (2024).
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

OUT_DIR = "experiment_outputs"
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    "font.size": 9.5,
    "axes.titlesize": 11,
    "axes.labelsize": 9.5,
    "figure.dpi": 200,
})

# Exact values from Figure 5 (Benchmark II: Zero-Shot, 27 datasets)
wql_data = [
    ("TFT", 0.639, "Task-Specific"),
    ("Chronos-T5 (Large)", 0.645, "Chronos (Zero-Shot)"),
    ("Chronos-T5 (Base)", 0.662, "Chronos (Zero-Shot)"),
    ("Chronos-T5 (Small)", 0.667, "Chronos (Zero-Shot)"),
    ("N-HiTS", 0.672, "Task-Specific"),
    ("Chronos-T5 (Mini)", 0.678, "Chronos (Zero-Shot)"),
    ("PatchTST", 0.684, "Task-Specific"),
    ("Moirai-1.0-R (Base)", 0.696, "Other Pretrained"),
    ("SCUM", 0.728, "Local"),
    ("DeepAR", 0.733, "Task-Specific"),
    ("DLinear", 0.757, "Task-Specific"),
    ("AutoARIMA", 0.761, "Local"),
    ("LLMTime", 0.804, "Other Pretrained"),
    ("AutoETS", 0.838, "Local"),
    ("Seasonal Naive", 1.000, "Local"),
    ("Lag-Llama", 1.097, "Other Pretrained"),
]

mase_data = [
    ("PatchTST", 0.810, "Task-Specific"),
    ("Chronos-T5 (Large)", 0.823, "Chronos (Zero-Shot)"),
    ("N-HiTS", 0.830, "Task-Specific"),
    ("Chronos-T5 (Base)", 0.832, "Chronos (Zero-Shot)"),
    ("SCUM", 0.838, "Local"),
    ("Chronos-T5 (Small)", 0.841, "Chronos (Zero-Shot)"),
    ("DeepAR", 0.843, "Task-Specific"),
    ("TFT", 0.847, "Task-Specific"),
    ("Chronos-T5 (Mini)", 0.850, "Chronos (Zero-Shot)"),
    ("Moirai-1.0-R (Large)", 0.876, "Other Pretrained"),
    ("AutoTheta", 0.875, "Local"),
    ("DLinear", 0.894, "Task-Specific"),
    ("AutoARIMA", 0.908, "Local"),
    ("AutoETS", 0.953, "Local"),
    ("LLMTime", 0.962, "Other Pretrained"),
    ("Seasonal Naive", 1.000, "Local"),
]

# Sort ascending (best at top)
wql_data.sort(key=lambda x: x[1])
mase_data.sort(key=lambda x: x[1])

colors = {
    "Chronos (Zero-Shot)": "#008080",   # TealAccent
    "Task-Specific": "#1B365D",         # NavyPrimary
    "Other Pretrained": "#E69F00",      # Amber
    "Local": "#8C96A5",                 # Slate Grey
}

fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.2))

for ax, data, title, xlabel in [
    (axes[0], wql_data, "Probabilistic Forecast (WQL)", "Agg. Relative WQL (lower is better)"),
    (axes[1], mase_data, "Point Forecast (MASE)", "Agg. Relative MASE (lower is better)"),
]:
    labels = [d[0] for d in data][::-1]
    vals = [d[1] for d in data][::-1]
    cats = [d[2] for d in data][::-1]
    bar_cols = [colors[c] for c in cats]

    y = np.arange(len(labels))
    bars = ax.barh(y, vals, color=bar_cols, height=0.72, edgecolor="none")
    ax.axvline(1.0, color="#B22222", ls="--", lw=1.1, alpha=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.5)
    for idx, (lbl, cat) in enumerate(zip(labels, cats)):
        if cat == "Chronos (Zero-Shot)":
            ax.get_yticklabels()[idx].set_fontweight("bold")
            ax.get_yticklabels()[idx].set_color("#005555")
    for bar, v in zip(bars, vals):
        ax.text(v + 0.012, bar.get_y() + bar.get_height() / 2, f"{v:.3f}",
                va="center", ha="left", fontsize=7.5)
    ax.set_xlim(0, max(vals) * 1.15)
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

legend_elements = [Patch(facecolor=c, label=k) for k, c in colors.items()]
fig.legend(handles=legend_elements, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.01), fontsize=9)
fig.suptitle("Benchmark II: Zero-Shot Performance on 27 Unseen Datasets (Ansari et al., 2024)",
             y=0.95, fontsize=11.5, fontweight="bold")
plt.tight_layout(rect=[0, 0, 1, 0.91])
plt.savefig(os.path.join(OUT_DIR, "fig_paper_benchmark.png"), dpi=200)
plt.savefig(os.path.join(OUT_DIR, "fig_paper_benchmark.pdf"))
plt.close()
print("Saved fig_paper_benchmark.png and .pdf")
