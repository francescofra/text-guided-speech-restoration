#!/usr/bin/env python3
"""Figure for the DLAI report: WER on the extreme regime as a function of the
text-conditioning mode (verified data from the kaggle_10 final test freeze)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

modes = ["oracle", "noisy ASR", "null", "shuffled"]
wer_a_full = [0.3113, 0.4555, 0.5356, 0.5652]   # Method A Full (14M)
wer_b_hyb = [0.1053, 0.4112, 0.5662, 0.5850]    # Method B Hybrid (337M)

x = np.arange(len(modes))
w = 0.36

fig, ax = plt.subplots(figsize=(4.1, 2.5), dpi=300)
b1 = ax.bar(x - w / 2, wer_a_full, w, label="Method A Full (14M)",
            color="#4C72B0", edgecolor="white", linewidth=0.4, zorder=3)
b2 = ax.bar(x + w / 2, wer_b_hyb, w, label="Method B Hybrid (337M)",
            color="#DD8452", edgecolor="white", linewidth=0.4, zorder=3)

for bars in (b1, b2):
    for r in bars:
        ax.annotate(f"{r.get_height():.3f}",
                    xy=(r.get_x() + r.get_width() / 2, r.get_height()),
                    xytext=(0, 2), textcoords="offset points",
                    ha="center", va="bottom", fontsize=7.2, color="#333333")

ax.set_ylabel("WER (extreme regime)", fontsize=9)
ax.set_xlabel("Text conditioning mode", fontsize=9)
ax.set_xticks(x)
ax.set_xticklabels(modes, fontsize=8.5)
ax.set_ylim(0, 0.70)
ax.tick_params(axis="y", labelsize=8)
ax.grid(axis="y", linestyle=":", linewidth=0.6, color="#BBBBBB", zorder=0)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(fontsize=8, frameon=False, loc="upper left")
fig.tight_layout(pad=0.4)
out_path = Path(__file__).resolve().parent / "fig_wer_extreme.png"
fig.savefig(out_path)
print(f"figure saved to {out_path}")
