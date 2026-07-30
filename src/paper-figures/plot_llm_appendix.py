import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# aligned_pairs_high test set, corpus-level (see rescore_llm_on_high.py)
systems = ["Raw OCR", "Gemini\nFlash-Lite", "Claude\nHaiku 4.5", "Claude\nSonnet 4.6", "ByT5\n(best)"]
cer = [0.210, 0.216, 0.210, 0.206, 0.199]
wer = [0.424, 0.413, 0.419, 0.398, 0.412]
colors = ["#888888", "#d1662a", "#e0a458", "#2c6fbb", "#3a9d5d"]

fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
for ax, vals, title, base in [(axes[0], cer, "CER (lower is better)", 0.210),
                              (axes[1], wer, "WER (lower is better)", 0.424)]:
    bars = ax.bar(range(len(systems)), vals, color=colors, width=0.62)
    ax.axhline(base, ls="--", lw=1, color="#888888")
    for i, v in enumerate(vals):
        ax.text(i, v + 0.004, f"{v:.3f}", ha="center", fontsize=8.5)
    ax.set_xticks(range(len(systems)))
    ax.set_xticklabels(systems, fontsize=8.5)
    ax.set_title(title, fontsize=11)
    ax.set_ylim(0, max(vals) * 1.16)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("error rate")
fig.suptitle("OCR post-correction on aligned_pairs_high test set (5,978 lines, corpus-level)",
             fontsize=11, y=1.02)
fig.tight_layout()
fig.savefig("llm_comparison_appendix.png", dpi=150, bbox_inches="tight")
fig.savefig("llm_comparison_appendix.pdf", bbox_inches="tight")
print("saved llm_comparison_appendix.png / .pdf")
