"""Plot the synthetic model evaluation and paired reader changes."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_auc_score, roc_curve


def save_figure(y_dev, p_oof, y_ext, p_ext, readers, path):
    """Save a three-panel PNG. Calibration uses five equal-frequency bins per site."""
    blue, orange = "#146799", "#B84B18"
    ink, muted = "#182D3A", "#445966"
    style = {
        "font.size": 11, "font.family": "DejaVu Sans", "text.color": ink,
        "axes.labelcolor": ink, "axes.edgecolor": "#9AAAB2",
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.color": muted, "ytick.color": muted, "legend.frameon": False,
    }
    with plt.rc_context(style):
        fig, axes = plt.subplots(1, 3, figsize=(13, 5.3), facecolor="white")
        fig.subplots_adjust(left=.066, right=.98, bottom=.23, top=.78, wspace=.39)
        roc, cal, changes = axes
        fig.text(.066, .925, "CT radiomics validation", weight="bold", fontsize=17)
        fig.text(.98, .928, "Synthetic data", ha="right", color=muted, fontsize=13)
        titles = ("A   Discrimination", "B   Calibration", "C   Reader decisions")
        for ax, title in zip(axes, titles):
            ax.set_title(title, loc="left", weight="bold", pad=13, fontsize=13)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#DFE6EA", linewidth=.75)
            ax.tick_params(length=0, pad=6)
        for ax in (roc, cal):
            ticks = np.linspace(0, 1, 6)
            ax.set(xlim=(0, 1), ylim=(0, 1), xticks=ticks, yticks=ticks)
            ax.plot([0, 1], [0, 1], "--", color="#8C9AA2", linewidth=1.2)
        roc.set(xlabel="False positive rate", ylabel="True positive rate")
        cal.set(xlabel="Mean predicted probability", ylabel="Observed proportion")

        cohorts = [
            ("Nested out-of-fold", y_dev, p_oof, blue, "o"),
            ("Held-out site", y_ext, p_ext, orange, "s"),
        ]
        for name, truth, scores, color, marker in cohorts:
            fpr, tpr, _ = roc_curve(truth, scores)
            auc = roc_auc_score(truth, scores)
            roc.plot(fpr, tpr, color=color, linewidth=2,
                     label=f"{name}  (n = {len(truth)}, AUC = {auc:.3f})")
            observed, predicted = calibration_curve(
                truth, scores, n_bins=5, strategy="quantile"
            )
            cal.plot(predicted, observed, color=color, linewidth=2,
                     marker=marker, markersize=7, markeredgecolor="white")
        fig.legend(*roc.get_legend_handles_labels(), loc="center",
                   bbox_to_anchor=(.35, .062), ncol=2, fontsize=10.5,
                   handlelength=1.7, handletextpad=.5, columnspacing=1.4)

        positions = np.arange(len(readers))
        for key, offset, color in [("corrected", -.19, blue), ("reversed", .19, orange)]:
            counts = [row[key] for row in readers.values()]
            bars = changes.bar(positions + offset, counts, width=.34,
                               color=color, label=key.capitalize())
            changes.bar_label(bars, padding=4, fontsize=11, weight="bold")
        changes.set(ylabel="Cases", xticks=positions, xticklabels=list(readers))
        changes.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        changes.set_ylim(0, max(1, changes.dataLim.ymax * 1.2))
        changes.margins(x=.12)
        changes.legend(loc="center", bbox_to_anchor=(.5, -.305), ncol=2,
                       fontsize=10.5, handlelength=1, handletextpad=.5)
        fig.savefig(path, dpi=180)
        plt.close(fig)
