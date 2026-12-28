"""Run python compare.py to redraw the README chart from the three result CSVs."""

import csv

from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from experiment import RESULTS
from pythia import REVISIONS


def savings(filename):
    totals = {step: [0, 0] for step in REVISIONS}
    with (RESULTS / filename).open() as f:
        for row in csv.DictReader(f):
            counts = totals[int(row["step"])]
            counts[0] += int(row["uncompressed_bytes"])
            counts[1] += int(row["compressed_bytes"])
    if any(raw != 96 * 1024**2 for raw, _ in totals.values()):
        raise ValueError(f"Expected 96 MiB per checkpoint in {filename}")
    return [100 * (1 - compressed / raw) for raw, compressed in totals.values()]


def main():
    fig = Figure(figsize=(12.8, 8.0))
    ax = fig.add_axes([0.105, 0.185, 0.86, 0.57])
    ink = "#142b45"
    muted = "#465f75"
    fig.text(0.055, 0.923, "Lossless activation compression in Pythia-410M",
             fontsize=23, color=ink, weight="bold")
    fig.text(0.055, 0.869, "2,048 tokens   •   24 transformer blocks   •   96 MiB of BF16 activations   •   Zstandard level 3",
             fontsize=13, color=muted)

    x = range(len(REVISIONS))
    series = [
        ("Linear predictor", "pythia_linear.csv", "#4844bf", "^", 9),
        ("Delta encoding", "pythia_delta_ratios.csv", "#007868", "s", -10),
        ("Direct bit-planes", "pythia_ratios.csv", "#bc4b0c", "o", -10),
    ]
    for label, filename, color, marker, offset in series:
        y = savings(filename)
        ax.plot(x, y, color=color, label=label, marker=marker, linewidth=2.6,
                markersize=7.5, markeredgecolor="white", markeredgewidth=1.1)
        for i, value in enumerate(y):
            # Leave the steep descent after step 1,000 clear of its label.
            dx = -14 if filename == "pythia_ratios.csv" and i == 1 else 0
            ax.annotate(f"{value:.1f}%", (i, value), xytext=(dx, offset),
                        bbox=dict(facecolor="white", edgecolor="none", pad=0.5),
                        textcoords="offset points", ha="center", fontsize=11.5,
                        va="bottom" if offset > 0 else "top", color=color, weight="bold")

    ax.set_xlim(-0.23, len(REVISIONS) - 0.77)
    ax.set_ylim(10, 46.5)
    ax.set_xticks(x, [f"{step:,}" for step in REVISIONS])
    ax.set_yticks(range(10, 46, 5))
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.set_xlabel("Training step", fontsize=14, color=ink, labelpad=13, weight="bold")
    ax.set_ylabel("Storage saved", fontsize=14, color=ink, labelpad=10, weight="bold")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=10, labelsize=12, colors=muted)
    ax.grid(axis="y", linewidth=0.8, color="#dce4ec")
    ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.025), ncol=3,
              frameon=False, fontsize=13, labelcolor=ink, columnspacing=2.7)
    fig.text(0.535, 0.039, "Checkpoints are equally spaced. Savings exclude the shared predictor’s weights.",
             fontsize=11.5, ha="center", color=muted)
    fig.savefig(RESULTS / "pythia_comparison.png", dpi=180)


if __name__ == "__main__":
    main()
