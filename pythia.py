"""Compare BF16 residual bit-planes across six checkpoints of Pythia-410M."""

import csv
from pathlib import Path

import numpy as np
import torch
from matplotlib.colors import LogNorm
from matplotlib.figure import Figure
from transformers import GPTNeoXModel

from experiment import PLANES, RESULTS, capture, input_tokens, measure

REVISIONS = {
    0: "8bba10b3d3588a20deaaeacca9efc46a680ca91d",
    1000: "1091939841611a37efe2bdfdf2bfd4f7778b0b0c",
    32000: "e96fca70a425a39753c9f54a2cf74421606a33ac",
    64000: "37bf1f8c73edcdf706fa955c6fb4bf9927f88386",
    96000: "bddc539ba381d577ef15c336e8c295e258d5fa49",
    143000: "bba6a464f54bbf08fc174cfb351d9794d58af21d",
}


def source(revision):
    local = Path("models/pythia-410m") / revision
    return local if local.is_dir() else "EleutherAI/pythia-410m"


def checkpoint(step, tokens):
    revision = REVISIONS[step]
    model = GPTNeoXModel.from_pretrained(
        source(revision), revision=revision, dtype=torch.bfloat16, attn_implementation="eager"
    )
    residuals = capture(model, model.layers, tokens)
    if len(residuals) != 24:
        raise ValueError("Expected all 24 Pythia blocks")
    if step in (0, 1000):
        words = residuals[0].view(torch.uint16).numpy()
        print(f"Block 0 at step {step:,} has {np.count_nonzero(words & 0x4000):,} ones in E7.")
    return [measure(residual, 1024) for residual in residuals]


def plot(sizes):
    raw, compressed = sizes[..., 0], sizes[..., 1]
    fig = Figure(figsize=(18, 8))
    axes = fig.subplots(1, len(REVISIONS), sharey=True)
    fig.subplots_adjust(left=0.055, right=0.985, top=0.75, bottom=0.21, wspace=0.08)
    ink = "#122b46"
    fig.text(0.055, 0.93, "How Pythia-410M activation compression changes during training",
             fontsize=21, weight="bold", color=ink)
    fig.text(0.055, 0.877, "Same 2,048 tokens at every step   •   BF16 residual stream   •   Zstandard level 3",
             fontsize=13, color="#49627a")

    # A constant plane can exceed 10,000×. Only the colour scale saturates.
    norm = LogNorm(vmin=1, vmax=64, clip=True)
    for i, (step, ax) in enumerate(zip(REVISIONS, axes)):
        mesh = ax.pcolormesh(raw[i] / compressed[i], cmap="Blues", norm=norm,
                             edgecolors="#e3ebf1", linewidth=0.35)
        ax.set_ylim(24, 0)
        ax.set_xticks(np.arange(16) + 0.5, PLANES, rotation=90)
        ax.set_yticks(np.arange(24) + 0.5, range(24))
        ax.tick_params(length=0, pad=5, labelsize=10, colors=ink)
        ax.set_frame_on(False)
        savings = 1 - compressed[i].sum() / raw[i].sum()
        title = "Step 0 (untrained)" if step == 0 else f"Step {step:,}"
        ax.set_title(title, pad=47, fontsize=15, weight="bold", color=ink)
        ax.text(8, -1.7, f"{savings:.1%} saved overall", ha="center", fontsize=12, color=ink)
        for x, label in [(0.5, "S"), (5, "Exponent"), (12.5, "Mantissa")]:
            ax.text(x, -0.4, label, ha="center", fontsize=10, color=ink)
        for x in (1, 9):
            ax.axvline(x, color="white", linewidth=2.2)
    axes[0].set_ylabel("Transformer block", fontsize=13, labelpad=10, color=ink)
    bar = fig.colorbar(mesh, cax=fig.add_axes([0.055, 0.068, 0.52, 0.024]),
                       orientation="horizontal")
    bar.set_ticks([1, 2, 4, 8, 16, 32, 64],
                  labels=["1×", "2×", "4×", "8×", "16×", "32×", "≥64×"])
    bar.minorticks_off()
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, pad=5, labelsize=11, colors=ink)
    fig.text(0.055, 0.11, "Compression ratio per bit-plane (log scale)", fontsize=12, color=ink)
    fig.text(0.61, 0.095, "Darker cells mean greater compression. S is the sign bit.",
             fontsize=12, color=ink)
    fig.text(0.61, 0.055, "Overall savings count the bytes across all 24 blocks.",
             fontsize=12, color=ink)
    fig.savefig(RESULTS / "pythia_heatmap.png", dpi=180)


def main():
    # Keep the original tokenizer fixed when adding the untrained baseline.
    tokenizer_revision = REVISIONS[1000]
    tokens = input_tokens(source(tokenizer_revision), tokenizer_revision)
    sizes = []
    for step in REVISIONS:
        result = np.array(checkpoint(step, tokens))
        sizes.append(result)
        raw, compressed = result.sum(axis=(0, 1))
        print(f"Step {step:,} verified 384 planes, {compressed:,} bytes, "
              f"{100 * (1 - compressed / raw):.3f}% saved", flush=True)

    sizes = np.stack(sizes)
    RESULTS.mkdir(exist_ok=True)
    with (RESULTS / "pythia_ratios.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["step", "block", "bit", "plane", "uncompressed_bytes",
                         "compressed_bytes", "compression_ratio"])
        for step, layers in zip(REVISIONS, sizes):
            for block, row in enumerate(layers):
                for i, (raw, compressed) in enumerate(row):
                    writer.writerow([step, block, 15 - i, PLANES[i], raw, compressed, raw / compressed])

    plot(sizes)


if __name__ == "__main__":
    main()
