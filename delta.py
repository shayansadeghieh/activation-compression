"""Lossless inter-layer delta coding for Pythia-410M residual activations."""

import csv

import numpy as np
import torch
import zstandard as zstd
from matplotlib.colors import LogNorm
from matplotlib.figure import Figure
from transformers import GPTNeoXModel

from experiment import PLANES, RESULTS, capture, input_tokens
from pythia import REVISIONS, source

SIGN = 0x8000
MAG = 0x7FFF


def encode(words, previous):
    # Fold signed differences between 15-bit magnitude codes into 0, 1, 2, ...
    diff = (words & MAG).astype(np.int32) - (previous & MAG)
    diff = ((diff + 16384) & MAG) - 16384
    zigzag = ((diff << 1) ^ (diff >> 31)).astype(np.uint16)
    return ((words ^ previous) & SIGN) | zigzag


def decode(codes, previous):
    z = (codes & MAG).astype(np.int32)
    diff = (z >> 1) ^ -(z & 1)
    magnitude = ((previous & MAG) + diff) & MAG
    return ((codes ^ previous) & SIGN) | magnitude.astype(np.uint16)


def checkpoint(step, tokens):
    rev = REVISIONS[step]
    model = GPTNeoXModel.from_pretrained(
        source(rev), revision=rev, dtype=torch.bfloat16, attn_implementation="eager"
    )
    return measure_layers(step, capture(model, model.layers, tokens))


def measure_layers(step, layers, predict=None):
    """Predict using only decoded history. Delta encoding copies the preceding block."""
    if len(layers) != 24:
        raise ValueError("Expected 24 Pythia blocks")

    compressor = zstd.ZstdCompressor(level=3)
    decoder = zstd.ZstdDecompressor()
    previous = older = None
    sizes = np.empty((24, 16), dtype=np.int64)
    for block, layer in enumerate(layers):
        if layer.shape != (2, 1024, 1024) or not torch.isfinite(layer).all():
            raise ValueError("Invalid residual stream")
        words = layer.contiguous().view(torch.uint16).numpy().ravel()
        guess = previous
        if block and predict is not None:
            guess = predict(block, previous, older)
        codes = words if block == 0 else encode(words, guess)
        restored = np.zeros_like(words)
        for i, bit in enumerate(range(15, -1, -1)):
            packed = np.packbits((codes >> bit) & 1, bitorder="big")
            frame = compressor.compress(packed.tobytes())
            sizes[block, i] = len(frame)
            unpacked = np.frombuffer(decoder.decompress(frame), dtype=np.uint8)
            restored |= np.unpackbits(unpacked, bitorder="big").astype(np.uint16) << bit
        # The decoder carries only its own reconstruction into the next block.
        older, previous = previous, restored if block == 0 else decode(restored, guess)
        if not np.array_equal(previous, words):
            raise ValueError(f"Reconstruction failed at step {step}, block {block}")
    return sizes


def measure_all():
    rev = REVISIONS[1000]
    tokens = input_tokens(source(rev), rev)
    raw = 2048 * 1024 // 8
    rows = []
    for step in REVISIONS:
        sizes = checkpoint(step, tokens)
        print(f"Step {step:,} verified all 24 blocks, {sizes.sum():,} bytes", flush=True)
        for block, row in enumerate(sizes):
            for i, size in enumerate(row):
                bit = 15 - i
                plane = PLANES[i] if block == 0 else ("flip" if bit == 15 else f"D{bit}")
                rows.append([step, block, bit, plane, raw, size, raw / size])

    RESULTS.mkdir(exist_ok=True)
    with (RESULTS / "pythia_delta_ratios.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["step", "block", "bit", "plane", "uncompressed_bytes",
                         "compressed_bytes", "compression_ratio"])
        writer.writerows(rows)


def plot():
    with (RESULTS / "pythia_delta_ratios.csv").open() as f:
        sizes = np.array([[int(r["uncompressed_bytes"]), int(r["compressed_bytes"])]
                          for r in csv.DictReader(f)]).reshape(len(REVISIONS), 24, 16, 2)
    raw, compressed = sizes[..., 0], sizes[..., 1]
    direct = dict.fromkeys(REVISIONS, 0)
    with (RESULTS / "pythia_ratios.csv").open() as f:
        for row in csv.DictReader(f):
            direct[int(row["step"])] += int(row["compressed_bytes"])
    fig = Figure(figsize=(18, 8.6))
    axes = fig.subplots(1, len(REVISIONS), sharey=True)
    fig.subplots_adjust(left=0.064, right=0.984, top=0.735, bottom=0.205, wspace=0.10)
    ink = "#122b46"
    fig.text(0.064, 0.926, "Delta encoding across Pythia-410M checkpoints",
             fontsize=23, weight="bold", color=ink)
    fig.text(0.064, 0.874, "Each block stores changes from the previous block.  "
             "Block 0 stores the original BF16 values.", fontsize=14, color="#385772")
    norm = LogNorm(vmin=1, vmax=64, clip=True)
    for i, (step, ax) in enumerate(zip(REVISIONS, axes)):
        mesh = ax.pcolormesh(raw[i] / compressed[i], cmap="Blues", norm=norm,
                             edgecolors="#e3ebf1", linewidth=0.35)
        ax.set_ylim(24, 0)
        ax.set_xticks(np.arange(16) + 0.5, range(15, -1, -1), rotation=90)
        ax.set_yticks(np.arange(24) + 0.5, range(24))
        ax.tick_params(length=0, pad=5, labelsize=10, colors=ink)
        ax.set_frame_on(False)
        title = "Step 0 (untrained)" if step == 0 else f"Step {step:,}"
        ax.set_title(title, pad=52, fontsize=15, weight="bold", color=ink)
        saving = 1 - compressed[i].sum() / raw[i].sum()
        ax.text(8, -2.02, f"{saving:.1%} saved with deltas", ha="center", fontsize=13, color=ink)
        ax.text(8, -0.55, f"{1 - direct[step] / raw[i].sum():.1%} without deltas",
                ha="center", fontsize=11, color="#49627a")
        ax.axhline(1, linewidth=2.4, color="white")
        ax.axvline(1, linewidth=2.0, color="white")
    fig.text(0.524, 0.143, "Bit position", ha="center", fontsize=12, color=ink)
    axes[0].set_ylabel("Transformer block", fontsize=13, labelpad=12, color=ink)
    bar = fig.colorbar(mesh, cax=fig.add_axes([0.064, 0.077, 0.48, 0.024]),
                       orientation="horizontal")
    bar.set_ticks([1, 2, 4, 8, 16, 32, 64],
                  labels=["1×", "2×", "4×", "8×", "16×", "32×", "≥64×"])
    bar.minorticks_off()
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, pad=5, labelsize=11, colors=ink)
    fig.text(0.064, 0.122, "Compression ratio per bit-plane (log scale)", fontsize=12, color=ink)
    fig.text(0.58, 0.121, "Blocks 1–23    •    Bit 15 records a sign change.", fontsize=12, color=ink)
    fig.text(0.58, 0.083, "Bits 14–0 encode the change in the BF16 magnitude code.",
             fontsize=12, color=ink)
    fig.text(0.58, 0.041, "2,048 tokens    •    Zstandard level 3    •    Savings include block 0",
             fontsize=11, color="#49627a")
    fig.savefig(RESULTS / "pythia_delta_heatmap.png", dpi=180)


if __name__ == "__main__":
    measure_all()
    plot()
