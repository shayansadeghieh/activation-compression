import csv
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import torch
import zstandard as zstd
from matplotlib.colors import LogNorm
from matplotlib.figure import Figure
from transformers import AutoTokenizer, GPT2Model

REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
CORPUS = (
    "https://raw.githubusercontent.com/nltk/nltk_data/"
    "5f09e470fe339e1a119dd174ca284129a3c7a5bb/packages/corpora/gutenberg.zip"
)
PLANES = ["S"] + [f"E{i}" for i in range(7, -1, -1)] + [f"M{i}" for i in range(6, -1, -1)]
RESULTS = Path("results")


def input_tokens(source, revision, length=2048):
    tokenizer = AutoTokenizer.from_pretrained(source, revision=revision)
    with urlopen(CORPUS, timeout=60) as response, ZipFile(BytesIO(response.read())) as archive:
        text = archive.read("gutenberg/carroll-alice.txt").decode("ascii")
    text = text[text.index("Alice was beginning"):]
    return tokenizer(
        text, add_special_tokens=False, truncation=True, max_length=length, return_tensors="pt"
    ).input_ids


@torch.inference_mode()
def capture(model, blocks, tokens):
    if not torch.backends.mps.is_available():
        raise RuntimeError("This experiment requires Apple Silicon with MPS and BF16 support.")
    if tokens.shape != (1, 2048):
        raise ValueError("Expected exactly 2,048 tokens")
    model.to("mps").eval()
    outputs = {block: [] for block in blocks}

    # Capture the final block before the model applies its last layer norm.
    def save(block, inputs, output):
        residual = output[0]
        if residual.dtype != torch.bfloat16 or residual.device.type != "mps":
            raise RuntimeError("Expected BF16 residuals on MPS")
        outputs[block].append(residual.cpu())

    hooks = [block.register_forward_hook(save) for block in blocks]
    try:
        for batch in tokens.split(1024, dim=1):
            model(batch.to("mps"), use_cache=False)
    finally:
        for hook in hooks:
            hook.remove()
    return [torch.cat(parts) for parts in outputs.values()]


def measure(residual, width):
    if residual.shape != (2, 1024, width) or not torch.isfinite(residual).all():
        raise ValueError("Invalid residual stream")
    # Reinterpret the BF16 storage without a numerical conversion.
    words = residual.contiguous().view(torch.uint16).numpy().ravel()
    restored = np.zeros_like(words)
    compressor = zstd.ZstdCompressor(level=3)
    decoder = zstd.ZstdDecompressor()
    sizes = []
    for bit in range(15, -1, -1):
        packed = np.packbits((words >> bit) & 1, bitorder="big").tobytes()
        frame = compressor.compress(packed)
        sizes.append((len(packed), len(frame)))
        decoded = np.frombuffer(decoder.decompress(frame), dtype=np.uint8)
        bits = np.unpackbits(decoded, bitorder="big")
        restored |= bits.astype(np.uint16) << bit
    if not np.array_equal(words, restored):
        raise ValueError("BF16 reconstruction failed")
    return sizes


def plot(ratios):
    fig = Figure(figsize=(12, 8.3))
    ax = fig.add_axes([0.09, 0.19, 0.88, 0.60])
    ink = "#122b46"
    fig.text(0.09, 0.934, "Lossless compression of GPT-2 activations",
             fontsize=21, weight="bold", color=ink)
    fig.text(0.09, 0.89, "BF16 residual stream   •   2,048 tokens   •   Zstandard level 3",
             fontsize=12, color="#49627a")
    norm = LogNorm(vmin=min(1, ratios.min()), vmax=max(3, ratios.max()))
    mesh = ax.pcolormesh(ratios, cmap="Blues", norm=norm, edgecolors="white", linewidth=1)
    ax.invert_yaxis()
    ax.set_xticks(np.arange(16) + 0.5, PLANES)
    ax.xaxis.tick_top()
    ax.set_yticks(np.arange(12) + 0.5, range(12))
    ax.set_ylabel("Transformer block", fontsize=12, labelpad=12, color=ink)
    ax.tick_params(length=0, pad=7, labelsize=11, colors=ink)
    ax.set_frame_on(False)
    for x, label in [(0.5, "Sign"), (5, "Exponent"), (12.5, "Mantissa")]:
        ax.text(x, -1.21, label, ha="center", fontsize=12, weight="bold", color=ink)
    for x in (1, 9):
        ax.axvline(x, color="white", linewidth=5)
    for (row, col), value in np.ndenumerate(ratios):
        ax.text(col + 0.5, row + 0.5, f"{value:.2f}" if value > 1 else "·",
                ha="center", va="center", fontsize=10 if value > 1 else 16,
                color="white" if norm(value) > 0.58 else ink)

    bar = fig.colorbar(mesh, cax=fig.add_axes([0.09, 0.077, 0.88, 0.023]),
                       orientation="horizontal")
    ticks = [1, 1.1, 1.25, 1.5, 2, 2.5, 3]
    bar.set_ticks(ticks, labels=[f"{v}×" for v in ticks])
    bar.minorticks_off()
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, pad=6, colors=ink)
    fig.text(0.09, 0.12, "Compression ratio (log scale)", fontsize=11, color=ink)
    fig.text(0.97, 0.12, "·  No size reduction", ha="right", fontsize=11, color=ink)
    fig.savefig(RESULTS / "heatmap.png", dpi=180)


def main():
    source = "models/gpt2" if Path("models/gpt2").is_dir() else "gpt2"
    tokens = input_tokens(source, REVISION)
    model = GPT2Model.from_pretrained(
        source, revision=REVISION, dtype=torch.bfloat16, attn_implementation="eager"
    )
    sizes = [measure(residual, 768) for residual in capture(model, model.h, tokens)]
    if len(sizes) != 12:
        raise ValueError("Expected all 12 transformer blocks")
    RESULTS.mkdir(exist_ok=True)
    ratios = np.empty((12, 16))
    with (RESULTS / "compression_ratios.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["block", "bit", "plane", "uncompressed_bytes", "compressed_bytes",
                         "compression_ratio"])
        for block, row in enumerate(sizes):
            for i, (raw, compressed) in enumerate(row):
                ratios[block, i] = raw / compressed
                writer.writerow([block, 15 - i, PLANES[i], raw, compressed, ratios[block, i]])
    print("Verified bit-for-bit reconstruction of all 12 blocks (192 planes).")
    plot(ratios)


if __name__ == "__main__":
    main()
