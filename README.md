# Activation compression in GPT-2 and Pythia

As GPT-2 reads text, each layer produces numbers called **activations**. Can we store those numbers in less space and still recover every bit exactly?

[GPT-2 heatmap](#how-to-read-the-heatmap) · [Pythia steps 0–143,000](#how-compression-changes-during-training) · [Delta encoding](#delta-encoding) · [Reproduce](#reproduce)

## Start with the signs

Imagine one layer produces eight numbers. Write `0` for each positive number and `1` for each negative number.

```text
Numbers    +2  -5  +3  -8  -1  +4  -6  +9
Sign bits   0   1   0   1   1   0   1   0
```

Collecting the same bit from every number gives us a **bit-plane**. Here, the sign plane is `01011010`. That's what the first column of the heatmap measures.

### Why does the order matter?

Both strings below have eight zeros and eight ones.

```text
A   0101010101010101
B   0110100111000101
```

You can describe A as “repeat `01` eight times.” B has no equally obvious shortcut. Over millions of bits, a compressor like Zstandard can save space by finding repeated patterns, even when zeros and ones are equally common.

## What are the other 15 bits?

We store each number in a 16-bit format called **BF16**. One bit holds the sign, eight hold the **exponent** (scale), and seven hold the **mantissa** (detail within that scale).

Think of the exponent as a way to move between sizes. In decimal, raising the exponent by one multiplies the number by ten. BF16 uses powers of two, so each step doubles the number.

| Exponent | Powers of ten | Powers of two |
| --- | --- | --- |
| 0 | 1.5 × 10⁰ = 1.5 | 1.5 × 2⁰ = 1.5 |
| 1 | 1.5 × 10¹ = 15 | 1.5 × 2¹ = 3 |
| 2 | 1.5 × 10² = 150 | 1.5 × 2² = 6 |

BF16 adds 127 to the exponent before storing it. That’s why exponent 0 appears as `01111111` (127 in binary). Watch which group of bits changes from one row to the next.

```text
Value    Sign    Exponent    Mantissa
 +1.0      0     01111111    0000000
 +1.5      0     01111111    1000000
 +3.0      0     10000000    1000000
 -3.0      1     10000000    1000000
```

Going from 1.0 to 1.5 changes the mantissa. Doubling 1.5 to 3 changes the exponent. Flipping +3 to −3 changes only the sign.

Read **down** any one bit position to get a plane. For example, the first exponent bit reads `0011`. We call that column **E7**.

## How to read the heatmap

Each row is one GPT-2 layer, starting at block 0. Each column is one bit position. We compressed each plane separately across 1,572,864 numbers per layer.

![Compression ratios for all 16 BF16 bit-planes across 12 GPT-2 blocks. The largest ratios cluster in the upper exponent bits of the first few blocks.](results/heatmap.png)

Look at the first two cells in the top row.

- **S (1.05×)** — Compressing the signs saved about 5% of their space. From block 2 onward, the signs showed no savings.
- **E7 (2.91×)** — The first exponent plane shrank from 196,608 to 67,667 bytes. That's about 66% less space for this one bit-plane.
- **A dot (·)** means compression saved no space. By block 7, every exponent column in that row has a dot.

Darker blue means more compression. Each ratio is **original bytes ÷ compressed bytes**, so 2× means half the space. The colour scale is logarithmic. The [CSV](results/compression_ratios.csv) gives exact byte counts and unrounded ratios for all 192 cells.

## How compression changes during training

We gave six snapshots of [Pythia-410M](https://huggingface.co/EleutherAI/pythia-410m) exactly the same 2,048 tokens. [Step 0](https://huggingface.co/EleutherAI/pythia-410m/tree/step0) is the model before its first training update. Each snapshot produced **96 MiB** of BF16 activations across 24 blocks. How much of that space could we save without losing a single bit?

![Six heatmaps of Pythia-410M. Exponent bits compress well before training and at step 1,000. Savings drop at step 32,000, especially in later blocks, and then partly recover.](https://raw.githubusercontent.com/shayansadeghieh/activation-compression/7ad2a33404ba4c50cff7d7310907f2ac75698538/results/pythia_heatmap.png)

**The untrained model compressed best on this passage.** Reading left to right, savings fell from 35.8% before training to 31.8% at step 1,000 and 14.9% at step 32,000. They then rose at each sampled checkpoint, reaching 26.2% in the final model. These measurements cover one training run and one passage.

| Training step | Compressed size | Saved overall | Blocks 0–7 | Blocks 8–15 | Blocks 16–23 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 61.66 MiB | 35.8% | 35.8% | 35.6% | 35.9% |
| 1,000 | 65.51 MiB | 31.8% | 31.8% | 31.7% | 31.7% |
| 32,000 | 81.74 MiB | 14.9% | 24.8% | 16.0% | 3.8% |
| 64,000 | 78.30 MiB | 18.4% | 27.2% | 21.3% | 6.8% |
| 96,000 | 73.75 MiB | 23.2% | 30.1% | 28.0% | 11.4% |
| 143,000 | 70.84 MiB | 26.2% | 30.9% | 31.0% | 16.7% |

**Read top to bottom to follow the layers.** At step 1,000, the first and last eight blocks saved about the same amount. At step 32,000, the first eight still saved 24.8%, while the last eight saved just 3.8%. That gap narrowed but remained visible at the final checkpoint.

**Watch the sign column in the first two panels.** Before training, Zstandard saved 45.4% of the space used by the signs alone. At step 1,000 it saved just 4.6%. That single bit accounted for about 64% of the increase in compressed size between those two checkpoints.

**The exponent bits account for most of the later recovery.** From step 32,000 to 143,000, the compressed data shrank by 11.43 million bytes. The eight exponent planes accounted for 11.30 million of those bytes, about 99% of the reduction.

For a concrete example, look at **E7 in block 0**. At both step 0 and step 1,000, every one of its 2,097,152 bits was zero. Imagine writing “repeat zero 2,097,152 times.” Zstandard stored that entire plane in just **26 bytes**, down from 262,144. The other 15 bits of each number could still vary.

All six panels share a logarithmic colour scale. Ratios of 64× and above share the darkest shade. The [Pythia CSV](results/pythia_ratios.csv) retains all 2,304 ratios. Each percentage in the table uses the total bytes saved divided by the original bytes for the indicated blocks, including any planes that grew.

## Delta encoding

What if we store only what changed since the previous block? For each token and hidden dimension, we start with the value from block 0. To recover block 1, we apply the first change. We then use that recovered value to decode block 2, and so on.

![Six Pythia delta heatmaps. Dark bands run down the high bits of the encoded differences. Savings rise from 26.2% to 33.5% at the final checkpoint.](results/pythia_delta_heatmap.png)

**Start at step 32,000.** Storing each block independently saved 14.9% of the original space. Storing changes saved 35.1%, the largest improvement among the six checkpoints. At the final checkpoint, the compressed size fell from 70.84 to 63.82 MiB.

**How to read the columns.** Row 0 uses the original BF16 bits. For rows 1–23, bit 15 tells us whether the sign flipped. Bits 14–0 record the change in the remaining 15 bits, read as an integer. We wrap that difference to 15 bits and use zigzag encoding, so small changes like 0, −1 and +1 become 0, 1 and 2. Their upper bits are all zero, which makes those planes easy to compress.

Darker blue means a higher compression ratio for that plane. The two percentages above each panel compare total space saved across all 24 blocks, including block 0. We verified exact recovery of all 144 block outputs. [See all 2,304 measurements](results/pythia_delta_ratios.csv).

## GPT-2 method

1. Start at “Alice was beginning” in [the NLTK Gutenberg edition](https://github.com/nltk/nltk_data/blob/5f09e470fe339e1a119dd174ca284129a3c7a5bb/packages/corpora/gutenberg.zip) of Lewis Carroll’s *Alice’s Adventures in Wonderland*. Keep the first 2,048 GPT-2 tokens without adding special tokens.
2. Run [GPT-2 Small](https://huggingface.co/openai-community/gpt2/tree/607a30d783dfa663caf39e06633721c8d4cfcd7e) in BF16 on Apple Silicon using PyTorch MPS. Each consecutive 1,024-token segment gets a separate forward pass with positions starting at zero and no key/value cache.
3. Capture each block’s output with a forward hook, including block 11 before final layer normalization. Copy the BF16 tensors to CPU and concatenate the two segments in text order.
4. View the 2,048 × 768 values per block as unsigned 16-bit words. Read each plane in token order, with hidden dimension varying fastest. Pack eight bits per byte, first bit most significant. Compress each plane independently with Zstandard level 3, including frame overhead in the compressed size.
5. Decompress and unpack all 16 planes, rebuild the words, and compare every bit with the original. The script stops on any mismatch and writes no raw activations.

Columns run from bit 15 to bit 0. S is the sign, E7–E0 the exponent, and M6–M0 the stored mantissa. Blocks are numbered from zero.

## Reproduce

Run from the repository root on an Apple Silicon Mac with BF16 support on MPS. The published run used macOS 14.3 and Python 3.12.8.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python experiment.py
```

The script downloads the pinned text archive and uses the pinned Hugging Face checkpoint unless a local copy exists in `models/gpt2/`. It writes `results/heatmap.png` and `results/compression_ratios.csv`. The published run passed bit-for-bit reconstruction for all 12 blocks.

### Pythia checkpoints

Run `python pythia.py` in the same environment. The script loads one checkpoint at a time from the six pinned Hugging Face revisions, using `models/pythia-410m/<revision>/` if available locally. It writes `results/pythia_heatmap.png` and `results/pythia_ratios.csv`.

Pythia uses its own tokenizer. We tokenize the same book opening once with the step 1,000 tokenizer and reuse those IDs across all six checkpoints. Each run uses two independent 1,024-token passes and captures 1,024 values per token after each block, before final normalization. The BF16 transfer, packing, Zstandard level and reconstruction check are identical to the GPT-2 experiment. All 144 block outputs reconstructed exactly. A repeat run of step 0 matched all 384 measurements, and the five previously measured checkpoints reproduced their original CSV rows byte for byte.

Run `python delta.py` for the delta heatmap. It uses the same checkpoints and inputs, reads the comparison sizes from `results/pythia_ratios.csv`, and writes `results/pythia_delta_heatmap.png` and `results/pythia_delta_ratios.csv`.

[MIT license](LICENSE)
