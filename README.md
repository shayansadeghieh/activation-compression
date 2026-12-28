# GPT-2 activation compression

As GPT-2 reads text, each layer produces numbers called **activations**. Can we store those numbers in less space and still recover every bit exactly?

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

## Method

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

[MIT license](LICENSE)
