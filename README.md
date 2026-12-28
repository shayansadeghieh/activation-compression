# GPT-2 activation compression

How much can Zstandard shrink each bit-plane of GPT-2 Small’s BF16 residual stream? On this passage, the largest reduction came from the most significant exponent bit in block 0. It compressed from 196,608 to 67,667 bytes (**2.91×**). By block 7, none of the exponent planes shrank. The middle five mantissa planes (M5–M1) showed no reduction in any block.

![Compression ratios for all 16 BF16 bit-planes across 12 GPT-2 blocks. The largest ratios cluster in the upper exponent bits of the first few blocks.](results/heatmap.png)

Each cell shows **packed bytes ÷ compressed bytes**. A ratio of 2× means the compressed plane occupies half the space. Colour uses a logarithmic scale. A dot marks a ratio at or below 1×. The [CSV](results/compression_ratios.csv) includes both byte counts and unrounded ratios for all 192 cells.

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
