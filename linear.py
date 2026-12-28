"""Measure lossless compression with a shared linear predictor.

Run python linear.py to reproduce results/pythia_linear.csv. Fit on the second
2,048 tokens and evaluate on the first 2,048. Both sides share the fitted
parameters, so only block 0 and the compressed prediction errors count.
"""

import csv

import numpy as np
import torch
from transformers import GPTNeoXModel

from delta import measure_layers
from experiment import RESULTS, capture, input_tokens
from pythia import REVISIONS, source


def fit(layers):
    """Fit one ridge regression per block and channel, centered on the delta baseline."""
    params = {}
    older = None
    x = layers[0].double().numpy().reshape(-1, 1024)
    for block, layer in enumerate(layers[1:], 1):
        y = layer.double().numpy().reshape(-1, 1024)
        u = x - x.mean(0)
        change = y - x
        v = change - change.mean(0)
        xx = (u * u).sum(0)
        xy = (u * v).sum(0)
        penalty = 0.001 * xx + 1e-12

        # Solve the one- or two-input normal equations across all 1,024 channels.
        if older is None:
            a = 1 + xy / (xx + penalty)
            coeff = [a, y.mean(0) - a * x.mean(0)]
        else:
            w = older - older.mean(0)
            cross = (u * w).sum(0)
            ww = (w * w).sum(0) + penalty
            wy = (w * v).sum(0)
            det = (xx + penalty) * ww - cross * cross
            a = 1 + (ww * xy - cross * wy) / det
            b = ((xx + penalty) * wy - cross * xy) / det
            coeff = [a, b, y.mean(0) - a * x.mean(0) - b * older.mean(0)]
        params[block] = np.stack(coeff).astype(np.float32)
        older, x = x, y
    return params


def as_float(words):
    return torch.from_numpy(words).view(torch.bfloat16).float().numpy().reshape(-1, 1024)


def checkpoint(step, train, test):
    rev = REVISIONS[step]
    model = GPTNeoXModel.from_pretrained(
        source(rev), revision=rev, dtype=torch.bfloat16, attn_implementation="eager"
    )
    params = fit(capture(model, model.layers, train))

    def predict(block, previous, older):
        coeff = params[block]
        guess = coeff[0] * as_float(previous)
        if older is not None:
            guess += coeff[1] * as_float(older)
        guess += coeff[-1]
        return torch.from_numpy(guess).bfloat16().view(torch.uint16).numpy().ravel()

    layers = capture(model, model.layers, test)
    return measure_layers(step, layers, predict), params


def main():
    rev = REVISIONS[1000]
    test, train = input_tokens(source(rev), rev, length=4096).split(2048, dim=1)
    rows = []
    for step in REVISIONS:
        sizes, params = checkpoint(step, train, test)
        print(f"Step {step:,} verified 24 blocks, {sizes.sum():,} bytes", flush=True)
        for block, size in enumerate(sizes.sum(axis=1)):
            overhead = params[block].nbytes if block else 0
            rows.append([step, block, 2048 * 1024 * 2, size, overhead])
    RESULTS.mkdir(exist_ok=True)
    with (RESULTS / "pythia_linear.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["step", "block", "uncompressed_bytes", "compressed_bytes",
                         "excluded_predictor_bytes"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
