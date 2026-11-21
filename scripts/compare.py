#!/usr/bin/env python3
"""Compare two images pixel by pixel (used to validate the Rust port)."""
import argparse
import sys

import numpy as np
from PIL import Image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("a")
    parser.add_argument("b")
    parser.add_argument("--max-report", type=int, default=10)
    args = parser.parse_args()

    a = np.asarray(Image.open(args.a)).astype(np.int32)
    b = np.asarray(Image.open(args.b)).astype(np.int32)
    if a.shape != b.shape:
        print(f"shape mismatch: {a.shape} vs {b.shape}")
        sys.exit(1)

    diff = np.abs(a - b)
    total = diff.size
    changed = int((diff > 0).sum())
    # PSNR over the full dynamic range of the sample type
    peak = 255.0 if a.max(initial=0) <= 255 and b.max(initial=0) <= 255 else 65535.0
    mse = float((diff.astype(np.float64) ** 2).mean())
    psnr = float("inf") if mse == 0.0 else 10.0 * np.log10(peak * peak / mse)

    print(f"shape       : {a.shape}")
    print(f"max abs diff: {diff.max()}")
    print(f"mean abs    : {diff.mean():.6f}")
    print(f"changed     : {changed}/{total} ({100.0 * changed / total:.4f}%)")
    print(f"PSNR        : {psnr:.2f} dB")
    if changed:
        idx = np.argwhere(diff > 0)
        print(f"first diffs : {idx[: args.max_report].tolist()}")
        sys.exit(2 if diff.max() > 0 else 0)


if __name__ == "__main__":
    main()
