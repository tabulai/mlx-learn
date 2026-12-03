"""Compare public Ridge fits with independent double-precision SVD or augmented QR."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import linalg

from .ridge_speed import CASES, OPTIONAL_CASES, classes, inputs


def reference_coefficients(x, y, penalty, xmean, ymean):
    n, d = x.shape
    if np.ndim(penalty) > 0:
        # One SVD of the centered design solves each target's own ridge
        # objective without squaring the condition number in a Gram matrix.
        u, singular, vt = linalg.svd(x - xmean, full_matrices=False, check_finite=False)
        gains = singular[:, None] / (singular[:, None]**2 + penalty)
        return (vt.T @ (gains * (u.T @ (y - ymean)))).T
    design = np.zeros((n + d, d), order="F")
    np.subtract(x, xmean, out=design[:n])
    np.fill_diagonal(design[n:], np.sqrt(penalty))
    target = np.zeros(n + d)
    np.subtract(y, ymean, out=target[:n], dtype=np.float64)
    coef, _, rank, _ = linalg.lstsq(design, target, lapack_driver="gelsy",
                                    overwrite_a=True, overwrite_b=True, check_finite=False)
    if rank != d:
        raise RuntimeError(f"Unexpected rank {rank} in positive-penalty augmented system")
    return coef


def check(key, seed, dtype="float32"):
    x, y, q, _, penalty = inputs((CASES | OPTIONAL_CASES)[key], dtype, seed)
    xmean = x.mean(axis=0, dtype=np.float64)
    ymean = y.mean(axis=0, dtype=np.float64)
    coef = reference_coefficients(x, y, penalty, xmean, ymean)
    expected = (q.astype(np.float64) - xmean) @ coef.T + ymean
    from mlxlearn import unpatch_sklearn

    providers = classes("both")
    if providers["stock"] is providers["candidate"]:
        raise RuntimeError("Run the reference comparison in a process with stock sklearn initially unpatched")
    try:
        result = {}
        for name, provider in providers.items():
            model = provider(alpha=penalty).fit(x, y)
            result[name] = {
                "relative_coefficient_error": float(linalg.norm(model.coef_ - coef) / linalg.norm(coef)),
                "relative_prediction_error": float(linalg.norm(model.predict(q) - expected) / linalg.norm(expected)),
            }
        return result
    finally:
        unpatch_sklearn(["Ridge"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, choices=["housing-rff", "fashion-inpainting", "penalties64"])
    parser.add_argument("--dtype", choices=["float32", "float64"], default="float32")
    parser.add_argument("--seed", type=int, default=67140)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = {"case": args.case, "dtype": args.dtype, "seed": args.seed, **check(args.case, args.seed, args.dtype)}
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(result)


if __name__ == "__main__":
    main()
