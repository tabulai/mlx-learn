"""Compare both float32 public estimators with double-precision augmented QR."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import linalg

from .ridge_speed import OPTIONAL_CASES, classes, inputs


def check(key, seed):
    x, y, q, _, penalty = inputs(OPTIONAL_CASES[key], "float32", seed)
    # The oracle solves [Xc; sqrt(alpha) I] b = [yc; 0] in least squares
    # using column-pivoted QR. It never forms X.T @ X.
    n, d = x.shape
    design = np.zeros((n + d, d), order="F")
    xmean = x.mean(axis=0, dtype=np.float64)
    np.subtract(x, xmean, out=design[:n])
    np.fill_diagonal(design[n:], np.sqrt(penalty))
    ymean = y.mean(dtype=np.float64)
    target = np.zeros(n + d)
    np.subtract(y, ymean, out=target[:n], dtype=np.float64)
    coef, _, rank, _ = linalg.lstsq(design, target, lapack_driver="gelsy",
                                    overwrite_a=True, overwrite_b=True, check_finite=False)
    if rank != d:
        raise RuntimeError(f"Unexpected rank {rank} in positive-penalty augmented system")
    expected = (q.astype(np.float64) - xmean) @ coef + ymean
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
    parser.add_argument("--case", required=True, choices=["housing-rff", "fashion-inpainting"])
    parser.add_argument("--seed", type=int, default=67140)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = {"case": args.case, "dtype": "float32", "seed": args.seed, **check(args.case, args.seed)}
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(result)


if __name__ == "__main__":
    main()
