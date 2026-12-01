# Dense Ridge on an M4 Max

This unreleased implementation fits dense, unconstrained Ridge models on Apple silicon.
It supports float32 and float64 inputs, multiple targets with shared or distinct
penalties, sample weights, and an unpenalized intercept.

The timings below describe the initial implementation at `ee58dac`. See the
[fused Ridge comparison](ridge-fusion-performance.md) for subsequent results
against this baseline and stock scikit-learn.

```python
from mlxlearn import patch_sklearn
patch_sklearn(["Ridge"])

from sklearn.linear_model import Ridge
model = Ridge(alpha=1.0).fit(X_train, y_train)
print(model.execution_backend_, getattr(model, "ridge_method_", "sklearn"))
```

The patched estimator can select scikit-learn for compact and near-square systems,
or for sparse inputs, positivity constraints and explicit unsupported solvers.
Use `from mlxlearn.linear_model import Ridge` for the directly imported estimator.
`mlxlearn.config_context(device="gpu")` requests Metal on supported fits.
Numerical fallback can still produce a CPU result. The fitted
`execution_backend_` attribute identifies the backend that produced the coefficients.

## Solver

For large dense designs, the solver works in the smaller of feature space and
sample space. Its matrix-free Metal kernel computes a normal-matrix product
without constructing the full Gram matrix. It reuses the GPU-resident design
for iterative refinement. For correlated single-output problems, a sample of
rows can supply a Nyström preconditioner. The sketch determines search directions.
Every accepted mixed-precision fit is checked in float64 against the full
weighted training data. Difficult systems can use a Metal Gram matrix or a
host factorization, including an SVD. Normal equations with several
target penalties reuse a factorization where possible. Small, well-conditioned
unweighted fits use a native CPU Cholesky solve.

## Benchmark protocol

Both providers run the public `Ridge.fit` with the same dense NumPy input,
dtype, target, penalty and weights. The baseline is the unpatched stock class
with its default solver and default thread settings. Predictions on 64 held-out
rows are checked after timing, using the last warm pair or each cold fit. The matrix includes weighted, correlated, square,
tall, wide and multi-target designs. The synthetic inputs use independent
Gaussian coordinates except in the correlated control. Four additional
workloads use real data. Several of these workload families informed solver selection and
tuning. The reported splits and random seeds are separate from that tuning pass.

- Diabetes and California Housing regress the original numerical targets.
  Diabetes uses scikit-learn's default, already scaled feature matrix.
- Housing RFF fits the same housing target using 4,096 random Fourier features.
  The standardization and feature map are fitted on the training split only.
- Fashion-MNIST inpainting predicts mean intensity in the central 8 × 8 patch
  from the other 720 pixels. Pixel intensities are scaled to [0, 1].

A warm round uses a fresh process and a new seed, shuffles the workloads,
warms both providers once on each case, then alternates their order for three
paired fits. Each fit starts with a new estimator. A cold fit is the first fit
in a separate process dedicated to that provider and workload. Neither fit
timer includes generating data, constructing the estimator or importing and
patching the library. The cold evidence also records provider import and patch
time separately. The OS and Metal disk caches are left in their usual state.
The reported speedup is the median of the per-seed median paired ratios,
stock time divided by patched time. Factors above one favor mlxlearn.

## Results

Apple M4 Max, 128 GB, macOS 26.6.2, Python 3.14.2, scikit-learn 1.9.1, NumPy 2.5.4, SciPy 1.18.1 and MLX 0.32.4. Each of the 23 workloads was run in both dtypes with seeds 67140–67144.

- **Warm fit.** 16 of 46 dtype/workload combinations reached a median of 5×. 14 exceeded 5× in all five seed rounds. The equally weighted geometric mean across the full panel was 3.25×.
- **Cold fit.** 9 of 46 dtype/workload combinations reached a median of 5×. 6 exceeded 5× in all five seed rounds. The equally weighted geometric mean across the full panel was 1.96×.

The automatic routing cutoff changed after the first panel to avoid initializing Metal on 128-feature host fits. Both affected workloads (tall and weighted) were rerun in both dtypes across all five seeds after this change. The archive preserves the original measurements too.

### Public fit speedups

| Workload | Training rows × features | Warm fit method | Warm f32 | Warm f64 | Cold f32 | Cold f64 |
|---|---:|---|---:|---:|---:|---:|
| diabetes | 350 × 10 | CPU Cholesky | 8.13× | 8.36× | 0.83× | 0.73× |
| housing | 16,384 × 8 | CPU Cholesky | 1.95× | 1.63× | 1.79× | 1.59× |
| housing-rff | 16,384 × 4,096 | Metal Nyström-CG | 4.60× | 8.23× | 2.61× | 5.28× |
| fashion-inpainting | 60,000 × 720 | Metal Gram | 1.83× | 1.89× | 0.68× | 0.92× |
| small | 256 × 16 | CPU Cholesky | 7.92× | 7.89× | 2.49× | 2.56× |
| mid | 8,192 × 64 | CPU Cholesky | 0.92× | 1.27× | 1.32× | 1.39× |
| tall | 256,000 × 128 | CPU Cholesky | 2.75× | 4.21× | 3.35× | 5.43× |
| large | 65,536 × 512 | Metal CG | 1.59× | 2.16× | 0.72× | 1.02× |
| highdim | 32,768 × 1,024 | Metal CG | 2.23× | 3.50× | 0.83× | 1.36× |
| tall2048 | 16,384 × 2,048 | Metal CG | 2.94× | 4.67× | 1.19× | 2.13× |
| tall4096 | 16,384 × 4,096 | Metal CG | 5.80× | 8.11× | 3.03× | 4.80× |
| tall8192 | 32,768 × 8,192 | Metal CG | 8.29× | 14.18× | 7.10× | 11.53× |
| wide | 512 × 4,096 | stock | 0.99× | 0.99× | 0.88× | 0.96× |
| wide8192 | 2,048 × 8,192 | Metal CG | 2.21× | 3.23× | 0.78× | 1.61× |
| wide16384 | 4,096 × 16,384 | Metal CG | 4.96× | 9.64× | 3.04× | 5.81× |
| wide32768 | 8,192 × 32,768 | Metal CG | 7.47× | 18.10× | 6.04× | 14.71× |
| square | 2,048 × 2,048 | stock | 1.00× | 1.01× | 0.96× | 0.97× |
| weighted | 32,768 × 128, 8 targets | CPU Cholesky | 2.02× | 3.59× | 1.76× | 3.10× |
| correlated | 8,192 × 512 | stock | 1.01× | 1.00× | 0.92× | 0.92× |
| shared | 4,096 × 1,024, 32 targets | stock | 1.00× | 1.00× | 0.97× | 0.93× |
| penalties | 4,096 × 1,024, 32 targets | Metal Gram | 3.32× | 5.08× | 1.49× | 2.37× |
| penalties64 | 8,192 × 2,048, 64 targets | Metal Gram | 6.88× | 10.51× | 5.05× | 7.61× |
| penalties-wide | 1,024 × 4,096, 32 targets | Metal Gram | 2.99× | 5.61× | 1.39× | 2.53× |

### Absolute fit times

Medians in milliseconds. Each cell gives mlxlearn / stock scikit-learn.

| Workload | Warm f32 | Warm f64 | Cold f32 | Cold f64 |
|---|---:|---:|---:|---:|
| diabetes | 0.027 / 0.226 | 0.027 / 0.222 | 0.641 / 0.518 | 0.608 / 0.467 |
| tall | 9.33 / 23.9 | 9.81 / 42.0 | 9.29 / 31.4 | 11.1 / 56.1 |
| highdim | 16.6 / 40.6 | 28.1 / 89.5 | 54.9 / 45.4 | 74.1 / 101 |
| tall4096 | 46.2 / 268 | 76.4 / 588 | 90.1 / 273 | 129 / 618 |
| tall8192 | 178 / 1,560 | 282 / 4,077 | 230 / 1,591 | 354 / 4,061 |
| wide32768 | 180 / 1,426 | 219 / 3,838 | 247 / 1,506 | 303 / 4,368 |
| penalties64 | 128 / 878 | 154 / 1,625 | 178 / 907 | 214 / 1,633 |
| housing-rff | 60.1 / 265 | 74.6 / 629 | 113 / 306 | 126 / 696 |
| fashion-inpainting | 23.2 / 42.5 | 41.0 / 78.0 | 73.2 / 50.1 | 93.9 / 88.5 |

Provider setup took a median 476 ms for importing and patching mlxlearn and 403 ms for importing stock Ridge, starting with NumPy loaded. Including this one-off cost and the first fit, the speedups at 32,768 × 8,192 were 2.91× in float32 and 5.39× in float64. At 256 × 16 the corresponding ratios were 0.85× and 0.86×. This distinction matters for one-shot command-line jobs.

### Accuracy and evidence

The maximum relative L2 prediction difference from same-dtype stock across all checked workload and seed pairs was 0.00072 for float32 and 1.2e-11 for float64. Independent tests compare coefficients and held-out predictions with float64 augmented least squares or an analytic solution. They cover nearly collinear and rank-deficient designs, translated data, zero-weight outliers, extreme target scales and tiny positive penalties. The performance ratios describe this machine and these input families.

On a separate float32 check (seed 67140), we solved the full augmented least-squares problem with double-precision column-pivoted QR. Held-out relative prediction errors on Fashion-MNIST were 4.64 × 10⁻⁸ for mlxlearn and 6.66 × 10⁻⁴ for stock. On Housing RFF these were 6.56 × 10⁻⁸ and 3.34 × 10⁻⁶. [QR reference script](../benchmarks/ridge_reference.py)

[Benchmark harness](../benchmarks/ridge_speed.py) · [Raw timings, routes and prediction differences](../benchmarks/results/ridge-m4-max-2026-12-01.json.gz)

## Reproduce

Build the native extension in an environment with the project dependencies and run the default panel from the repository root.

```sh
python -m pip install -e .
python -m benchmarks.ridge_speed --rounds 5 --pairs 3 --seed 67140 --output warm.json
python -m benchmarks.ridge_speed --cold --rounds 5 --seed 67140 --output cold.json
```

For the three opt-in cases, populate the sklearn California Housing cache and set `RIDGE_FASHION_NPY` to the 70,000 × 784 uint8 Fashion-MNIST images in OpenML order. The following preparation can be done before running either mode.

```python
import numpy as np
from sklearn.datasets import fetch_california_housing, fetch_openml
fetch_california_housing()
fashion = fetch_openml(data_id=40996, as_frame=False).data
np.save("fashion-pixels.npy", np.asarray(fashion, dtype=np.uint8))
```

```sh
RIDGE_FASHION_NPY=fashion-pixels.npy python -m benchmarks.ridge_speed --cases housing housing-rff fashion-inpainting --rounds 5 --pairs 3 --seed 67140 --output real-warm.json
RIDGE_FASHION_NPY=fashion-pixels.npy python -m benchmarks.ridge_speed --cases housing housing-rff fashion-inpainting --cold --rounds 5 --seed 67140 --output real-cold.json
```
