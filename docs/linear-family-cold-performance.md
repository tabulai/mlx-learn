# Cold and warm Lasso and ElasticNet fits on Apple M4 Max

Public patched fits on Apple M4 Max with 128 GB, stock scikit-learn 1.9.1, SciPy 1.18.1, and MLX 0.32.4. The candidate is `745f9a7078`. The previous build is `78603a2abf`.

| Estimator, 32,768 × 1,024 float64 | Cold sklearn | Cold previous | Cold candidate | Cold vs sklearn | Warm vs sklearn | Repeat cold vs sklearn |
|---|---:|---:|---:|---:|---:|---:|
| ElasticNet | 171.95 ms | 39.25 ms | 30.74 ms | 5.50× | 13.42× | 5.55× |
| Lasso | 165.27 ms | 40.19 ms | 30.70 ms | 5.37× | 12.09× | 5.23× |

Every timed dense fit used the precompiled Metal proximal solver. Across the main and repeat panels, ElasticNet reached 5× on all eight paired seeds and Lasso reached it on seven.

The new solver computes an accelerated proximal iteration from a diagonally preconditioned matrix-vector product. It keeps the packed design on the GPU for all iterations and synchronizes once for the coefficients. The returned coefficients must pass the dual-gap check on the original training data within half the requested tolerance. The Gram solver handles designs for which the bounded iteration budget is unsuitable.

## Import and patch setup

Targeted linear patching loads only the linear estimator family. LogisticRegression loads its MLX solver when the class is requested. The accelerated Lasso and ElasticNet fits use the native Metal runtime. Device opening starts inside eligible fits and overlaps host centering and validation.

| Estimator | Stock import | Previous import and patch | Candidate import and patch | Setup saved | Previous total vs stock | Candidate total vs stock |
|---|---:|---:|---:|---:|---:|---:|
| LinearRegression | 379.83 ms | 477.22 ms | 423.34 ms | 54.56 ms | 1.38× | 1.54× |
| Lasso | 380.92 ms | 478.06 ms | 419.13 ms | 56.89 ms | 0.92× | 1.04× |
| ElasticNet | 381.62 ms | 476.22 ms | 421.28 ms | 55.41 ms | 0.92× | 1.04× |

Setup starts after Python and NumPy have loaded. Total adds setup to the first fit. The total columns are geometric means of paired workload ratios.

## All workloads

| Estimator | Case | Shape | Dtype | Backend | Cold previous vs stock | Cold candidate vs stock | Warm previous vs stock | Warm candidate vs stock |
|---|---|---|---|---|---:|---:|---:|---:|
| LinearRegression | tall | 65,536 × 256 | float64 | cpu | 17.26× | 17.12× | 18.17× | 18.28× |
| LinearRegression | large | 65,536 × 512 | float32 | cpu | 10.06× | 10.07× | 10.34× | 10.25× |
| LinearRegression | lattice | 32,768 × 1,024 | float32 | Metal | 5.74× | 5.23× | 6.73× | 6.74× |
| LinearRegression | lattice-double | 65,536 × 512 | float64 | Metal | 10.87× | 9.48× | 13.49× | 13.79× |
| LinearRegression | near-rank | 16,384 × 128 | float64 | cpu | 5.85× | 5.79× | 8.68× | 8.73× |
| Lasso | compact | 1,024 × 32 | float64 | sklearn | 0.98× | 1.01× | 0.91× | 0.88× |
| Lasso | sparse-signal | 65,536 × 512 | float32 | cpu | 10.66× | 11.41× | 13.82× | 14.85× |
| Lasso | correlated | 65,536 × 512 | float32 | Metal | 3.53× | 2.76× | 5.51× | 5.91× |
| Lasso | dense | 32,768 × 1,024 | float64 | Metal | 4.15× | 5.37× | 7.52× | 12.09× |
| Lasso | wide | 2,048 × 8,192 | float64 | cpu | 12.14× | 13.11× | 17.93× | 20.68× |
| Lasso | weighted | 32,768 × 256 | float32 | cpu | 4.26× | 4.24× | 6.82× | 7.08× |
| ElasticNet | compact | 1,024 × 32 | float64 | sklearn | 0.94× | 0.98× | 0.89× | 0.90× |
| ElasticNet | sparse-signal | 65,536 × 512 | float32 | cpu | 10.66× | 11.31× | 13.96× | 15.80× |
| ElasticNet | correlated | 65,536 × 512 | float32 | Metal | 3.16× | 2.84× | 5.86× | 6.20× |
| ElasticNet | dense | 32,768 × 1,024 | float64 | Metal | 4.05× | 5.50× | 8.06× | 13.42× |
| ElasticNet | wide | 2,048 × 8,192 | float64 | cpu | 11.17× | 11.92× | 15.69× | 17.48× |
| ElasticNet | weighted | 32,768 × 256 | float32 | cpu | 4.34× | 4.26× | 6.64× | 6.50× |

On the correlated float32 workload, Lasso and ElasticNet were 0.75× and 0.86× as fast as the prior fit cold. Including setup, those ratios were 1.10× and 1.10×.

## Verification

- Full non-slow suite — 6165 passed, 9 skipped, 213 warnings in 126.14s (0:02:06).
- Python 3.10 parity — 369 passed, 12 skipped, 1321 warnings in 7.47s.
- Python 3.11 parity — 369 passed, 12 skipped, 7 warnings in 7.36s.
- Python 3.14 parity — 381 passed, 21 warnings in 6.22s.
- Installed wheel parity — 381 passed, 21 warnings in 7.53s.

The arm64 wheel was built from the source distribution. All 45 pipelines loaded with Metal configured to reject binary archive misses. The tests cover translated data, weighted fits, partial Metal tiles, rejected GPU proposals, targeted patch imports and legacy pickle resolution.

On a fresh dense fit of each estimator, the maximum relative coefficient difference from a tighter float64 scikit-learn reference was 7.9e-06. Both patched fits executed the native Metal solver without importing MLX.

## Benchmark protocol

Seeds 985610–985614 ran once per cold provider order, with three providers in fresh subprocesses. Each seed ratio divides the sum of both stock fit times by the sum of both candidate fit times. Warm runs used six timed fits per provider and seed, with balanced timing positions and preceding providers. The independent dense repeat used seeds 985941–985943. Dataset generation, estimator construction and scoring are outside the fit timer. Cold fit timings include Metal device and pipeline initialization. Every run compares predictions and objectives with stock, and LinearRegression checks rank.

Build and install the previous and current branches in separate source directories. Run from the current checkout.

```sh
export PYTHONPATH="$PWD/src"
python -m benchmarks.linear_family --previous-src "$PREVIOUS_SRC" --previous-penalized-src "$PREVIOUS_SRC" \
  --seed 985610 --rounds 5 --output main.json
python -m benchmarks.linear_family --previous-penalized-src "$PREVIOUS_SRC" --cases dense \
  --seed 985941 --rounds 3 --output repeat.json
```

[Raw paired timings and validation](../benchmarks/results/linear-family-cold-m4-max-2026-12-02.json.gz) · [Previous comparison](linear-family-performance.md)
