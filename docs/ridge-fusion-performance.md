# Fused Ridge fits on Apple M4 Max

The [follow-up benchmark](ridge-precompiled-performance.md) measures precompiled Metal pipelines against this implementation on the same M4 Max.

This comparison measures complete public Ridge fits for the fused implementation, the previous implementation at `ee58dac5d5`, and stock scikit-learn 1.9.1. The original fused panel used `59510f1af5`. The reruns used `cb024399b7`. All three providers received identical inputs, penalties and sample weights on an Apple M4 Max with 128 GB of unified memory. The runtime was macOS 26.6.2, Python 3.14.2, NumPy 2.5.4, SciPy 1.18.1 and MLX 0.32.4.

On the final warm measurements of the 64-target problem, Ridge was 21.3× as fast as stock in float32 and 30.1× in float64. The full-panel results below use the last complete repeat for each rerun workload. The load sampler recorded busy CPython 3.13 workers in 24 of 37 samples taken during the final three reruns.

- **Warm fits.** The equal-weight geometric mean across 46 workload/dtype combinations was 1.34× over the previous implementation and 4.34× over stock. 31 combinations reached at least 1.10× over the previous implementation. The fused implementation reached 5× over stock on 25 combinations. The previous implementation reached that threshold on 17 combinations in the same run.
- **Cold fits.** The equal-weight geometric mean across 46 workload/dtype combinations was 1.10× over the previous implementation and 2.20× over stock. 16 combinations reached at least 1.10× over the previous implementation. The fused implementation reached 5× over stock on 9 combinations. The previous implementation reached that threshold on 10 combinations in the same run.

The lowest warm speedup against stock was 0.99× for correlated in float64.
The lowest cold speedup against stock was 0.64× for highdim in float32.

## System load and sensitivity

A separate pool of CPU-bound CPython 3.13 processes started around 10:24 local time, after the original warm and forward cold panels finished. The first reruns of the three penalty workloads and part of the first reversed cold run overlapped with the pool, which ended around 10:40. We repeated those three panels after the pool ended. Monitoring began during the first reversed run. Across 79 samples from 10:31:22 to 10:57:29, the sampler observed 0–13 CPython 3.13 processes using at least half of one CPU each. Total CPU use across matching processes ranged from 0% to 1,280% of one CPU.

The archive maps every timing panel to its local start and finish times and includes the individual load readings. The original cold panel used only the forward order and is sensitive to which MLX process reached the GPU first. Reruns changed code, timing order or system load. The measurements quantify the combined effect.

| Measured subset | Local start–finish | Load samples | Samples with busy workers | Busy worker range |
|---|---|---:|---:|---:|
| First reversed cold run | 10:30:28–10:42:41 | 34 | 24 | 0–13 |
| Final warm penalty rerun | 10:45:24–10:46:46 | 5 | 0 | 0 |
| Final forward cold penalty rerun | 10:46:46–10:47:55 | 3 | 0 | 0 |
| Final reversed cold run | 10:47:55–10:57:46 | 29 | 24 | 0–3 |

| Timing panel, 46 workload/dtype combinations | Fused vs previous, geometric mean | Fused vs stock, geometric mean | Previous ≥5× stock | Fused ≥5× stock |
|---|---:|---:|---:|---:|
| Original warm | 1.35× | 4.34× | 17/46 | 25/46 |
| Original cold, forward order only (unbalanced) | 1.10× | 2.24× | 9/46 | 8/46 |
| First rerun, warm | 1.35× | 4.27× | 16/46 | 25/46 |
| First rerun, cold with both orders | 1.10× | 2.13× | 10/46 | 9/46 |
| Final rerun, warm | 1.34× | 4.34× | 17/46 | 25/46 |
| Final rerun, cold with both orders | 1.10× | 2.20× | 10/46 | 9/46 |

Warm fit times on the 8,192 × 2,048 design with 64 distinct target penalties show how sensitive the stock comparison was to the run. Each time is a five-seed median in milliseconds. Speedups use paired ratios within each seed.

| Warm panel | Dtype | Fused (ms) | Previous (ms) | Stock (ms) | Fused vs previous | Fused vs stock |
|---|---|---:|---:|---:|---:|---:|
| Original, before the external pool | float32 | 40.94 | 117.33 | 866.41 | 2.78× | 21.49× |
| Original, before the external pool | float64 | 51.25 | 149.02 | 1,590.09 | 2.83× | 30.86× |
| First rerun, pool active | float32 | 62.07 | 244.05 | 1,532.25 | 3.61× | 24.70× |
| First rerun, pool active | float64 | 79.13 | 315.70 | 2,633.40 | 3.93× | 33.55× |
| Final rerun | float32 | 40.88 | 110.25 | 862.37 | 2.68× | 21.34× |
| Final rerun | float64 | 52.87 | 155.64 | 1,592.11 | 2.71× | 30.07× |

## What changed

- For a single target, one Metal pass prepares the centered, weighted design, the right-hand side and the diagonal used by conjugate gradients. On wide inputs that pass writes directly into the transposed layout needed by the next kernel. A vectorized kernel reuses each design row for both halves of the normal-matrix product.
- For multiple target penalties, a single Gram matrix stays on the GPU. Each target uses its own penalty and step size. A fused Metal kernel computes the shifted CG update and preconditions each target. Refinement can reuse the matrix, and the original-data coefficient check determines whether to accept the result.
- Large host checks process multiple target columns in cache-sized panels. Narrow CPU fits form weighted sums, Gram matrices and cross-products in one pass, with guards for nonfinite values, translation and cancellation. The solver also sizes correction passes from the measured residual. On very tall double-precision fits, an actual subset of rows can establish the curvature needed to certify an answer.

Automatic dispatch used stock scikit-learn throughout on `wide`, `square`, `correlated`, `shared`. Those rows include the cost of dispatch. Narrow and weighted workloads in this panel ran on the CPU. If a Metal candidate fails the original-data coefficient check, the solver can refine it, solve with the Gram matrix, or recompute in double precision on the host. The three workloads with distinct target penalties exercised the shifted Metal kernel.

## Measurement

Each provider used an isolated Python process. The harness checked the actual imported package directory for both mlxlearn versions. Stock used its ordinary `Ridge` constructor, solver and thread settings. Input construction, estimator construction and prediction were outside the fit timer. Inputs are NumPy arrays and the timer stops after host coefficients are available.

Five seeds (841210–841214) were used for every case and dtype. In each warm round there was a fresh worker per provider, one warmup per case and three measured fits, each with a new estimator. Timing order rotated within a round. Each cold observation used a fresh worker for every provider and case after importing and patching. The fit timer excludes interpreter and NumPy startup and provider import/patch setup. The archive records cold provider setup separately. Metal and OS disk caches were left in their usual state.

For warm speedups, we take the median of the three paired ratios within each seed, then the median over five seeds. For cold speedups, we ran each case and seed twice, reversing both the worker creation order and the load/fit order. For each seed we divide the sum of the two baseline times by the sum of the two candidate times. The table reports the median of those five ratios. This gives each MLX implementation one turn as the earlier GPU user in every seed pair. A ratio above 1 favors the fused implementation. The 5× counts compare each implementation to the same stock fits.

The final source added guards for finite inputs that can overflow Metal moment calculations. For `penalties`, `penalties-wide` and `penalties64`, every original warm and forward cold row, including its paired stock and previous measurements, was replaced by the second rerun on `cb024399b7`. Forward cold reruns used exactly the original creation and fit orders. For the other 20 workloads we retained the original warm and forward cold rows. All 23 reversed cold workloads came from the second reversed run on the final source. Selection used the same last completed rerun for every seed and dtype, irrespective of timing. The archive retains all eight raw panels.

The shapes below give training rows, features and target columns. Shared penalties use α = 1. The three penalties workloads use one distinct α per target, geometrically spaced from 0.05 to 50. Several workload shapes informed kernel design and routing. Predictions on 64 held-out rows were checked after each cold fit and after the final warm repeat of each seed and workload. [Workload families and real-data splits](ridge-performance.md#benchmark-protocol)

On `wide8192` (2,048 × 8,192 × 1, float32, seed 841210), the forward order was stock → fused → previous. The fused and previous fits took 149.8 and 42.8 ms. In the reversed order, previous → fused → stock, they took 32.1 and 73.4 ms. For that seed the individual speedups over the previous version were 0.29× and 2.29×. Combining the two orders gives 0.64×.

## Warm results

| Workload | Rows × features × targets | Fused path (f32 / f64 if different) | vs previous f32 | vs previous f64 | vs stock f32 | vs stock f64 |
|---|---:|---|---:|---:|---:|---:|
| diabetes | 350 × 10 × 1 | CPU Cholesky | 1.03× | 0.94× | 7.13× | 6.56× |
| small | 256 × 16 × 1 | CPU Cholesky | 1.01× | 1.00× | 6.79× | 6.94× |
| mid | 8,192 × 64 × 1 | CPU Cholesky | 2.19× | 2.06× | 1.95× | 2.76× |
| tall | 256,000 × 128 × 1 | CPU Cholesky | 1.40× | 1.44× | 3.50× | 6.03× |
| large | 65,536 × 512 × 1 | Metal Gram / Metal CG | 1.01× | 1.60× | 1.51× | 4.00× |
| highdim | 32,768 × 1,024 × 1 | Metal CG | 1.30× | 1.68× | 2.49× | 5.40× |
| wide | 512 × 4,096 × 1 | stock | 1.00× | 0.99× | 0.99× | 0.99× |
| tall2048 | 16,384 × 2,048 × 1 | Metal CG | 1.33× | 1.51× | 4.11× | 6.68× |
| tall4096 | 16,384 × 4,096 × 1 | Metal CG | 1.11× | 1.19× | 6.23× | 8.73× |
| tall8192 | 32,768 × 8,192 × 1 | Metal CG | 1.24× | 1.29× | 9.96× | 18.33× |
| wide32768 | 8,192 × 32,768 × 1 | Metal CG | 1.40× | 1.24× | 10.18× | 19.99× |
| wide8192 | 2,048 × 8,192 × 1 | Metal CG | 1.69× | 1.56× | 3.79× | 6.12× |
| wide16384 | 4,096 × 16,384 × 1 | Metal CG | 1.18× | 1.13× | 5.61× | 9.92× |
| square | 2,048 × 2,048 × 1 | stock | 1.00× | 1.00× | 1.02× | 1.00× |
| weighted | 32,768 × 128 × 8 | CPU Cholesky | 1.60× | 1.65× | 3.47× | 6.17× |
| correlated | 8,192 × 512 × 1 | stock | 0.99× | 1.02× | 0.99× | 0.99× |
| shared | 4,096 × 1,024 × 32 | stock | 1.02× | 1.00× | 1.00× | 0.99× |
| penalties | 4,096 × 1,024 × 32 | Metal shifted CG | 2.53× | 2.24× | 8.31× | 11.57× |
| penalties64 | 8,192 × 2,048 × 64 | Metal shifted CG | 2.68× | 2.71× | 21.34× | 30.07× |
| penalties-wide | 1,024 × 4,096 × 32 | Metal shifted CG | 2.40× | 1.70× | 7.14× | 9.72× |
| fashion-inpainting | 60,000 × 720 × 1 | Metal Gram | 1.12× | 1.08× | 2.12× | 2.25× |
| housing | 16,384 × 8 × 1 | CPU Cholesky | 1.23× | 1.31× | 2.68× | 2.46× |
| housing-rff | 16,384 × 4,096 × 1 | Metal Nyström CG | 1.13× | 0.97× | 5.70× | 8.70× |

## Cold results

| Workload | Rows × features × targets | Fused path (f32 / f64 if different) | vs previous f32 | vs previous f64 | vs stock f32 | vs stock f64 |
|---|---:|---|---:|---:|---:|---:|
| diabetes | 350 × 10 × 1 | CPU Cholesky | 1.00× | 0.95× | 0.78× | 0.74× |
| small | 256 × 16 × 1 | CPU Cholesky | 0.88× | 0.96× | 1.79× | 2.15× |
| mid | 8,192 × 64 × 1 | CPU Cholesky | 1.11× | 1.17× | 1.31× | 1.57× |
| tall | 256,000 × 128 × 1 | CPU Cholesky | 1.12× | 1.23× | 3.52× | 6.37× |
| large | 65,536 × 512 × 1 | Metal Gram / Metal CG | 0.92× | 1.35× | 0.79× | 1.52× |
| highdim | 32,768 × 1,024 × 1 | Metal CG | 0.70× | 0.90× | 0.64× | 1.46× |
| wide | 512 × 4,096 × 1 | stock | 0.99× | 0.99× | 0.89× | 0.93× |
| tall2048 | 16,384 × 2,048 × 1 | Metal CG | 1.05× | 0.88× | 1.35× | 1.82× |
| tall4096 | 16,384 × 4,096 × 1 | Metal CG | 1.01× | 0.94× | 3.37× | 5.46× |
| tall8192 | 32,768 × 8,192 × 1 | Metal CG | 1.04× | 1.28× | 7.13× | 16.03× |
| wide32768 | 8,192 × 32,768 × 1 | Metal CG | 1.20× | 1.17× | 7.31× | 16.69× |
| wide8192 | 2,048 × 8,192 × 1 | Metal CG | 0.94× | 0.93× | 0.67× | 1.24× |
| wide16384 | 4,096 × 16,384 × 1 | Metal CG | 1.06× | 0.88× | 3.21× | 5.46× |
| square | 2,048 × 2,048 × 1 | stock | 1.01× | 1.02× | 0.99× | 0.98× |
| weighted | 32,768 × 128 × 8 | CPU Cholesky | 1.65× | 1.62× | 2.83× | 4.68× |
| correlated | 8,192 × 512 × 1 | stock | 1.00× | 1.00× | 0.92× | 0.94× |
| shared | 4,096 × 1,024 × 32 | stock | 1.00× | 1.00× | 0.95× | 0.99× |
| penalties | 4,096 × 1,024 × 32 | Metal shifted CG | 1.44× | 1.46× | 2.36× | 4.05× |
| penalties64 | 8,192 × 2,048 × 64 | Metal shifted CG | 2.20× | 2.35× | 12.11× | 18.98× |
| penalties-wide | 1,024 × 4,096 × 32 | Metal shifted CG | 1.42× | 1.28× | 2.13× | 3.60× |
| fashion-inpainting | 60,000 × 720 × 1 | Metal Gram | 1.05× | 1.05× | 0.90× | 1.25× |
| housing | 16,384 × 8 × 1 | CPU Cholesky | 1.05× | 1.04× | 1.81× | 1.56× |
| housing-rff | 16,384 × 4,096 × 1 | Metal Nyström CG | 0.90× | 0.87× | 2.78× | 4.58× |

## Fit time examples

Warm medians in milliseconds. Speedups above use paired ratios, so dividing the separately reported medians can give a slightly different value.

| Workload | Rows × features × targets | Dtype | Fused | Previous | Stock |
|---|---:|---|---:|---:|---:|
| mid | 8,192 × 64 × 1 | float32 | 0.33 | 0.73 | 0.67 |
| mid | 8,192 × 64 × 1 | float64 | 0.33 | 0.77 | 0.94 |
| tall | 256,000 × 128 × 1 | float32 | 6.42 | 8.97 | 22.56 |
| tall | 256,000 × 128 × 1 | float64 | 6.66 | 9.57 | 40.15 |
| tall8192 | 32,768 × 8,192 × 1 | float32 | 149.34 | 190.28 | 1,488.68 |
| tall8192 | 32,768 × 8,192 × 1 | float64 | 222.01 | 286.11 | 3,903.10 |
| wide32768 | 8,192 × 32,768 × 1 | float32 | 135.95 | 200.61 | 1,366.93 |
| wide32768 | 8,192 × 32,768 × 1 | float64 | 188.85 | 235.26 | 3,718.22 |
| penalties64 | 8,192 × 2,048 × 64 | float32 | 40.88 | 110.25 | 862.37 |
| penalties64 | 8,192 × 2,048 × 64 | float64 | 52.87 | 155.64 | 1,592.11 |
| fashion-inpainting | 60,000 × 720 × 1 | float32 | 20.47 | 23.09 | 42.24 |
| fashion-inpainting | 60,000 × 720 × 1 | float64 | 32.75 | 33.96 | 73.98 |
| housing-rff | 16,384 × 4,096 × 1 | float32 | 49.21 | 55.63 | 268.38 |
| housing-rff | 16,384 × 4,096 × 1 | float64 | 71.89 | 65.46 | 618.87 |

In a separate profile, we synchronized Metal after each stage of the first fit. On 2,048 × 8,192 float32 and 16,384 × 2,048 float64 inputs, the first measured fused packing pass took 72–76 ms. Later fresh processes using those same shapes took 18–26 ms. Disabling loop unrolling did not reduce the first-use cost consistently. The profile is archived separately from the end-to-end fit timings.

## First fit including provider setup

These examples add each worker’s separately measured provider setup time to its first fit. Provider setup covers the scikit-learn Ridge import and, for mlxlearn, importing and applying the Ridge patch. Python startup, the benchmark and NumPy imports, data preparation and estimator construction remain outside this interval. For each seed the displayed time is the mean of its forward and reversed observation. Times and paired ratios are then summarized by their five-seed medians.

| Workload | Rows × features × targets | Dtype | Fused setup + fit (ms) | Previous setup + fit (ms) | Stock setup + fit (ms) | Fused vs stock, fit only | Fused vs stock, setup + fit |
|---|---:|---|---:|---:|---:|---:|---:|
| small | 256 × 16 × 1 | float32 | 446.10 | 447.53 | 380.61 | 1.79× | 0.85× |
| small | 256 × 16 × 1 | float64 | 445.20 | 447.35 | 378.85 | 2.15× | 0.85× |
| tall8192 | 32,768 × 8,192 × 1 | float32 | 658.18 | 666.34 | 1,954.43 | 7.13× | 2.90× |
| tall8192 | 32,768 × 8,192 × 1 | float64 | 706.36 | 783.25 | 4,587.78 | 16.03× | 6.48× |
| penalties64 | 8,192 × 2,048 × 64 | float32 | 514.28 | 601.79 | 1,247.32 | 12.11× | 2.41× |
| penalties64 | 8,192 × 2,048 × 64 | float64 | 531.56 | 642.13 | 1,970.42 | 18.98× | 3.69× |

## Accuracy

The local correctness suite passed 6,101 tests with nine skips. All 97 focused Ridge tests passed on each of scikit-learn 1.7.2, 1.8.0 and 1.9.1 with physical Metal available. A separate smoke test fitted weighted multi-target Ridge from the built wheel on CPU and Metal. Both sets of coefficients agreed with independent double-precision solves to a relative error below 3 × 10⁻¹⁴.

- In float32, the largest held-out relative L2 prediction differences across the panel were 0.000645 against same-dtype stock and 1.07e-06 against the previous branch.
- In float64, the largest held-out relative L2 prediction differences across the panel were 1.64e-11 against same-dtype stock and 1.9e-11 against the previous branch.

A separate double-precision oracle used the SVD of the full centered design for the 64-target workload and column-pivoted QR of the augmented design for the real-data cases. All four comparisons used the final source at `cb024399b7` and seed 841210.

| Case | Rows × features × targets | Dtype | Fused relative prediction error | Stock relative prediction error |
|---|---:|---|---:|---:|
| fashion-inpainting | 60,000 × 720 × 1 | float32 | 5.42e-08 | 0.000645 |
| housing-rff | 16,384 × 4,096 × 1 | float32 | 6.37e-08 | 3.45e-06 |
| penalties64 | 8,192 × 2,048 × 64 | float32 | 1.03e-06 | 3.32e-06 |
| penalties64 | 8,192 × 2,048 × 64 | float64 | 1.31e-14 | 1.13e-14 |

[Raw timings, fit methods and prediction checks](../benchmarks/results/ridge-fusion-m4-max-2026-12-01.json.gz) · [Comparison harness](../benchmarks/ridge_compare.py) · [Accuracy reference](../benchmarks/ridge_reference.py)

## Reproduce

Use the same Python and dependency environment for both versions. Build the optional native extensions in both source trees. Pass the baseline source directory or unpacked wheel to the harness. In the implementation worktree, the following Bash or Zsh commands run all 23 workloads after preparing the optional datasets. [Real-data setup](ridge-performance.md#reproduce)

```bash
cases=(
  diabetes small mid tall large highdim wide tall2048
  tall4096 tall8192 wide32768 wide8192 wide16384 square weighted correlated
  shared penalties penalties64 penalties-wide housing housing-rff fashion-inpainting
)
python -m benchmarks.ridge_compare --previous-src /path/to/baseline/src --cases "${cases[@]}" --rounds 5 --pairs 3 --seed 841210 --output warm.json
python -m benchmarks.ridge_compare --previous-src /path/to/baseline/src --cases "${cases[@]}" --rounds 5 --cold --seed 841210 --output cold.json
python -m benchmarks.ridge_compare --previous-src /path/to/baseline/src --cases "${cases[@]}" --rounds 5 --cold --seed 841210 --cold-order-from cold.json --reverse-order --output cold-reverse.json
```

These commands compare a single implementation with stock and the previous version. The published comparison also preserves the original and first reruns as a sensitivity check. To reproduce its source selection, take the original warm and forward cold measurements on the original fused commit, rerun the three distinct-penalty workloads on the final commit in warm and replayed forward cold order, and use the final commit for every reversed cold measurement.
