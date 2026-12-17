# RandomForest and ExtraTrees on full MNIST, published 0.1.11 wheel

The mlx-learn 0.1.11 wheel from PyPI fit 100 unlimited-depth trees on full
MNIST **12.60×** faster than all-core scikit-learn for `RandomForestClassifier`
and **10.22×** faster for `ExtraTreesClassifier`. These are the figures in the
0.1.11 release announcement and infographic
(`launch-video/release-0.1.11/`).

The benchmark ran in a clean virtual environment, not in a source checkout.
Before timing, [`paired_mnist.py`](../../experiments/forest-mnist-pypi-0.1.11-2026-12-14/paired_mnist.py)
asserted that `mlxlearn` and its native forest modules were loaded from the
venv and that the installed wheel was downloaded from `files.pythonhosted.org`.

| | |
|---|---|
| Wheel | `mlx_learn-0.1.11-cp313-cp313-macosx_11_0_arm64.whl`, sha256 `a0feff14e232fd432c1ff8c74672b0f305811f335c017f6486f1e2038859cf03` |
| Machine | Apple M4 Max, 16 CPU cores, 128 GiB, macOS 26.6.2 |
| Python | 3.13.3 (python.org build) |
| Packages | MLX 0.32.2, NumPy 2.5.2, SciPy 1.18.1, scikit-learn 1.9.0 |
| Data | `mnist_784`, 60,000 × 784 training images, 10,000 test images, float32 |
| Forests | 100 trees, `max_depth=None`, `random_state=42`, `n_jobs=-1`; RandomForest with `bootstrap=True`, ExtraTrees with `bootstrap=False` |
| mlx-learn device | `device="auto"` |

## Fit times

Each classifier ran two warm-up pairs, then 24 timed pairs. The two libraries
swapped order in each successive pair. The timer covered `fit` only. Each
speedup divides the median scikit-learn time by the median mlx-learn time.
Times are milliseconds.

| Classifier | scikit-learn | mlx-learn | Speedup | Median pair ratio | Pairs at 10× or more | Pair ratio range | mlx-learn route |
|---|---:|---:|---:|---:|---:|---:|---|
| RandomForestClassifier | 2,325.18 | 184.53 | **12.60×** | 12.64× | 24 of 24 | 11.51–14.25× | `metal-forest-hist` |
| ExtraTreesClassifier | 1,335.51 | 130.63 | **10.22×** | 10.34× | 19 of 24 | 7.85–11.54× | `metal-forest-random` |

Every timed fit took the Metal route listed. The lowest ExtraTrees ratio,
7.85× in pair 19, came from the slowest mlx-learn fit of the run (180.4 ms).
scikit-learn's ExtraTrees fits varied more than mlx-learn's, from 1,243.6 to
1,863.4 ms.

## Prediction on the 10,000 test images

Both fitted models were warmed with one call, then timed over 15 alternating
rounds. Times are medians in milliseconds.

| Classifier | Method | scikit-learn | mlx-learn | Speedup |
|---|---|---:|---:|---:|
| RandomForestClassifier | `predict` | 26.95 | 3.81 | 7.07× |
| RandomForestClassifier | `predict_proba` | 27.30 | 3.64 | 7.51× |
| ExtraTreesClassifier | `predict` | 39.90 | 4.09 | 9.75× |
| ExtraTreesClassifier | `predict_proba` | 39.20 | 3.91 | 10.03× |

## Correctness

The checks used the two models fitted in the last timed pair of each
classifier. `np.testing.assert_array_equal` compared `predict` and
`predict_proba` on all 10,000 test images and found no difference.
[`verify_trees.py`](../../experiments/forest-mnist-pypi-0.1.11-2026-12-14/verify_trees.py)
then compared every tree's child indices, features, thresholds, impurities,
sample counts, weighted sample counts, values and, on split nodes,
missing-value directions.

| Classifier | Matching nodes | Test accuracy |
|---|---:|---:|
| RandomForestClassifier | 997,878 of 997,878 | 96.91% |
| ExtraTreesClassifier | 2,050,662 of 2,050,662 | 97.23% |

## Files

- [`mnist-pypi-0.1.11.json`](mnist-pypi-0.1.11.json): every fit and query
  time, pair ratios, routes, node counts, package provenance and environment.
- [`benchmark.log`](benchmark.log): the run's console output.
- [`install.log`](install.log) and [`pypi-install.json`](pypi-install.json):
  pip's output and `--report` for the clean install.
- Scripts: [`paired_mnist.py`](../../experiments/forest-mnist-pypi-0.1.11-2026-12-14/paired_mnist.py)
  and [`verify_trees.py`](../../experiments/forest-mnist-pypi-0.1.11-2026-12-14/verify_trees.py).
  They import `benchmarks/_harness.py` and `benchmarks/random_forest_mnist.py`,
  whose copies in the run folder were identical to those at `6f5ddaa`.

## Reproduce

The scripts expect to sit in a folder outside the checkout, next to a copy
of the `benchmarks` helpers and the pip report:

```sh
run=$(mktemp -d)
cp benchmarks/experiments/forest-mnist-pypi-0.1.11-2026-12-14/*.py "$run"/
mkdir "$run/benchmarks"
cp benchmarks/__init__.py benchmarks/_harness.py benchmarks/random_forest_mnist.py "$run/benchmarks/"
python3.13 -m venv "$run/venv"
"$run/venv/bin/python" -m pip install --report "$run/pypi-install.json" \
  mlx-learn==0.1.11 scikit-learn==1.9.0 mlx==0.32.2 numpy==2.5.2 scipy==1.18.1
"$run/venv/bin/python" "$run/paired_mnist.py"
```

The output is written to `$run/mnist-pypi-0.1.11.json`.
