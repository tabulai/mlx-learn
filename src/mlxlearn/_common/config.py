"""Configuration: a small public surface over a larger private one.

Two layers, on purpose.

:class:`Config` exposes options that change what a
user observes: which device to use, what to do when mlxlearn cannot serve a
request, what array type comes back, reproducibility, the seed, diagnostics,
and whether regression trees preserve exact parity. It is thread-local and scoped, so a library
that sets a policy inside :func:`config_context` cannot leak it into a caller's
thread.

:class:`Tuning` is private. Crossover thresholds, block sizes, cache fractions and
solver limits are implementation details that will move as the benchmarks improve;
promoting them to public options would freeze today's implementation into the API.
They are overridable through ``MLXLEARN_*`` environment variables for CI and
debugging, and that is the whole supported surface for them.
"""

from __future__ import annotations

import os
import threading
from contextlib import contextmanager
from dataclasses import dataclass, fields, replace
from typing import Any, Literal, get_args

from mlxlearn_common._neighbors_plan import DEFAULTS as _NEIGHBOR_DEFAULTS

__all__ = [
    "Config",
    "Tuning",
    "get_config",
    "set_config",
    "config_context",
    "get_tuning",
    "tuning_context",
    "reset_config",
]

Device = Literal["auto", "gpu", "cpu"]
FallbackPolicy = Literal["warn", "raise", "silent"]
OutputType = Literal["numpy", "input", "mlx"]


# --------------------------------------------------------------------------------------
# public configuration
# --------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Config:
    """User-visible configuration. Immutable; replace it, do not mutate it.

    Attributes
    ----------
    device : {"auto", "gpu", "cpu"}
        Which MLX device to compute on. ``"auto"`` prefers the GPU and falls back
        to the CPU when no Metal device is usable. NumPy KNN estimators also use
        their own CPU search for small workloads under ``"auto"`` and choose
        between CPU and GPU for each query batch. This policy is captured at fit;
        later configuration changes do not reroute an already fitted estimator.
        For these estimators, explicit ``"gpu"`` and ``"cpu"`` choices remain
        fixed. The names are MLX's, not Metal's: there is deliberately no ``"mps"``.
    fallback_policy : {"warn", "raise", "silent"}
        What patched mode does on a *capability* mismatch. ``"warn"`` falls back
        and warns once per estimator class and reason; ``"raise"`` turns any
        fallback into an error, which is how you assert that a workload is fully
        accelerated; ``"silent"`` falls back quietly, for production and agent
        harnesses where a warning stream is just noise. Unexpected backend
        failures raise under every policy.
    output_type : {"numpy", "input", "mlx"}
        What array type estimators return. 0.1.0 supports ``"numpy"`` only;
        ``"input"`` and ``"mlx"`` are reserved for the 0.2.x experimental MLX
        boundary and are rejected today rather than silently ignored.
    deterministic : bool
        When true, mlxlearn takes reproducible paths — fixed reduction orders,
        seeded initialization, stable tie-breaking — even where a faster
        nondeterministic path exists.
    random_state : int or None
        Seed for the library-level RNG. Estimator-level ``random_state``
        parameters take precedence over this.
    diagnostics : bool
        Whether backend events are recorded. Recording is cheap and it is what
        makes a fallback debuggable after the fact, so it defaults on.
    exact_parity : bool
        By default, ``DecisionTreeRegressor``, ``RandomForestRegressor`` and
        ``ExtraTreesRegressor`` preserve scikit-learn's order of floating-point
        sums for bit-for-bit parity on supported fits. With ``False``, the
        native splitter can sum values in a faster order. Floating-point
        rounding can then change the winner of a close split. The setting is
        read at fit time, and fits stay deterministic in either mode.
    """

    device: Device = "auto"
    fallback_policy: FallbackPolicy = "warn"
    output_type: OutputType = "numpy"
    deterministic: bool = True
    random_state: int | None = None
    diagnostics: bool = True
    exact_parity: bool = True

    def __post_init__(self) -> None:
        _validate_choice("device", self.device, get_args(Device))
        _validate_choice("fallback_policy", self.fallback_policy, get_args(FallbackPolicy))
        _validate_choice("output_type", self.output_type, get_args(OutputType))
        if self.output_type != "numpy":
            raise ValueError(
                f"output_type={self.output_type!r} is reserved for the 0.2.x experimental "
                "MLX array boundary and is not implemented in this release. "
                "mlxlearn 0.1.0 takes NumPy in and returns NumPy out."
            )
        if not isinstance(self.deterministic, bool):
            raise TypeError(f"deterministic must be a bool, got {type(self.deterministic).__name__}")
        if not isinstance(self.exact_parity, bool):
            raise TypeError(f"exact_parity must be a bool, got {type(self.exact_parity).__name__}")
        if self.random_state is not None and not isinstance(self.random_state, int):
            raise TypeError(
                f"random_state must be an int or None, got {type(self.random_state).__name__}"
            )
        if not isinstance(self.diagnostics, bool):
            raise TypeError(f"diagnostics must be a bool, got {type(self.diagnostics).__name__}")


def _restore_config(config: Config, state: list[Any]) -> None:
    # Pickles through 0.1.11 contain the six original slots in field order.
    if len(state) == 6:
        state = [*state, True]
    for config_field, value in zip(fields(config), state, strict=False):
        object.__setattr__(config, config_field.name, value)


# Python 3.10 generates its own __setstate__ when creating frozen slots.
Config.__setstate__ = _restore_config


def _validate_choice(name: str, value: object, allowed: tuple[Any, ...]) -> None:
    if value not in allowed:
        options = ", ".join(repr(a) for a in allowed)
        raise ValueError(f"{name} must be one of {options}; got {value!r}")


# --------------------------------------------------------------------------------------
# private tuning
# --------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Tuning:
    """Private tuning knobs. Not public API; may change in any release.

    Every default here is a *measurement*, or a placeholder waiting for one. The
    crossover thresholds for logistic regression and SVC come from measured
    workloads. Automatic NumPy KNN dispatch additionally considers query size
    and uses its own certified CPU search for latency-sensitive workloads.
    """

    # ---- dispatch crossovers: below these, stock scikit-learn is used ----------------
    #
    # Measured, not guessed. See docs/benchmarks.md for the runs and
    # `benchmarks/run.py` to reproduce them. A problem is "below the crossover"
    # only if it is small on *both* counts, so wide data at low row counts still
    # reaches MLX.
    #
    # Legacy KNN fit thresholds remain parseable for environment compatibility.
    # Native automatic KNN now dispatches per query through NeighborIndex; these
    # historical fit-only values no longer hand small fits to sklearn.
    knn_min_train_samples: int = 256
    knn_min_work: int = 2_048  # n_train * n_features
    #
    # Retain the original wide-workload floor, and admit tall workloads measured
    # with the native Metal optimizer. See docs/native-logistic-benchmarks.md.
    logreg_min_samples: int = 20_000
    logreg_min_work: int = 20_000_000  # n_samples * n_features
    logreg_tall_min_samples: int = 250_000
    logreg_tall_min_work: int = 8_000_000
    #
    # Host OLS. Keep the patched crossover conservative for small or near-square
    # designs, where a failed rank certification can cost an extra pass.
    linreg_min_samples: int = 4_096
    linreg_min_features: int = 16
    linreg_min_work: int = 262_144  # n_samples * n_features
    linreg_max_features: int = 1_024
    linreg_min_aspect: float = 16.0  # n_samples >= aspect * n_features for tall fits
    linreg_wide_max_features: int = 4_096  # 0 disables the patched wide tier
    linreg_max_target_ratio: float = 1.0  # n_targets <= ratio * n_features for tall fits
    linreg_threads: int = 0  # host threads for OLS row passes; 0 chooses automatically
    # Narrow fits use the native host kernels. Start Metal device discovery
    # only at the dimension where the dense Ridge solver can use it.
    ridge_min_dimension: int = 192
    ridge_min_work: int = 2_000_000  # elements in the dense design
    #
    # SVC is the same story again, and worse -- but the axis that matters is
    # *width*, not height. Over a 64-configuration grid at d in {10, 20} mlxlearn
    # was slower in 58 of 64, worst 0.013x. What separates the wins is the cost of
    # a kernel row: rbf at 4000 x 32 is 0.47x, and the same n at 4000 x 256 is
    # 2.93x. Both conditions must hold (see SVC._below_crossover), and the linear
    # kernel is excluded at every size.
    svc_min_samples: int = 2_048
    svc_min_work: int = 1_000_000  # n_samples * n_features
    #
    # PCA's floor depends on the solver (see PCA._below_crossover and
    # docs/benchmarks.md). Measured against scikit-learn across float32/float64,
    # centered, shifted and low-rank data, n_components, and fit/fit_transform:
    #
    # * covariance_eigh reads X twice and then works on a d x d matrix, so the host
    #   BLAS wins narrow problems. Over 416 configurations the GPU path was
    #   0.26x-1.07x below 8e6 elements and 1.09x or better from there, and 1.19x or
    #   better at every size from 512 features up. Both conditions must hold for a
    #   fit to be handed away.
    # * randomized pays two GPU round trips per power iteration. Over 912
    #   configurations it was 0.07x-1.06x below 8e6 elements.
    # * full and arpack are never routed to the GPU; they have no floor here.
    pca_covariance_min_work: int = 8_000_000  # n_samples * n_features
    pca_covariance_min_features: int = 512
    pca_randomized_min_work: int = 8_000_000  # n_samples * n_features

    # ---- blocking ---------------------------------------------------------------------
    distance_block_bytes: int = _NEIGHBOR_DEFAULTS.distance_block_bytes
    distance_block_bytes_max: int = _NEIGHBOR_DEFAULTS.distance_block_bytes_max
    query_block_rows: int = _NEIGHBOR_DEFAULTS.query_block_rows
    query_block_align: int = _NEIGHBOR_DEFAULTS.query_block_align
    cpu_distance_block_bytes: int = _NEIGHBOR_DEFAULTS.cpu_distance_block_bytes
    cpu_query_block_rows: int = _NEIGHBOR_DEFAULTS.cpu_query_block_rows

    # ---- solvers ----------------------------------------------------------------------
    lbfgs_history: int = 10
    # Optional GPU Hessian-sketch seed pairs; zero keeps the existing solver.
    lbfgs_sketch_size: int = 0
    lbfgs_max_line_search: int = 32
    smo_kernel_cache_fraction: float = 0.05  # of physical memory
    smo_kernel_cache_min_bytes: int = 32 * 1024 * 1024
    smo_kernel_cache_max_bytes: int = 2 * 1024 * 1024 * 1024
    smo_max_iter_factor: int = 100  # max_iter=-1 -> factor * n_samples, bounded below
    smo_min_iter_budget: int = 10_000_000

    # ---- behavior ---------------------------------------------------------------------
    #: Force a specific backend regardless of size. For tests and bisection only.
    force_backend: Literal["", "mlx", "cpu", "sklearn"] = ""
    diagnostics_capacity: int = 512
    #: Force one radius-search engine ("tree", "brute", "metal", or "stock" for
    #: patched estimators). The stock setting uses scikit-learn's own distance
    #: arithmetic. For tests and benchmarks.
    radius_route: Literal["auto", "tree", "brute", "metal", "stock"] = "auto"
    #: Worker threads for host radius engines; 0 uses n_jobs, then all cores.
    radius_threads: int = 0

    def __post_init__(self) -> None:
        for f in fields(self):
            value = getattr(self, f.name)
            if isinstance(value, int) and not isinstance(value, bool) and value < 0:
                raise ValueError(f"tuning value {f.name} must be non-negative, got {value}")
        if (isinstance(self.lbfgs_sketch_size, bool) or
            not isinstance(self.lbfgs_sketch_size, int) or
            not 0 <= self.lbfgs_sketch_size <= min(self.lbfgs_history, 32)):
            raise ValueError("lbfgs_sketch_size must be an integer between 0 and min(lbfgs_history, 32)")
        if self.radius_route not in ("auto", "tree", "brute", "metal", "stock"):
            raise ValueError(
                "radius_route must be one of 'auto', 'tree', 'brute', 'metal', 'stock'; "
                f"got {self.radius_route!r}"
            )
        if not 0.0 < self.smo_kernel_cache_fraction <= 1.0:
            raise ValueError(
                "smo_kernel_cache_fraction must be in (0, 1], got "
                f"{self.smo_kernel_cache_fraction}"
            )


_ENV_PREFIX = "MLXLEARN_"


def _tuning_from_env(base: Tuning) -> Tuning:
    """Apply ``MLXLEARN_*`` overrides on top of ``base``.

    A malformed value is an error, not a silent fallback to the default: an
    environment variable that quietly does nothing is worse than no override at
    all, because you cannot tell the two apart from the outside.
    """
    overrides: dict[str, Any] = {}
    for f in fields(Tuning):
        key = _ENV_PREFIX + f.name.upper()
        raw = os.environ.get(key)
        if raw is None:
            continue
        try:
            if f.type is int or f.type == "int":
                overrides[f.name] = int(raw)
            elif f.type is float or f.type == "float":
                overrides[f.name] = float(raw)
            else:
                overrides[f.name] = raw
        except ValueError as exc:
            raise ValueError(f"{key}={raw!r} is not a valid value for {f.name}") from exc
    return replace(base, **overrides) if overrides else base


# --------------------------------------------------------------------------------------
# thread-local state
# --------------------------------------------------------------------------------------


class _State(threading.local):
    config: Config
    tuning: Tuning

    def __init__(self) -> None:
        # threading.local re-runs __init__ per thread, which is exactly what we
        # want: a new thread starts from the defaults rather than inheriting a
        # scoped override from whoever spawned it.
        self.config = Config()
        self.tuning = _tuning_from_env(Tuning())


_state = _State()


def get_config() -> Config:
    """Return the current thread's configuration."""
    return _state.config


def set_config(**kwargs: Any) -> Config:
    """Update the current thread's configuration and return the new value.

    Only the fields named are changed. Unknown field names are an error rather
    than being stored and ignored.

    Examples
    --------
    >>> import mlxlearn
    >>> _ = mlxlearn.set_config(fallback_policy="raise")
    >>> mlxlearn.get_config().fallback_policy
    'raise'
    >>> _ = mlxlearn.set_config(fallback_policy="warn")
    """
    known = {f.name for f in fields(Config)}
    unknown = set(kwargs) - known
    if unknown:
        raise TypeError(
            f"unknown configuration option(s): {', '.join(sorted(unknown))}. "
            f"Valid options are: {', '.join(sorted(known))}."
        )
    _state.config = replace(_state.config, **kwargs)
    return _state.config


@contextmanager
def config_context(**kwargs: Any):
    """Temporarily override configuration for the current thread.

    The previous configuration is restored even if the body raises.

    Examples
    --------
    >>> import mlxlearn
    >>> with mlxlearn.config_context(fallback_policy="raise"):
    ...     mlxlearn.get_config().fallback_policy
    'raise'
    >>> mlxlearn.get_config().fallback_policy
    'warn'
    """
    previous = _state.config
    try:
        set_config(**kwargs)
        yield _state.config
    finally:
        _state.config = previous


def get_tuning() -> Tuning:
    """Return the current thread's private tuning values."""
    return _state.tuning


@contextmanager
def tuning_context(**kwargs: Any):
    """Temporarily override private tuning. Tests and debugging only."""
    known = {f.name for f in fields(Tuning)}
    unknown = set(kwargs) - known
    if unknown:
        raise TypeError(f"unknown tuning option(s): {', '.join(sorted(unknown))}")
    previous = _state.tuning
    try:
        _state.tuning = replace(previous, **kwargs)
        yield _state.tuning
    finally:
        _state.tuning = previous


def reset_config() -> None:
    """Restore this thread's configuration and tuning to their defaults."""
    _state.config = Config()
    _state.tuning = _tuning_from_env(Tuning())


# Importable so a test can assert the public surface has not silently grown. The
# plan fixes this list at six entries; the 50 environment variables of the
# ancestor do not get to become 50 public options by accident.
PUBLIC_CONFIG_FIELDS: tuple[str, ...] = tuple(f.name for f in fields(Config))
