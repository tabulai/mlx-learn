"""What importing a part of the package loads."""

from __future__ import annotations

import subprocess
import sys

import pytest

NEIGHBOR_SEARCH = {"mlxlearn._kernels.distance", "mlxlearn._kernels.radius", "mlxlearn_device._neighbors"}


def _loaded(statement):
    result = subprocess.run(
        [sys.executable, "-c", f"import sys\n{statement}\nprint(*sys.modules)"],
        capture_output=True, text=True, check=True,
    )
    return set(result.stdout.split())


@pytest.mark.parametrize("family", ["tree", "ensemble", "svm", "linear_model"])
def test_host_families_load_neither_mlx_nor_the_neighbor_search(family):
    loaded = _loaded(f"import mlxlearn.{family}")
    assert f"mlxlearn.{family}" in loaded
    assert not {"mlx.core", *NEIGHBOR_SEARCH} & loaded


def test_decomposition_does_not_load_the_neighbor_search():
    assert not NEIGHBOR_SEARCH & _loaded("import mlxlearn.decomposition")


def test_packages_offer_their_names_on_demand():
    loaded = _loaded(
        "from mlxlearn_device import *\n"
        "from mlxlearn._kernels import NeighborIndex, build_index, resolve_blocks\n"
        "assert callable(fit_neighbors) and callable(fit_logistic) and callable(build_index)\n"
        "import mlxlearn_device\n"
        "assert set(mlxlearn_device.__all__) <= set(dir(mlxlearn_device))\n"
        "assert not hasattr(mlxlearn_device, 'something_else')"
    )
    assert loaded >= NEIGHBOR_SEARCH | {"mlxlearn_device._logistic"}
