"""leaf_on option ('window' = pre-v2 default, 'always' = conifer_bool)."""
import inspect

import pytest

from solweig_gpu import utci_process
from solweig_gpu.utci_process import LEAF_ON_MODES, validate_leaf_on, compute_utci
from solweig_gpu.solweig_gpu import run_utci_tiles, thermal_comfort


def test_modes_and_validation():
    assert LEAF_ON_MODES == ("window", "always")
    for m in LEAF_ON_MODES:
        assert validate_leaf_on(m) == m
    for bad in ("on", "conifer", None, True):
        with pytest.raises(ValueError):
            validate_leaf_on(bad)


@pytest.mark.parametrize("fn", [compute_utci, run_utci_tiles, thermal_comfort])
def test_default_is_pre_v2_window(fn):
    assert inspect.signature(fn).parameters["leaf_on"].default == "window"


def test_module_constants_unchanged():
    # the default path must stay bit-identical to pre-v2
    assert utci_process.conifer_bool is False
    assert (utci_process.firstdayleaf, utci_process.lastdayleaf) == (97, 300)


def test_bad_value_rejected_before_any_work(tmp_path):
    with pytest.raises(ValueError, match="leaf_on"):
        thermal_comfort(base_path=str(tmp_path), selected_date_str="2001-02-17", leaf_on="sometimes")
