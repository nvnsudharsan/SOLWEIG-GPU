"""Tests for met_time_reference: where the sun is placed relative to the met row time."""
import numpy as np
import pytest

from solweig_gpu.sun_position import Solweig_2015a_metdata_noload, sun_position

LOC = {"latitude": 33.45, "longitude": -112.07, "altitude": 3.0}   # Phoenix (no daylight saving)
UTC = -7


def _met(minute=0, step_min=60, n=24):
    rows = []
    for k in range(n):
        tot = minute + k * step_min
        rows.append([2001, 178, tot // 60, tot % 60] + [0.0] * 20)
    return np.array(rows, dtype=float)


def _alt(hour, minute):
    t = {"year": 2001, "month": 6, "day": 27, "hour": hour, "min": minute, "sec": 0, "UTC": UTC}
    return 90.0 - float(np.asarray(sun_position(t, LOC)["zenith"]).squeeze())


@pytest.mark.parametrize("step_min", [60, 30])
def test_interval_end_is_default_and_half_step_back(step_min):
    met = _met(step_min=step_min, n=24 * 60 // step_min)
    _, alt_default, *_ = Solweig_2015a_metdata_noload(met, LOC, UTC)
    _, alt_end, *_ = Solweig_2015a_metdata_noload(met, LOC, UTC, "interval_end")
    np.testing.assert_array_equal(alt_default, alt_end)
    i = int(np.where((met[:, 2] == 14) & (met[:, 3] == 0))[0][0])
    back = 14 * 60 - step_min // 2
    assert alt_end[0, i] == pytest.approx(_alt(back // 60, back % 60), abs=1e-6)


def test_instant_puts_sun_at_row_time():
    met = _met(minute=30)
    _, alt, azi, *_ = Solweig_2015a_metdata_noload(met, LOC, UTC, "instant")
    i = int(np.where(met[:, 2] == 14)[0][0])                 # the 14:30 row
    assert alt[0, i] == pytest.approx(_alt(14, 30), abs=1e-6)
    _, alt_end, *_ = Solweig_2015a_metdata_noload(met, LOC, UTC, "interval_end")
    assert alt_end[0, i] == pytest.approx(_alt(14, 0), abs=1e-6)
    assert abs(alt[0, i] - alt_end[0, i]) > 3.0                # afternoon sun drops ~6 deg in 30 min


def test_single_row_same_for_both():
    met = _met(n=1)
    a1 = Solweig_2015a_metdata_noload(met, LOC, UTC, "instant")[1]
    a2 = Solweig_2015a_metdata_noload(met, LOC, UTC, "interval_end")[1]
    np.testing.assert_array_equal(a1, a2)


def test_bad_value_raises():
    with pytest.raises(ValueError, match="met_time_reference"):
        Solweig_2015a_metdata_noload(_met(), LOC, UTC, "start")


def test_thermal_comfort_rejects_bad_value_before_work(tmp_path):
    from solweig_gpu import thermal_comfort
    with pytest.raises(ValueError, match="met_time_reference"):
        thermal_comfort(base_path=str(tmp_path), selected_date_str="2001-06-27", met_time_reference="middle")
