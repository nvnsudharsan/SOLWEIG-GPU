"""v2: date used for timezone offset / output timestamps vs. the met file's iy/id."""
import datetime

import numpy as np
import pytest

from solweig_gpu.met_options import (
    band_timestamps,
    is_own_met_metfile,
    met_row_dates,
    resolve_simulation_date,
)


def _met(year=2001, doy=178, hours=range(24), minute=30):
    hours = list(hours)
    m = np.zeros((len(hours), 24))
    m[:, 0] = year; m[:, 1] = doy; m[:, 2] = hours; m[:, 3] = minute
    return m


def test_matching_date_no_warning(recwarn):
    base, src = resolve_simulation_date("2001-06-27", _met(), "auto")
    assert base == datetime.datetime(2001, 6, 27) and src == "met_file"
    assert not [w for w in recwarn if issubclass(w.category, UserWarning)]


def test_year_mismatch_warns_and_auto_uses_met_file():
    with pytest.warns(UserWarning, match="same month/day, different year"):
        base, src = resolve_simulation_date("2026-06-27", _met(), "auto")
    assert base == datetime.datetime(2001, 6, 27) and src == "met_file"


def test_day_mismatch_warns_selected_date_precedence():
    with pytest.warns(UserWarning, match="different calendar day"):
        base, src = resolve_simulation_date("2001-08-12", _met(), "selected_date")
    assert base == datetime.datetime(2001, 8, 12) and src == "selected_date"
    with pytest.warns(UserWarning):
        base, src = resolve_simulation_date("2001-08-12", _met(), "met_file")
    assert base == datetime.datetime(2001, 6, 27)


def test_selected_date_optional_for_met_file():
    base, src = resolve_simulation_date(None, _met(), "met_file")
    assert base == datetime.datetime(2001, 6, 27)
    with pytest.raises(ValueError):
        resolve_simulation_date(None, _met(), "selected_date")


def test_implausible_year():
    m = _met(year=0)
    base, src = resolve_simulation_date("2020-07-18", m, "auto")
    assert src == "selected_date" and base == datetime.datetime(2020, 7, 18)
    with pytest.raises(ValueError):
        resolve_simulation_date("2020-07-18", m, "met_file")


def test_invalid_date_source():
    with pytest.raises(ValueError):
        resolve_simulation_date("2001-06-27", _met(), "tomorrow")


def test_leap_year_doy_matches_solar_geometry_rule():
    # same rule as sun_position.Solweig_2015a_metdata_noload: datetime(iy,1,1)+timedelta(id-1)
    assert met_row_dates(_met(2024, 60, [0]))[0] == datetime.date(2024, 2, 29)
    assert met_row_dates(_met(2001, 60, [0]))[0] == datetime.date(2001, 3, 1)
    assert met_row_dates(_met(2024, 178, [0]))[0] == datetime.date(2024, 6, 26)


def test_band_timestamps_selected_date_reproduces_old_labels():
    m = _met()
    base = datetime.datetime(2026, 6, 27)
    old = [base.replace(hour=int(h), minute=int(mi)).isoformat() for h, mi in zip(m[:, 2], m[:, 3])]
    assert band_timestamps(m, base, "selected_date") == old


def test_band_timestamps_met_file_per_row_multi_day():
    m = np.vstack([_met(2001, 365, [22, 23]), _met(2002, 1, [0, 1])])
    ts = band_timestamps(m, datetime.datetime(2001, 12, 31), "met_file")
    assert ts == ["2001-12-31T22:30:00", "2001-12-31T23:30:00", "2002-01-01T00:30:00", "2002-01-01T01:30:00"]


def test_is_own_met_metfile():
    assert is_own_met_metfile("/x/metfiles/metfile_0_0.txt")
    assert is_own_met_metfile("metfile_3600_7180.txt")
    assert not is_own_met_metfile("/x/metfiles/metfile_0_0_2020-08-12.txt")
