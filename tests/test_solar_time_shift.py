"""solar_time_shift_minutes - sun evaluated at row time + shift (overrides solar_time_reference)."""
import datetime
import os

import numpy as np
import pytest

from solweig_gpu.sun_position import Solweig_2015a_metdata_noload, sun_position, validate_solar_time_shift
from solweig_gpu.met_options import lookup_solar_time_shift, select_radiation_components

PHX = {"latitude": 33.55879688896179, "longitude": -112.139754362492, "altitude": 3.0}
AUH = {"latitude": 24.46381299974005, "longitude": 54.37728850223686, "altitude": 3.0}
TEST_DATA = os.environ.get("SOLWEIG_GPU_TEST_DATA", "")  # optional folder with real forcing files; tests skip without it
PHX_FORCING = os.path.join(TEST_DATA, "phoenix_pilot", "Phoenix_original_forcing.txt")
AUH_FORCING = os.path.join(TEST_DATA, "abudhabi_pilot", "AbuDhabi_original_forcing.txt")
SHIFT_TABLE = os.path.join(TEST_DATA, "TMY_v2", "solar_time_shift_by_city.csv")


def _met(year=2001, doy=178, hours=range(24), minute=30):
    hours = list(hours)
    m = np.full((len(hours), 24), -999.0)
    m[:, 0] = year; m[:, 1] = doy; m[:, 2] = hours; m[:, 3] = minute
    return m


def _sun_alt_az(dt, loc, utc):
    t = {"year": dt.year, "month": dt.month, "day": dt.day, "hour": dt.hour, "min": dt.minute,
         "sec": dt.second, "UTC": utc}
    s = sun_position(t, loc)
    z = float(np.asarray(s["zenith"]).squeeze())
    if 89.0 < z <= 90.0:
        z = 89.0
    return 90.0 - z, float(np.asarray(s["azimuth"]).squeeze())


def _noaa_altitude(lat, lon, utc_offset, year, doy, hour, minute):
    ndays = 366 if (year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)) else 365
    g = 2 * np.pi / ndays * (doy - 1 + (hour - 12) / 24.0 + minute / 1440.0)
    eot = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g)
                    - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    decl = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g)
            + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    ha = np.radians((hour * 60 + minute + eot + 4 * lon - 60 * utc_offset) / 4.0 - 180.0)
    la = np.radians(lat)
    cosz = np.sin(la) * np.sin(decl) + np.cos(la) * np.cos(decl) * np.cos(ha)
    return 90.0 - np.degrees(np.arccos(np.clip(cosz, -1, 1)))


# (a) None == current behaviour -------------------------------------------------------------
@pytest.mark.parametrize("ref", ["interval_end", "timestamp"])
def test_none_is_identical_to_reference_path(ref):
    for met, loc, utc in ((_met(), PHX, -7.0), (_met(2024, 60, minute=0), AUH, 4.0)):
        a = Solweig_2015a_metdata_noload(met.copy(), loc, utc, solar_time_reference=ref)
        b = Solweig_2015a_metdata_noload(met.copy(), loc, utc, solar_time_reference=ref,
                                         solar_time_shift_minutes=None)
        for x, y in zip(a, b):
            assert np.array_equal(x, y)


# (b) 0 == timestamp, -30 == interval_end for hourly rows -----------------------------------
@pytest.mark.parametrize("minute", [0, 30])
def test_shift_zero_and_minus_half_step(minute):
    met = _met(minute=minute)
    ts = Solweig_2015a_metdata_noload(met.copy(), PHX, -7.0, solar_time_reference="timestamp")
    ie = Solweig_2015a_metdata_noload(met.copy(), PHX, -7.0, solar_time_reference="interval_end")
    s0 = Solweig_2015a_metdata_noload(met.copy(), PHX, -7.0, solar_time_reference="interval_end",
                                      solar_time_shift_minutes=0)
    s30 = Solweig_2015a_metdata_noload(met.copy(), PHX, -7.0, solar_time_reference="timestamp",
                                       solar_time_shift_minutes=-30)
    for k in range(8):
        assert np.array_equal(ts[k], s0[k]), k
        assert np.array_equal(ie[k], s30[k]), k


def test_half_step_for_other_timesteps():
    # 30-min rows: interval_end == -15 min; 15-min rows: -7.5 min (interval_end drops the
    # seconds, so compare loosely there)
    m30 = np.vstack([_met(hours=[h], minute=mi) for h in range(6, 18) for mi in (0, 30)])
    ie = Solweig_2015a_metdata_noload(m30.copy(), PHX, -7.0)
    sh = Solweig_2015a_metdata_noload(m30.copy(), PHX, -7.0, solar_time_shift_minutes=-15)
    assert np.array_equal(ie[1], sh[1]) and np.array_equal(ie[2], sh[2])
    m15 = np.vstack([_met(hours=[h], minute=mi) for h in range(6, 18) for mi in (0, 15, 30, 45)])
    ie = Solweig_2015a_metdata_noload(m15.copy(), PHX, -7.0)
    sh = Solweig_2015a_metdata_noload(m15.copy(), PHX, -7.0, solar_time_shift_minutes=-7.5)
    assert np.allclose(ie[1], sh[1], atol=0.15)   # 30 s of sun motion


# (c) -15 min vs independent calculation ----------------------------------------------------
def test_minus_15_is_exactly_row_time_minus_15():
    met = _met()
    _, alt, azi, *_ = Solweig_2015a_metdata_noload(met, PHX, -7.0, solar_time_shift_minutes=-15)
    for i in range(24):
        ref_alt, ref_az = _sun_alt_az(datetime.datetime(2001, 6, 27, i, 15), PHX, -7.0)
        assert alt[0, i] == pytest.approx(ref_alt, abs=1e-9)
        assert azi[0, i] == pytest.approx(ref_az, abs=1e-9)
        noaa = _noaa_altitude(PHX["latitude"], PHX["longitude"], -7.0, 2001, 178, i, 15)
        if noaa > 5:
            assert alt[0, i] == pytest.approx(noaa, abs=0.3)
    # same as 'timestamp' on rows stamped hh:15
    ts = Solweig_2015a_metdata_noload(_met(minute=15), PHX, -7.0, solar_time_reference="timestamp")
    assert np.allclose(alt, ts[1], atol=1e-9)


def test_fractional_shift_keeps_seconds():
    met = _met(hours=[10])
    _, alt, *_ = Solweig_2015a_metdata_noload(met, PHX, -7.0, solar_time_shift_minutes=-7.5)
    ref, _ = _sun_alt_az(datetime.datetime(2001, 6, 27, 10, 22, 30), PHX, -7.0)
    assert alt[0, 0] == pytest.approx(ref, abs=1e-9)


# (d) midnight / year boundary / leap day ---------------------------------------------------
@pytest.mark.parametrize("year,doy,hour,minute,shift,expected", [
    (2001, 1, 0, 0, -30, datetime.datetime(2000, 12, 31, 23, 30)),     # back across year boundary
    (2001, 365, 23, 30, 45, datetime.datetime(2002, 1, 1, 0, 15)),     # forward across year boundary
    (2024, 60, 0, 10, -15, datetime.datetime(2024, 2, 28, 23, 55)),    # 2024-02-29 00:10 -> Feb 28
    (2024, 61, 0, 5, -10, datetime.datetime(2024, 2, 29, 23, 55)),     # 2024-03-01 00:05 -> leap day
    (2001, 178, 23, 50, 20, datetime.datetime(2001, 6, 28, 0, 10)),    # forward across midnight
])
def test_boundary_crossing(year, doy, hour, minute, shift, expected):
    met = _met(year, doy, [hour], minute)
    _, alt, azi, _, jday, _, dectime, _ = Solweig_2015a_metdata_noload(met, AUH, 4.0,
                                                                       solar_time_shift_minutes=shift)
    ref_alt, ref_az = _sun_alt_az(expected, AUH, 4.0)
    assert alt[0, 0] == pytest.approx(ref_alt, abs=1e-9)
    assert azi[0, 0] == pytest.approx(ref_az, abs=1e-9)
    assert jday[0, 0] == doy                      # row-time quantities unchanged
    assert dectime[0] == pytest.approx(doy + hour / 24 + minute / 1440)


def test_altmax_unaffected_by_shift():
    # multi-day rows at minute 0 so the daily altmax search re-runs at every midnight row
    met = np.vstack([_met(2001, d, minute=0) for d in (170, 171, 172)])
    a = Solweig_2015a_metdata_noload(met.copy(), PHX, -7.0)
    b = Solweig_2015a_metdata_noload(met.copy(), PHX, -7.0, solar_time_shift_minutes=-7.5)
    for k in (0, 4, 5, 6, 7):
        assert np.array_equal(a[k], b[k]), k
    assert len(np.unique(a[7])) == 3   # one altmax per day


# (e) validation ----------------------------------------------------------------------------
@pytest.mark.parametrize("bad,exc", [(121, ValueError), (-120.5, ValueError), (float("nan"), ValueError),
                                     (float("inf"), ValueError), ("15", TypeError), (True, TypeError),
                                     ([15], TypeError)])
def test_validation(bad, exc):
    with pytest.raises(exc):
        validate_solar_time_shift(bad)
    with pytest.raises(exc):
        Solweig_2015a_metdata_noload(_met(), PHX, -7.0, solar_time_shift_minutes=bad)


def test_validation_ok_values():
    assert validate_solar_time_shift(None) is None
    assert validate_solar_time_shift(-15) == -15.0
    assert validate_solar_time_shift(np.int64(120)) == 120.0
    assert validate_solar_time_shift(np.float32(-7.5)) == -7.5


def test_api_validation_and_passthrough(monkeypatch, tmp_path):
    import solweig_gpu.solweig_gpu as sg
    import solweig_gpu.utci_process as up
    seen = {}
    real_run_utci_tiles = sg.run_utci_tiles
    monkeypatch.setattr(sg, "preprocess", lambda **k: "/nonexistent")
    monkeypatch.setattr(sg, "run_walls_aspect", lambda *a, **k: None)
    monkeypatch.setattr(sg, "calculate_svf", lambda *a, **k: None)
    monkeypatch.setattr(sg, "run_utci_tiles", lambda **k: seen.update(k))
    sg.thermal_comfort("/nonexistent", "2001-09-16", ERA_5_z0_find=False)
    assert seen["solar_time_shift_minutes"] is None
    sg.thermal_comfort("/nonexistent", "2001-09-16", ERA_5_z0_find=False, solar_time_shift_minutes=-15)
    assert seen["solar_time_shift_minutes"] == -15.0
    with pytest.raises(ValueError):
        sg.thermal_comfort("/nonexistent", "2001-09-16", ERA_5_z0_find=False, solar_time_shift_minutes=500)

    # run_utci_tiles -> compute_utci
    for sub in ("Building_DSM", "Trees", "DEM", "walls", "aspect", "metfiles"):
        os.makedirs(tmp_path / sub, exist_ok=True)
        if sub != "metfiles":
            (tmp_path / sub / f"{sub}_0_0.tif").write_bytes(b"")
    rows = ["%iy id it imin"] + [" ".join(["2001", "259", str(h), "30"] + ["-999"] * 20) for h in range(24)]
    (tmp_path / "metfiles" / "metfile_0_0.txt").write_text("\n".join(rows) + "\n")
    got = {}
    monkeypatch.setattr(up, "compute_utci", lambda *a, **k: got.update(k))
    real_run_utci_tiles(str(tmp_path), str(tmp_path), "2001-09-16", solar_time_shift_minutes=-15)
    assert got["solar_time_shift_minutes"] == -15.0 and got["solar_time_reference"] == "timestamp"
    real_run_utci_tiles(str(tmp_path), str(tmp_path), "2001-09-16")
    assert got["solar_time_shift_minutes"] is None
    with pytest.raises(TypeError):
        real_run_utci_tiles(str(tmp_path), str(tmp_path), "2001-09-16", solar_time_shift_minutes="-15")


def test_cli_flag(monkeypatch, tmp_path):
    import sys
    import solweig_gpu.cli as cli
    met = tmp_path / "met.txt"; met.write_text("x\n")
    seen = {}
    monkeypatch.setattr(cli, "thermal_comfort", lambda **k: seen.update(k))
    base = ["thermal_comfort", "--base_path", str(tmp_path), "--date", "2001-09-16", "--own_metfile", str(met)]
    monkeypatch.setattr(sys, "argv", base)
    cli.main()
    assert seen["solar_time_shift_minutes"] is None
    monkeypatch.setattr(sys, "argv", base + ["--solar_time_shift_minutes", "-15"])
    cli.main()
    assert seen["solar_time_shift_minutes"] == -15.0
    for bad in ("500", "nan", "abc"):
        monkeypatch.setattr(sys, "argv", base + ["--solar_time_shift_minutes", bad])
        with pytest.raises(SystemExit) as e:
            cli.main()
        assert e.value.code == 2


# (f) closure with the real forcing ---------------------------------------------------------
def _closure(path, loc, utc, shift):
    met = np.loadtxt(path, skiprows=1)
    _, alt, *_ = Solweig_2015a_metdata_noload(met, loc, utc, solar_time_shift_minutes=shift)
    _, _, _, info = select_radiation_components(met[:, 14], met[:, 21], met[:, 22], alt[0], "auto")
    return info


def test_abu_dhabi_closure_best_at_minus_15():
    if not os.path.isfile(AUH_FORCING):
        pytest.skip("Abu Dhabi forcing not available")
    res = {s: _closure(AUH_FORCING, AUH, 4.0, s) for s in (0, -15, -30)}
    best = res[-15]
    assert best["n_file"] == best["n_day"] and best["closure"] == 0
    assert best["max_closure_residual"] < 3.0
    for s in (0, -30):
        assert res[s]["max_closure_residual"] > 10.0
        assert best["max_closure_residual"] < res[s]["max_closure_residual"]


def test_phoenix_closure_0_vs_minus_30():
    if not os.path.isfile(PHX_FORCING):
        pytest.skip("Phoenix forcing not available")
    r0 = _closure(PHX_FORCING, PHX, -7.0, 0)
    r30 = _closure(PHX_FORCING, PHX, -7.0, -30)
    assert r0["n_file"] == r0["n_day"] == 15 and r0["max_closure_residual"] < 2.0
    assert r30["closure"] >= 7 and r30["max_closure_residual"] > 60


# (g) lookup helper -------------------------------------------------------------------------
@pytest.fixture
def table():
    if not os.path.isfile(SHIFT_TABLE):
        pytest.skip("solar_time_shift_by_city.csv not available")
    return SHIFT_TABLE


def test_lookup_real_table(table):
    assert lookup_solar_time_shift("Abu Dhabi, UAE", table_path=table) == -15.0
    assert lookup_solar_time_shift("Phoenix, United States", table_path=table) == 0.0
    assert lookup_solar_time_shift(csv_file="Phoenix,_United_States.csv", table_path=table) == 0.0
    with pytest.raises(ValueError, match="ambiguous"):
        lookup_solar_time_shift("Haikou, China", table_path=table)
    # NB: this Meteosat row's coordinates are Juba (4.85N 31.56E)
    assert lookup_solar_time_shift("Haikou, China", csv_file="Haikou,_China.csv", table_path=table) == -15.0
    assert lookup_solar_time_shift("Haikou, China", csv_file="Haikou,_China_2.csv", table_path=table) == 0.0
    with pytest.raises(ValueError, match="no row"):
        lookup_solar_time_shift("Atlantis", table_path=table)


def test_lookup_errors(tmp_path):
    with pytest.raises(ValueError):
        lookup_solar_time_shift("X")                       # no table
    p = tmp_path / "t.csv"
    p.write_text("City,csv_file,best_shift_min\nA,a.csv,-15\nA,a.csv,-15\nB,b.csv,0\nB,b2.csv,-30\n")
    assert lookup_solar_time_shift("A", table_path=p) == -15.0
    with pytest.raises(ValueError, match="ambiguous"):
        lookup_solar_time_shift("B", table_path=p)
    with pytest.raises(ValueError):
        lookup_solar_time_shift(table_path=p)
    p2 = tmp_path / "t2.csv"
    p2.write_text("\ufeff City , csv_file ,best_shift_min\n C , c.csv ,-30\nD,d.csv,-30\nD,d.csv,0\nE,e.csv,\nF,f.csv,500\n")
    assert lookup_solar_time_shift("C", table_path=p2) == -30.0          # BOM/whitespace stripped
    with pytest.raises(ValueError, match="conflicting"):
        lookup_solar_time_shift("D", table_path=p2)
    with pytest.raises(ValueError, match="invalid best_shift_min"):
        lookup_solar_time_shift("E", table_path=p2)
    with pytest.raises(ValueError):
        lookup_solar_time_shift("F", table_path=p2)                       # out of range
    bad = tmp_path / "bad.csv"; bad.write_text("City,shift\nA,1\n")
    with pytest.raises(ValueError, match="lacks"):
        lookup_solar_time_shift("A", table_path=bad)


def test_compute_utci_validates_before_io(tmp_path):
    import solweig_gpu.utci_process as up
    with pytest.raises(ValueError):
        up.compute_utci("nope.tif", "nope.tif", "nope.tif", "nope.tif", "nope.tif", None, None,
                        _met(), str(tmp_path), "0_0", "2001-06-27", solar_time_shift_minutes=999)
