"""v2: solar_time_reference - evaluate the sun at the row timestamp ('timestamp') or half a
timestep earlier ('interval_end', original UMEP convention)."""
import datetime
import importlib.machinery
import importlib.util
import os

import numpy as np
import pytest

from solweig_gpu.sun_position import Solweig_2015a_metdata_noload, sun_position
from solweig_gpu.met_options import select_radiation_components

PHX = {"latitude": 33.55879688896179, "longitude": -112.139754362492, "altitude": 3.0}
DAL = {"latitude": 32.897493636226486, "longitude": -96.75991483383284, "altitude": 3.0}
TEST_DATA = os.environ.get("SOLWEIG_GPU_TEST_DATA", "")  # optional folder with real forcing files; tests skip without it
PHX_FORCING = os.path.join(TEST_DATA, "phoenix_pilot", "Phoenix_original_forcing.txt")
TMY = os.path.join(TEST_DATA, "UTCI_global (2)", "TMY")
DAL_TXT = os.path.join(TMY, "SOLWEIG_TXT", "Dallas.txt")
PHX_TXT = os.path.join(TMY, "SOLWEIG_TXT", "Phoenix, United States.txt")
PHX_CSV = os.path.join(TMY, "TMY_CSV", "Phoenix,_United_States.csv")


def _met(year=2001, doy=178, minute=30):
    m = np.full((24, 24), -999.0)
    m[:, 0] = year; m[:, 1] = doy; m[:, 2] = np.arange(24); m[:, 3] = minute
    return m


def _noaa_altitude(lat, lon, utc_offset, year, doy, hour, minute):
    """Independent NOAA (Spencer/Michalsky-type) solar altitude, accuracy ~0.1-0.2 deg."""
    is_leap = year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)
    ndays = 366 if is_leap else 365
    g = 2 * np.pi / ndays * (doy - 1 + (hour - 12) / 24.0 + minute / 1440.0)
    eot = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g)
                    - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    decl = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g)
            + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    tst = hour * 60 + minute + eot + 4 * lon - 60 * utc_offset
    ha = np.radians(tst / 4.0 - 180.0)
    la = np.radians(lat)
    cosz = np.sin(la) * np.sin(decl) + np.cos(la) * np.cos(decl) * np.cos(ha)
    return 90.0 - np.degrees(np.arccos(np.clip(cosz, -1, 1)))


def test_invalid_reference():
    with pytest.raises(ValueError):
        Solweig_2015a_metdata_noload(_met(), PHX, -7.0, solar_time_reference="midpoint")


def test_interval_end_is_default_and_bit_identical_to_pre_v2():
    import solweig_gpu
    orig_path = os.path.join(os.path.dirname(solweig_gpu.__file__), "sun_position.py.orig_2026-11-24")
    if not os.path.isfile(orig_path):
        pytest.skip("pre-v2 backup not available")
    loader = importlib.machinery.SourceFileLoader("solweig_gpu._sun_position_pre_v2", orig_path)
    spec = importlib.util.spec_from_loader(loader.name, loader)
    orig = importlib.util.module_from_spec(spec)
    loader.exec_module(orig)
    for met, loc, utc in ((_met(), PHX, -7.0), (_met(2001, 224), DAL, -6.0), (_met(2024, 60, 0), DAL, -5.0)):
        old = orig.Solweig_2015a_metdata_noload(met.copy(), loc, utc)
        new_default = Solweig_2015a_metdata_noload(met.copy(), loc, utc)
        new_explicit = Solweig_2015a_metdata_noload(met.copy(), loc, utc, solar_time_reference="interval_end")
        for a, b, c in zip(old, new_default, new_explicit):
            assert np.array_equal(a, b) and np.array_equal(a, c)


def test_timestamp_equals_sun_position_at_row_time():
    met = _met()
    _, alt, azi, zen, jday, leafon, dectime, altmax = Solweig_2015a_metdata_noload(
        met, PHX, -7.0, solar_time_reference="timestamp")
    for i in range(24):
        t = {"year": 2001, "month": 6, "day": 27, "hour": i, "min": 30, "sec": 0, "UTC": -7.0}
        sun = sun_position(t, PHX)
        z = float(np.asarray(sun["zenith"]).squeeze())
        if 89.0 < z <= 90.0:   # same clamp as Solweig_2015a_metdata_noload
            z = 89.0
        assert alt[0, i] == pytest.approx(90.0 - z, abs=1e-9)
        assert azi[0, i] == pytest.approx(float(np.asarray(sun["azimuth"]).squeeze()), abs=1e-9)
        # independent formula (NOAA series; ~0.3 deg error near the horizon, so check alt > 5 deg)
        ref = _noaa_altitude(PHX["latitude"], PHX["longitude"], -7.0, 2001, 178, i, 30)
        if ref > 5:
            assert alt[0, i] == pytest.approx(ref, abs=0.3)


def test_timestamp_shifts_only_geometry_by_half_step():
    met = _met()
    ie = Solweig_2015a_metdata_noload(met.copy(), PHX, -7.0, solar_time_reference="interval_end")
    ts = Solweig_2015a_metdata_noload(met.copy(), PHX, -7.0, solar_time_reference="timestamp")
    # interval_end at row hh:30 == sun at hh:00; timestamp of a met with imin=0 == sun at hh:00
    met0 = _met(minute=0)
    ts0 = Solweig_2015a_metdata_noload(met0, PHX, -7.0, solar_time_reference="timestamp")
    assert np.allclose(ie[1], ts0[1], atol=1e-6)
    # jday, leafon, dectime, altmax unchanged by the option
    for k in (0, 4, 5, 6, 7):
        assert np.array_equal(ie[k], ts[k])
    # morning sun higher, afternoon lower with 'timestamp' (30 min later)
    assert ts[1][0, 8] > ie[1][0, 8] and ts[1][0, 16] < ie[1][0, 16]


def test_noon_sanity():
    met = _met()
    _, alt, *_ = Solweig_2015a_metdata_noload(met, PHX, -7.0, solar_time_reference="timestamp")
    decl = 23.3  # 27 June
    assert alt[0].max() == pytest.approx(90.0 - (PHX["latitude"] - decl), abs=0.6)
    # Phoenix solar noon is ~12:30 MST, so the 12:30 row is the maximum
    assert int(np.argmax(alt[0])) == 12


def test_timestamp_matches_nsrdb_zenith():
    pd = pytest.importorskip("pandas")
    if not os.path.isfile(PHX_CSV):
        pytest.skip("NSRDB CSV not available")
    df = pd.read_csv(PHX_CSV, usecols=["timestamp_utc", "solar_zenith_deg"])
    ts = pd.to_datetime(df.timestamp_utc, utc=True)
    local = ts + pd.Timedelta(hours=-7)
    sel = (local.dt.dayofyear == 178)
    z_nsrdb = df.solar_zenith_deg[sel].to_numpy()
    _, alt, *_ = Solweig_2015a_metdata_noload(_met(), PHX, -7.0, solar_time_reference="timestamp")
    day = z_nsrdb < 85
    assert np.max(np.abs((90 - z_nsrdb[day]) - alt[0][day])) < 0.3


def _closure(path, loc, utc, ref):
    met = np.loadtxt(path, skiprows=1)
    _, alt, *_ = Solweig_2015a_metdata_noload(met, loc, utc, solar_time_reference=ref)
    _, _, _, info = select_radiation_components(met[:, 14], met[:, 21], met[:, 22], alt[0], "auto")
    return info


@pytest.mark.parametrize("path,loc,utc,n_day_ts", [
    (PHX_FORCING, PHX, -7.0, 15),
    (PHX_TXT, PHX, -7.0, 15),
    (DAL_TXT, DAL, -6.0, 13),   # Dallas in local standard time (CST, -6)
])
def test_auto_radiation_accepts_all_daytime_hours_with_timestamp(path, loc, utc, n_day_ts):
    if not os.path.isfile(path):
        pytest.skip(f"{path} not available")
    ts = _closure(path, loc, utc, "timestamp")
    assert ts["n_day"] == n_day_ts
    assert ts["n_file"] == ts["n_day"] and ts["closure"] == 0
    assert ts["max_closure_residual"] < 2.0
    ie = _closure(path, loc, utc, "interval_end")
    assert ie["closure"] >= 7 and ie["max_closure_residual"] > 60


# ---------------------------------------------------------------------------
# defaults through the API layers
# ---------------------------------------------------------------------------
def _make_preprocess_dir(root, metname):
    for sub in ("Building_DSM", "Trees", "DEM", "walls", "aspect", "metfiles"):
        os.makedirs(root / sub, exist_ok=True)
        if sub != "metfiles":
            (root / sub / f"{sub}_0_0.tif").write_bytes(b"")
    rows = ["%iy id it imin"] + [" ".join(["2001", "224", str(h), "30"] + ["-999"] * 20) for h in range(24)]
    (root / "metfiles" / metname).write_text("\n".join(rows) + "\n")


@pytest.mark.parametrize("metname,expected", [("metfile_0_0.txt", "timestamp"),
                                              ("metfile_0_0_2001-08-12.txt", "interval_end")])
def test_run_utci_tiles_default(tmp_path, monkeypatch, metname, expected):
    import solweig_gpu.utci_process as up
    from solweig_gpu.solweig_gpu import run_utci_tiles
    seen = {}
    monkeypatch.setattr(up, "compute_utci", lambda *a, **k: seen.update(k))
    _make_preprocess_dir(tmp_path, metname)
    run_utci_tiles(str(tmp_path), str(tmp_path), "2001-08-12")
    assert seen["solar_time_reference"] == expected
    run_utci_tiles(str(tmp_path), str(tmp_path), "2001-08-12", solar_time_reference="interval_end")
    assert seen["solar_time_reference"] == "interval_end"
    with pytest.raises(ValueError):
        run_utci_tiles(str(tmp_path), str(tmp_path), "2001-08-12", solar_time_reference="noon")


@pytest.mark.parametrize("use_own_met,expected", [(True, "timestamp"), (False, "interval_end")])
def test_thermal_comfort_default(monkeypatch, use_own_met, expected):
    import solweig_gpu.solweig_gpu as sg
    seen = {}
    monkeypatch.setattr(sg, "preprocess", lambda **k: "/nonexistent")
    monkeypatch.setattr(sg, "run_walls_aspect", lambda *a, **k: None)
    monkeypatch.setattr(sg, "calculate_svf", lambda *a, **k: None)
    monkeypatch.setattr(sg, "run_utci_tiles", lambda **k: seen.update(k))
    sg.thermal_comfort("/nonexistent", "2001-08-12", ERA_5_z0_find=False, use_own_met=use_own_met)
    assert seen["solar_time_reference"] == expected
    sg.thermal_comfort("/nonexistent", "2001-08-12", ERA_5_z0_find=False, use_own_met=use_own_met,
                       solar_time_reference="interval_end")
    assert seen["solar_time_reference"] == "interval_end"


def test_compute_utci_low_level_default_is_interval_end():
    import inspect
    import solweig_gpu.utci_process as up
    assert inspect.signature(up.compute_utci).parameters["solar_time_reference"].default == "interval_end"


def test_cli_flag(monkeypatch, tmp_path):
    import sys
    import solweig_gpu.cli as cli
    met = tmp_path / "met.txt"; met.write_text("x\n")
    seen = {}
    monkeypatch.setattr(cli, "thermal_comfort", lambda **k: seen.update(k))
    base = ["thermal_comfort", "--base_path", str(tmp_path), "--date", "2001-06-27", "--own_metfile", str(met)]
    monkeypatch.setattr(sys, "argv", base)
    cli.main()
    assert seen["solar_time_reference"] is None
    monkeypatch.setattr(sys, "argv", base + ["--solar_time_reference", "timestamp"])
    cli.main()
    assert seen["solar_time_reference"] == "timestamp"
