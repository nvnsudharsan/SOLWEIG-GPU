"""v2: use of met-file Kdiff (DHI) / Kdir (DNI) instead of the GHI-based Reindl split."""
import inspect
import os

import numpy as np
import pytest

from solweig_gpu.met_options import (
    RAD_CLOSURE_ABS_TOL,
    select_radiation_components,
    format_radiation_summary,
)

# ---------------------------------------------------------------------------
# Pure selection logic
# ---------------------------------------------------------------------------
ALT = np.array([-10.0, 0.0, 5.0, 30.0, 60.0])  # two night steps (alt <= 0) + three day steps


def _consistent(alt, dni=700.0, dhi=100.0):
    ghi = dhi + dni * np.sin(np.radians(np.clip(alt, 0, None)))
    ghi = np.where(alt > 0, ghi, 0.0)
    return ghi, np.where(alt > 0, dhi, 0.0), np.where(alt > 0, dni, 0.0)


def test_never_uses_nothing():
    g, d, i = _consistent(ALT)
    use, _, _, info = select_radiation_components(g, d, i, ALT, "never")
    assert not use.any()
    assert info["n_file"] == 0 and info["n_estimate"] == 3 and info["n_night"] == 2


def test_auto_uses_valid_daytime_only():
    g, d, i = _consistent(ALT)
    use, _, _, info = select_radiation_components(g, d, i, ALT, "auto")
    assert use.tolist() == [False, False, True, True, True]
    assert info["n_file"] == 3 and info["n_estimate"] == 0
    assert "3 daytime step(s) use met-file" in format_radiation_summary(info)


def test_auto_falls_back_on_missing_nan_negative():
    g, d, i = _consistent(ALT)
    d[2] = -999.0          # missing DHI
    i[3] = np.nan          # NaN DNI
    d[4] = -50.0           # clearly negative (beyond NEGATIVE_TOL)
    use, _, _, info = select_radiation_components(g, d, i, ALT, "auto")
    assert not use.any()
    assert info["missing"] == 2 and info["negative"] == 1 and info["n_estimate"] == 3


def test_auto_missing_ghi_is_fallback():
    g, d, i = _consistent(ALT)
    g[4] = -999.0
    use, _, _, _ = select_radiation_components(g, d, i, ALT, "auto")
    assert use.tolist() == [False, False, True, True, False]


def test_auto_dhi_greater_than_ghi_rejected():
    g, d, i = _consistent(ALT)
    d[4] = g[4] * 1.2
    i[4] = 0.0
    use, _, _, info = select_radiation_components(g, d, i, ALT, "auto")
    assert not use[4] and info["dhi_gt_ghi"] == 1


def test_auto_closure_tolerance():
    g, d, i = _consistent(ALT)
    # 5 % error at alt=60 (zenith 30 < 75): accepted with 8 % rel tolerance
    i_ok = i.copy(); i_ok[4] *= 1.05
    use, _, _, _ = select_radiation_components(g, d, i_ok, ALT, "auto")
    assert use[4]
    # 30 % error in DNI: rejected
    i_bad = i.copy(); i_bad[4] *= 1.3
    use, _, _, info = select_radiation_components(g, d, i_bad, ALT, "auto")
    assert not use[4] and info["closure"] == 1
    # tiny absolute error at low sun is within the absolute floor
    i_low = i.copy(); i_low[2] += (RAD_CLOSURE_ABS_TOL * 0.9) / np.sin(np.radians(ALT[2]))
    use, _, _, _ = select_radiation_components(g, d, i_low, ALT, "auto")
    assert use[2]


def test_night_values_never_used_even_if_valid():
    alt = np.array([-5.0, -1.0])
    use, _, _, info = select_radiation_components([10.0, 10.0], [10.0, 10.0], [0.0, 0.0], alt, "always")
    assert not use.any() and info["n_night"] == 2


def test_always_raises_on_missing_and_warns_on_closure():
    g, d, i = _consistent(ALT)
    d2 = d.copy(); d2[3] = -999.0
    with pytest.raises(ValueError):
        select_radiation_components(g, d2, i, ALT, "always")
    # missing values at night are fine for 'always'
    d3 = d.copy(); d3[0] = -999.0
    use, _, _, _ = select_radiation_components(g, d3, i, ALT, "always")
    assert use.tolist() == [False, False, True, True, True]
    i_bad = i.copy(); i_bad[4] *= 1.5
    with pytest.warns(RuntimeWarning):
        use, _, _, _ = select_radiation_components(g, d, i_bad, ALT, "always")
    assert use[4]


def test_tiny_negative_offsets_are_zeroed():
    alt = np.array([2.0, 40.0])
    g = np.array([-2.0, 500.0]); d = np.array([-1.0, 100.0]); i = np.array([-3.0, 400.0 / np.sin(np.radians(40))])
    use, d_used, i_used, info = select_radiation_components(g, d, i, alt, "always")
    assert use.tolist() == [True, True] and info["negative"] == 0
    assert d_used[0] == 0.0 and i_used[0] == 0.0 and d_used[1] == 100.0


def test_zero_filled_columns_treated_as_missing():
    g, d, i = _consistent(ALT)
    use, _, _, info = select_radiation_components(g, np.zeros(5), np.zeros(5), ALT, "auto")
    assert not use.any() and info.get("zero_filled") and info["missing"] == 3
    with pytest.raises(ValueError):
        select_radiation_components(g, np.zeros(5), np.zeros(5), ALT, "always")


def test_used_values_unchanged_when_not_used_and_dhi_capped():
    g, d, i = _consistent(ALT)
    d[0] = -999.0                       # night, untouched
    d[4] = g[4] * 1.03; i[4] = 0.0      # DHI slightly > GHI but within tolerance... closure ok
    use, d_used, i_used, _ = select_radiation_components(g, d, i, ALT, "auto")
    assert d_used[0] == -999.0
    assert use[4] and d_used[4] == g[4]  # capped at GHI as in the Reindl path
    _, d_never, i_never, _ = select_radiation_components(g, d, i, ALT, "never")
    assert np.array_equal(d_never, d) and np.array_equal(i_never, i)


def test_invalid_mode():
    with pytest.raises(ValueError):
        select_radiation_components([1.0], [1.0], [1.0], [10.0], "sometimes")


# ---------------------------------------------------------------------------
# compute_utci integration on a tiny synthetic tile
# ---------------------------------------------------------------------------
N = 24
LAT, LON, UTC = 33.5588, -112.1398, -7.0   # Phoenix (no DST)


def _write(path, arr, gdal, osr):
    ds = gdal.GetDriverByName("GTiff").Create(path, N, N, 1, gdal.GDT_Float32)
    ds.SetGeoTransform((400000.0, 2.0, 0, 3713000.0, 0, -2.0))
    srs = osr.SpatialReference(); srs.ImportFromEPSG(32612)
    ds.SetProjection(srs.ExportToWkt())
    ds.GetRasterBand(1).WriteArray(arr.astype(np.float32))
    ds = None
    return path


def _met_rows(year=2001, doy=178):
    rows = []
    for h in range(24):
        rows.append([year, doy, h, 30, -999, -999, -999, -999, -999, 2.0, 30.0, 25.0 + 10 * np.sin(np.pi * h / 24),
                     96.5, -999, 0.0, -999, -999, -999, -999, -999, -999, -999.0, -999.0, 180.0])
    return np.array(rows, dtype=float)


@pytest.fixture(scope="module")
def tile(tmp_path_factory):
    gdal = pytest.importorskip("osgeo.gdal")
    from osgeo import osr
    from solweig_gpu.sun_position import Solweig_2015a_metdata_noload
    from solweig_gpu.walls_aspect import run_parallel_processing

    root = tmp_path_factory.mktemp("tile")
    for sub in ("Building_DSM", "DEM", "Trees"):
        os.makedirs(root / sub)
    dem = np.full((N, N), 340.0)
    dsm = dem.copy(); dsm[8:14, 8:14] += 10.0
    trees = np.zeros((N, N))
    paths = {
        "dsm": _write(str(root / "Building_DSM" / "Building_DSM_0_0.tif"), dsm, gdal, osr),
        "dem": _write(str(root / "DEM" / "DEM_0_0.tif"), dem, gdal, osr),
        "trees": _write(str(root / "Trees" / "Trees_0_0.tif"), trees, gdal, osr),
    }
    run_parallel_processing(str(root / "Building_DSM"), str(root / "walls"), str(root / "aspect"))
    paths["walls"] = str(root / "walls" / os.listdir(root / "walls")[0])
    paths["aspect"] = str(root / "aspect" / os.listdir(root / "aspect")[0])

    met = _met_rows()
    _, alt, *_ = Solweig_2015a_metdata_noload(met, {"latitude": LAT, "longitude": LON, "altitude": 3.0}, UTC)
    alt = alt[0]
    day = alt > 0
    dni = np.where(day, 750.0, 0.0)
    dhi = np.where(day, 90.0, 0.0)
    met[:, 14] = np.where(day, dhi + dni * np.sin(np.radians(alt)), 0.0)   # closed GHI
    met_valid = met.copy(); met_valid[:, 21] = dhi; met_valid[:, 22] = dni
    noon = int(np.argmax(alt))
    met_valid[noon - 2, 21] = -999.0       # missing -> estimate
    met_valid[noon + 2, 22] *= 1.5         # closure failure -> estimate
    return {"root": root, "paths": paths, "met_missing": met, "met_valid": met_valid,
            "day": day, "noon": noon}


def _run(tile, met, out_name, mode, monkeypatch):
    from osgeo import gdal
    import solweig_gpu.utci_process as up
    calls = []
    from solweig_gpu.solweig import Solweig_2022a_calc as real  # not up.<name>: may already be a spy
    sig = inspect.signature(real)

    def spy(*args, **kwargs):
        b = sig.bind(*args, **kwargs).arguments
        names = list(sig.parameters)
        calls.append((b[names[0]], b["onlyglobal"], float(b["radD"]), float(b["radI"])))
        return real(*args, **kwargs)

    monkeypatch.setattr(up, "Solweig_2022a_calc", spy)
    out = tile["root"] / out_name
    os.makedirs(out)
    p = tile["paths"]
    up.compute_utci(p["dsm"], p["trees"], p["dem"], p["walls"], p["aspect"], None, None, met, str(out), "0_0",
                    "2001-06-27", save_tmrt=True, save_kdown=True, use_met_radiation_components=mode)
    arrs = {k: gdal.Open(str(out / f"{k}_0_0.tif")).ReadAsArray() for k in ("UTCI", "TMRT", "Kdown")}
    return arrs, calls


def test_compute_utci_never_vs_auto_with_missing_columns_identical(tile, monkeypatch):
    a_never, calls_never = _run(tile, tile["met_missing"], "o_never", "never", monkeypatch)
    a_auto, calls_auto = _run(tile, tile["met_missing"], "o_auto_missing", "auto", monkeypatch)
    assert all(c[1] == 1 for c in calls_never)
    assert all(c[1] == 1 for c in calls_auto)          # -999 columns -> fallback everywhere
    for k in a_never:
        assert np.array_equal(a_never[k], a_auto[k], equal_nan=True), k


def test_compute_utci_auto_uses_file_values_per_timestep(tile, monkeypatch):
    a_never, _ = _run(tile, tile["met_valid"], "o_never_valid", "never", monkeypatch)
    a_auto, calls = _run(tile, tile["met_valid"], "o_auto_valid", "auto", monkeypatch)
    day, noon, met = tile["day"], tile["noon"], tile["met_valid"]
    expected_file = day.copy()
    expected_file[noon - 2] = False
    expected_file[noon + 2] = False
    onlyglobal = np.array([c[1] for c in calls])
    assert len(calls) == 24 and [c[0] for c in calls] == list(range(24))
    assert np.array_equal(onlyglobal == 0, expected_file)
    # radD/radI handed to the model are the file's DHI/DNI on those steps
    for i in np.flatnonzero(expected_file):
        assert calls[i][2] == pytest.approx(met[i, 21])
        assert calls[i][3] == pytest.approx(met[i, 22])
    # fallback / night steps are unchanged w.r.t. 'never'; file steps differ in Kdown
    for i in range(24):
        if expected_file[i]:
            continue
        for k in a_never:
            assert np.array_equal(a_never[k][i], a_auto[k][i], equal_nan=True), (k, i)
    assert any(not np.array_equal(a_never["Kdown"][i], a_auto["Kdown"][i]) for i in np.flatnonzero(expected_file))


def test_compute_utci_never_bit_identical_to_pre_v2(tile, monkeypatch):
    """Golden check against the pre-v2 module kept as utci_process.py.orig_2026-11-24."""
    import importlib.machinery
    import importlib.util
    from osgeo import gdal
    import solweig_gpu
    orig_path = os.path.join(os.path.dirname(solweig_gpu.__file__), "utci_process.py.orig_2026-11-24")
    if not os.path.isfile(orig_path):
        pytest.skip("pre-v2 backup not available")
    loader = importlib.machinery.SourceFileLoader("solweig_gpu._utci_process_pre_v2", orig_path)
    spec = importlib.util.spec_from_loader(loader.name, loader)
    orig = importlib.util.module_from_spec(spec)
    loader.exec_module(orig)
    p = tile["paths"]
    res = {}
    for name, mod, kw in (("o_pre_v2", orig, {}), ("o_v2_never", None, {"use_met_radiation_components": "never"}),
                          ("o_v2_never_ie", None, {"use_met_radiation_components": "never",
                                                   "solar_time_reference": "interval_end",
                                                   "met_time_is_standard": False, "date_source": "selected_date"}),
                          ("o_v2_never_shift_none", None, {"use_met_radiation_components": "never",
                                                           "solar_time_shift_minutes": None}),
                          ("o_v2_never_shift_m30", None, {"use_met_radiation_components": "never",
                                                          "solar_time_shift_minutes": -30}),
                          ("o_v2_never_standing", None, {"use_met_radiation_components": "never",
                                                         "posture": "standing", "human_abs_shortwave": None,
                                                         "human_abs_longwave": None})):
        import solweig_gpu.utci_process as up
        mod = mod or up
        out = tile["root"] / name
        os.makedirs(out)
        mod.compute_utci(p["dsm"], p["trees"], p["dem"], p["walls"], p["aspect"], None, None,
                         tile["met_valid"].copy(), str(out), "0_0", "2001-06-27",
                         save_tmrt=True, save_kdown=True, save_kup=True, **kw)
        res[name] = {}
        for k in ("UTCI", "TMRT", "Kdown", "Kup"):
            ds = gdal.Open(str(out / f"{k}_0_0.tif"))
            res[name][k] = (ds.ReadAsArray(), [ds.GetRasterBand(b + 1).GetMetadata() for b in range(ds.RasterCount)])
            ds = None
    for other in ("o_v2_never", "o_v2_never_ie", "o_v2_never_shift_none", "o_v2_never_shift_m30",
                  "o_v2_never_standing"):
        for k in res["o_pre_v2"]:
            assert np.array_equal(res["o_pre_v2"][k][0], res[other][k][0], equal_nan=True), (other, k)
            assert res["o_pre_v2"][k][1] == res[other][k][1], (other, k)


@pytest.mark.parametrize("shift", [None, -15.0])
def test_compute_utci_timestamp_geometry_and_closure(tile, monkeypatch, shift):
    """'timestamp' passes the row-time sun to the kernel and the closure check uses the same altitude."""
    import inspect as _inspect
    import solweig_gpu.utci_process as up
    from solweig_gpu.solweig import Solweig_2022a_calc as real
    from solweig_gpu.sun_position import Solweig_2015a_metdata_noload
    sig = _inspect.signature(real)
    seen = []

    def spy(*args, **kwargs):
        b = sig.bind(*args, **kwargs).arguments
        seen.append((float(b["altitude"]), float(b["azimuth"]), float(b["zen"]), b["onlyglobal"]))
        return real(*args, **kwargs)

    monkeypatch.setattr(up, "Solweig_2022a_calc", spy)
    geo = {}

    def geo_spy(*args, **kwargs):
        r = Solweig_2015a_metdata_noload(*args, **kwargs)
        geo["loc"], geo["utc"], geo["ref"] = args[1], args[2], kwargs.get("solar_time_reference")
        geo["shift"] = kwargs.get("solar_time_shift_minutes")
        return r

    monkeypatch.setattr(up, "Solweig_2015a_metdata_noload", geo_spy)
    # build forcing that closes exactly with the row-time sun (tile-centre location)
    met = tile["met_missing"].copy()
    _, alt, azi, zen, *_ = Solweig_2015a_metdata_noload(
        met, {"latitude": LAT, "longitude": LON, "altitude": 3.0}, UTC, solar_time_reference="timestamp",
        solar_time_shift_minutes=shift)
    alt = alt[0]; day = alt > 0
    met[:, 21] = np.where(day, 90.0, 0.0); met[:, 22] = np.where(day, 750.0, 0.0)
    met[:, 14] = np.where(day, 90.0 + 750.0 * np.sin(np.radians(alt)), 0.0)
    out = tile["root"] / f"o_timestamp_{shift}"; os.makedirs(out)
    p = tile["paths"]
    up.compute_utci(p["dsm"], p["trees"], p["dem"], p["walls"], p["aspect"], None, None, met, str(out), "0_0",
                    "2001-06-27", use_met_radiation_components="auto", solar_time_reference="timestamp",
                    solar_time_shift_minutes=shift)
    assert geo["ref"] == "timestamp" and geo["shift"] == shift
    _, alt, azi, zen, *_ = Solweig_2015a_metdata_noload(met, geo["loc"], geo["utc"], solar_time_reference="timestamp",
                                                        solar_time_shift_minutes=shift)
    alt = alt[0]
    assert np.array_equal(alt > 0, day)
    assert np.allclose([c[0] for c in seen], alt)
    assert np.allclose([c[1] for c in seen], azi[0])
    assert np.allclose([c[2] for c in seen], zen[0])
    assert np.array_equal(np.array([c[3] for c in seen]) == 0, day)   # every daytime step uses file values
