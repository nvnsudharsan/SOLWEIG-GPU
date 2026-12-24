"""Met-file Kdiff (DHI) / Kdir (DNI) are used when both are given; met date must match selected_date_str."""
import inspect
import os

import numpy as np
import pytest

from solweig_gpu.utci_process import MET_MISSING, check_met_date, met_radiation_rows


def _met(n=3):
    m = np.full((n, 24), -999.0)
    m[:, 0], m[:, 1], m[:, 2], m[:, 3] = 2001, 178, np.arange(n), 30
    return m


# ---------------------------------------------------------------------------
# which rows use the file values
# ---------------------------------------------------------------------------
def test_both_given_are_used():
    m = _met()
    m[:, 21], m[:, 22] = 100.0, 700.0
    assert met_radiation_rows(m).all()


@pytest.mark.parametrize("missing", [-999.0, -9999.0, np.nan])
def test_missing_values(missing):
    m = _met(4)
    m[:, 21], m[:, 22] = 100.0, 700.0
    m[0, 21] = missing           # only Kdir given
    m[1, 22] = missing           # only Kdiff given
    m[2, 21] = m[2, 22] = missing
    assert met_radiation_rows(m).tolist() == [False, False, False, True]


def test_default_files_use_nothing():
    """ERA5/WRF metfiles from the preprocessor have Kdiff = Kdir = -999: behaviour unchanged."""
    assert MET_MISSING == -999.0
    assert not met_radiation_rows(_met(24)).any()


def test_zero_values_count_as_given():
    m = _met()
    m[:, 21] = m[:, 22] = 0.0
    assert met_radiation_rows(m).all()


# ---------------------------------------------------------------------------
# date check
# ---------------------------------------------------------------------------
def test_date_matches():
    check_met_date(_met(), "2001-06-27")          # 2001 DOY 178


def test_date_mismatch_raises():
    with pytest.raises(ValueError, match="does not match"):
        check_met_date(_met(), "2001-06-28")


def test_year_mismatch_raises():
    with pytest.raises(ValueError, match="does not match"):
        check_met_date(_met(), "2020-06-26")       # also DOY 178, other year


def test_multi_day_file_checked_on_first_row():
    m = _met(48)
    m[24:, 1] = 179
    check_met_date(m, "2001-06-27")


# ---------------------------------------------------------------------------
# compute_utci on a tiny synthetic tile
# ---------------------------------------------------------------------------
N = 24
LAT, LON, UTC = 33.5588, -112.1398, -7.0   # Phoenix (no DST)


def _write(path, arr, gdal, osr):
    ds = gdal.GetDriverByName("GTiff").Create(path, N, N, 1, gdal.GDT_Float32)
    ds.SetGeoTransform((400000.0, 2.0, 0, 3713000.0, 0, -2.0))
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(32612)
    ds.SetProjection(srs.ExportToWkt())
    ds.GetRasterBand(1).WriteArray(arr.astype(np.float32))
    ds = None
    return path


def _met_rows():
    rows = []
    for h in range(24):
        rows.append([2001, 178, h, 0, -999, -999, -999, -999, -999, 2.0, 30.0, 25.0 + 10 * np.sin(np.pi * h / 24),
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
    dsm = dem.copy()
    dsm[8:14, 8:14] += 10.0
    paths = {
        "dsm": _write(str(root / "Building_DSM" / "Building_DSM_0_0.tif"), dsm, gdal, osr),
        "dem": _write(str(root / "DEM" / "DEM_0_0.tif"), dem, gdal, osr),
        "trees": _write(str(root / "Trees" / "Trees_0_0.tif"), np.zeros((N, N)), gdal, osr),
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
    met[:, 14] = np.where(day, dhi + dni * np.sin(np.radians(alt)), 0.0)
    met_given = met.copy()
    met_given[:, 21], met_given[:, 22] = dhi, dni
    noon = int(np.argmax(alt))
    met_given[noon - 2, 21] = -999.0        # only DNI given -> model split
    return {"root": root, "paths": paths, "met_missing": met, "met_given": met_given, "day": day, "noon": noon}


def _run(tile, met, out_name, monkeypatch, date="2001-06-27"):
    from osgeo import gdal
    import solweig_gpu.utci_process as up
    from solweig_gpu.solweig import Solweig_2022a_calc as real

    calls = []
    sig = inspect.signature(real)

    def spy(*args, **kwargs):
        b = sig.bind(*args, **kwargs).arguments
        calls.append((b[list(sig.parameters)[0]], b["onlyglobal"], float(b["radD"]), float(b["radI"])))
        return real(*args, **kwargs)

    monkeypatch.setattr(up, "Solweig_2022a_calc", spy)
    out = tile["root"] / out_name
    os.makedirs(out)
    p = tile["paths"]
    up.compute_utci(p["dsm"], p["trees"], p["dem"], p["walls"], p["aspect"], None, None, met, str(out), "0_0",
                    date, save_tmrt=True, save_kdown=True)
    arrs = {k: gdal.Open(str(out / f"{k}_0_0.tif")).ReadAsArray() for k in ("UTCI", "TMRT", "Kdown")}
    return arrs, calls


def test_compute_utci_missing_columns_unchanged(tile, monkeypatch):
    """-999 columns: every row onlyglobal = 1 with the original values, as before this change."""
    _, calls = _run(tile, tile["met_missing"], "o_missing", monkeypatch)
    assert len(calls) == 24
    assert all(c[1] == 1 for c in calls)
    assert all(c[2] == -999.0 and c[3] == -999.0 for c in calls)


def test_compute_utci_uses_given_values(tile, monkeypatch):
    a_miss, _ = _run(tile, tile["met_missing"], "o_missing2", monkeypatch)
    a_given, calls = _run(tile, tile["met_given"], "o_given", monkeypatch)
    met, day, noon = tile["met_given"], tile["day"], tile["noon"]
    expected = np.ones(24, bool)
    expected[noon - 2] = False
    onlyglobal = np.array([c[1] for c in calls])
    assert np.array_equal(onlyglobal == 0, expected)
    for i in np.flatnonzero(expected):
        assert calls[i][2] == pytest.approx(met[i, 21])
        assert calls[i][3] == pytest.approx(met[i, 22])
    # rows using the model split, and night rows, give the same result as before
    for i in range(24):
        if expected[i] and day[i]:
            continue
        for k in a_miss:
            assert np.array_equal(a_miss[k][i], a_given[k][i], equal_nan=True), (k, i)
    # daytime rows with file values change Kdown
    assert any(not np.array_equal(a_miss["Kdown"][i], a_given["Kdown"][i])
               for i in np.flatnonzero(expected & day))


def test_compute_utci_wrong_date_stops(tile, monkeypatch):
    with pytest.raises(ValueError, match="does not match"):
        _run(tile, tile["met_missing"], "o_wrongdate", monkeypatch, date="2001-06-28")
