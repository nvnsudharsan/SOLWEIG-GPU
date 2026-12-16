"""TRIAL: body posture ('standing'/'sitting') and absorptivity overrides."""
import inspect
import os

import numpy as np
import pytest

import solweig_gpu.utci_process as up
from solweig_gpu.utci_process import POSTURES, SITTING_HEIGHT_M, resolve_posture
from tests.test_met_radiation_components import tile  # noqa: F401  (module-scoped synthetic tile fixture)


# ---------------------------------------------------------------------------
# constants / validation
# ---------------------------------------------------------------------------
def test_standing_constants_are_pre_v2():
    b = resolve_posture()
    assert b == {"posture": "standing", "Fup": 0.06, "Fside": 0.22, "Fcyl": 0.28, "height": 1.1,
                 "absK": 0.7, "absL": 0.95}
    assert b["Fup"] is up.Fup and b["Fside"] is up.Fside and b["Fcyl"] is up.Fcyl


@pytest.mark.parametrize("posture", list(POSTURES))
def test_weights_sum_to_one(posture):
    b = POSTURES[posture]
    assert 2 * b["Fup"] + 4 * b["Fside"] == pytest.approx(1.0, abs=1e-12)


def test_sitting_constants():
    b = resolve_posture("sitting")
    assert b["Fup"] == b["Fside"] == 1.0 / 6.0
    assert b["Fcyl"] == 0.20
    assert b["height"] == SITTING_HEIGHT_M == pytest.approx(0.75)
    assert b["absK"] == 0.7 and b["absL"] == 0.95


def test_abs_overrides():
    b = resolve_posture("standing", human_abs_shortwave=0.65, human_abs_longwave=0.97)
    assert b["absK"] == 0.65 and b["absL"] == 0.97
    assert resolve_posture(human_abs_longwave=1)["absL"] == 1.0
    assert resolve_posture(human_abs_shortwave=np.float32(0.5))["absK"] == 0.5


@pytest.mark.parametrize("kw,exc", [
    ({"posture": "lying"}, ValueError), ({"posture": None}, ValueError),
    ({"human_abs_shortwave": 0}, ValueError), ({"human_abs_shortwave": 1.01}, ValueError),
    ({"human_abs_longwave": -0.5}, ValueError), ({"human_abs_longwave": float("nan")}, ValueError),
    ({"human_abs_shortwave": "0.7"}, TypeError), ({"human_abs_longwave": True}, TypeError),
])
def test_validation(kw, exc):
    with pytest.raises(exc):
        resolve_posture(**kw)


def test_compute_utci_validates_before_io(tmp_path):
    met = np.zeros((2, 24))
    with pytest.raises(ValueError):
        up.compute_utci("nope.tif", "nope.tif", "nope.tif", "nope.tif", "nope.tif", None, None, met,
                        str(tmp_path), "0_0", "2001-06-27", posture="lying")


# ---------------------------------------------------------------------------
# API / CLI pass-through
# ---------------------------------------------------------------------------
def test_thermal_comfort_and_run_utci_tiles_passthrough(monkeypatch, tmp_path):
    import solweig_gpu.solweig_gpu as sg
    real_run = sg.run_utci_tiles
    seen = {}
    monkeypatch.setattr(sg, "preprocess", lambda **k: "/nonexistent")
    monkeypatch.setattr(sg, "run_walls_aspect", lambda *a, **k: None)
    monkeypatch.setattr(sg, "calculate_svf", lambda *a, **k: None)
    monkeypatch.setattr(sg, "run_utci_tiles", lambda **k: seen.update(k))
    sg.thermal_comfort("/nonexistent", "2001-06-27", ERA_5_z0_find=False)
    assert seen["posture"] == "standing" and seen["human_abs_shortwave"] is None and seen["human_abs_longwave"] is None
    sg.thermal_comfort("/nonexistent", "2001-06-27", ERA_5_z0_find=False, posture="sitting",
                       human_abs_longwave=0.97)
    assert seen["posture"] == "sitting" and seen["human_abs_longwave"] == 0.97
    with pytest.raises(ValueError):
        sg.thermal_comfort("/nonexistent", "2001-06-27", ERA_5_z0_find=False, posture="Sitting")
    with pytest.raises(ValueError):
        sg.thermal_comfort("/nonexistent", "2001-06-27", ERA_5_z0_find=False, human_abs_shortwave=2)

    for sub in ("Building_DSM", "Trees", "DEM", "walls", "aspect", "metfiles"):
        os.makedirs(tmp_path / sub, exist_ok=True)
        if sub != "metfiles":
            (tmp_path / sub / f"{sub}_0_0.tif").write_bytes(b"")
    rows = ["%iy id it imin"] + [" ".join(["2001", "178", str(h), "30"] + ["-999"] * 20) for h in range(24)]
    (tmp_path / "metfiles" / "metfile_0_0.txt").write_text("\n".join(rows) + "\n")
    got = {}
    monkeypatch.setattr(up, "compute_utci", lambda *a, **k: got.update(k))
    real_run(str(tmp_path), str(tmp_path), "2001-06-27", posture="sitting", human_abs_shortwave=0.6)
    assert got["posture"] == "sitting" and got["human_abs_shortwave"] == 0.6 and got["human_abs_longwave"] is None
    real_run(str(tmp_path), str(tmp_path), "2001-06-27")
    assert got["posture"] == "standing"
    with pytest.raises(ValueError):
        real_run(str(tmp_path), str(tmp_path), "2001-06-27", posture="lying")


def test_cli(monkeypatch, tmp_path):
    import sys
    import solweig_gpu.cli as cli
    met = tmp_path / "met.txt"; met.write_text("x\n")
    seen = {}
    monkeypatch.setattr(cli, "thermal_comfort", lambda **k: seen.update(k))
    base = ["thermal_comfort", "--base_path", str(tmp_path), "--date", "2001-06-27", "--own_metfile", str(met)]
    monkeypatch.setattr(sys, "argv", base)
    cli.main()
    assert seen["posture"] == "standing" and seen["human_abs_shortwave"] is None and seen["human_abs_longwave"] is None
    monkeypatch.setattr(sys, "argv", base + ["--posture", "sitting", "--human_abs_shortwave", "0.65",
                                             "--human_abs_longwave", "0.97"])
    cli.main()
    assert seen["posture"] == "sitting" and seen["human_abs_shortwave"] == 0.65 and seen["human_abs_longwave"] == 0.97
    for bad in (["--posture", "lying"], ["--human_abs_longwave", "0"], ["--human_abs_shortwave", "x"]):
        monkeypatch.setattr(sys, "argv", base + bad)
        with pytest.raises(SystemExit) as e:
            cli.main()
        assert e.value.code == 2


# ---------------------------------------------------------------------------
# compute_utci on the synthetic tile
# ---------------------------------------------------------------------------
def _run(tile, name, monkeypatch, **kw):
    from osgeo import gdal
    from solweig_gpu.solweig import Solweig_2022a_calc as real
    sig = inspect.signature(real)
    calls = []

    def spy(*args, **kwargs):
        b = sig.bind(*args, **kwargs).arguments
        calls.append({k: b[k] for k in ("absK", "absL", "Fside", "Fup", "Fcyl", "first", "second", "cyl")})
        return real(*args, **kwargs)

    monkeypatch.setattr(up, "Solweig_2022a_calc", spy)
    out = tile["root"] / name
    os.makedirs(out)
    p = tile["paths"]
    up.compute_utci(p["dsm"], p["trees"], p["dem"], p["walls"], p["aspect"], None, None, tile["met_missing"].copy(),
                    str(out), "0_0", "2001-06-27", save_tmrt=True, save_shadow=True, save_kdown=True,
                    use_met_radiation_components="never", **kw)
    res = {k: gdal.Open(str(out / f"{k}_0_0.tif")).ReadAsArray() for k in ("UTCI", "TMRT", "Shadow", "Kdown")}
    return res, calls


def test_sitting_constants_reach_kernel_and_tmrt_changes(tile, monkeypatch):
    stand, c_stand = _run(tile, "p_standing", monkeypatch)
    sit, c_sit = _run(tile, "p_sitting", monkeypatch, posture="sitting")
    assert len(c_sit) == 24
    for c in c_stand:
        assert (c["absK"], c["absL"], c["Fside"], c["Fup"], c["Fcyl"]) == (0.7, 0.95, 0.22, 0.06, 0.28)
        assert float(c["first"]) == 1.0 and float(c["second"]) == 22.0
    for c in c_sit:
        assert (c["absK"], c["absL"]) == (0.7, 0.95)
        assert c["Fside"] == c["Fup"] == 1.0 / 6.0 and c["Fcyl"] == 0.20 and c["cyl"]
        assert float(c["first"]) == 1.0 and float(c["second"]) == round(SITTING_HEIGHT_M * 20)   # 15
    # geometry (shadows, Kdown) is posture independent
    assert np.array_equal(stand["Shadow"], sit["Shadow"])
    assert np.array_equal(stand["Kdown"], sit["Kdown"], equal_nan=True)
    # Tmrt differs; at the highest-sun hour sunlit open ground weighs more for a sitting person
    # (Fup 1/6 vs 0.06 on Kdown+Kup), so sitting Tmrt is higher there (qualitative check only)
    assert not np.array_equal(stand["TMRT"], sit["TMRT"])
    noon = int(np.argmax(tile["met_missing"][:, 14]))
    sunlit = stand["Shadow"][noon] == 1
    assert sunlit.any()
    assert np.nanmean(sit["TMRT"][noon][sunlit]) > np.nanmean(stand["TMRT"][noon][sunlit])



def test_abs_longwave_override_reaches_kernel(tile, monkeypatch):
    stand, _ = _run(tile, "p_standing_ref", monkeypatch)
    hi, calls = _run(tile, "p_standing_absl097", monkeypatch, human_abs_longwave=0.97, human_abs_shortwave=0.7)
    assert all((c["absK"], c["absL"]) == (0.7, 0.97) for c in calls)
    assert all((c["Fside"], c["Fup"], c["Fcyl"]) == (0.22, 0.06, 0.28) for c in calls)
    # a higher absL lowers the relative shortwave weight (absK/absL) -> lower Tmrt in the sun at noon
    noon = int(np.argmax(tile["met_missing"][:, 14]))
    sunlit = stand["Shadow"][noon] == 1
    assert np.nanmean(hi["TMRT"][noon][sunlit]) < np.nanmean(stand["TMRT"][noon][sunlit])


def test_coarse_pixel_guard(tmp_path):
    """round(20*h*scale) < 1 -> clear ValueError instead of an UnboundLocalError deep in gvf."""
    from osgeo import gdal, osr
    from solweig_gpu.walls_aspect import run_parallel_processing
    n = 6
    paths = {}
    for sub in ("Building_DSM", "DEM", "Trees"):
        os.makedirs(tmp_path / sub)
        p = str(tmp_path / sub / f"{sub}_0_0.tif")
        ds = gdal.GetDriverByName("GTiff").Create(p, n, n, 1, gdal.GDT_Float32)
        ds.SetGeoTransform((400000.0, 30.0, 0, 3713000.0, 0, -30.0))
        srs = osr.SpatialReference(); srs.ImportFromEPSG(32612)
        ds.SetProjection(srs.ExportToWkt())
        ds.GetRasterBand(1).WriteArray(np.full((n, n), 0.0 if sub == "Trees" else 340.0, dtype=np.float32))
        ds = None
        paths[sub] = p
    run_parallel_processing(str(tmp_path / "Building_DSM"), str(tmp_path / "walls"), str(tmp_path / "aspect"))
    w = str(tmp_path / "walls" / os.listdir(tmp_path / "walls")[0])
    a = str(tmp_path / "aspect" / os.listdir(tmp_path / "aspect")[0])
    met = np.zeros((2, 24)); met[:, 0] = 2001; met[:, 1] = 178; met[:, 2] = [11, 12]; met[:, 3] = 30
    os.makedirs(tmp_path / "out")
    with pytest.raises(ValueError, match="too coarse"):
        up.compute_utci(paths["Building_DSM"], paths["Trees"], paths["DEM"], w, a, None, None, met,
                        str(tmp_path / "out"), "0_0", "2001-06-27", posture="sitting")
