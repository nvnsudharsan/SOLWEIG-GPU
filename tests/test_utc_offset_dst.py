"""v2: UTC offset used for solar geometry; DST must not contaminate local-standard-time met files."""
import datetime
import os

import numpy as np
import pytest

from solweig_gpu.met_options import (
    civil_utc_offset_hours,
    resolve_utc_offset,
    standard_utc_offset_hours,
)

D = datetime.datetime


@pytest.mark.parametrize("tz,date,std,civil", [
    ("America/Chicago", D(2001, 8, 12), -6.0, -5.0),     # Dallas in August: DST active
    ("America/Chicago", D(2001, 1, 15), -6.0, -6.0),     # winter: no DST
    ("America/Phoenix", D(2001, 6, 27), -7.0, -7.0),     # Arizona: no DST
    ("Asia/Dubai", D(2001, 9, 16), 4.0, 4.0),            # Abu Dhabi
    ("Australia/Sydney", D(2001, 1, 15), 10.0, 11.0),    # southern-hemisphere DST
    ("Asia/Kolkata", D(2001, 6, 1), 5.5, 5.5),           # fractional offset
    ("Europe/Dublin", D(2001, 1, 15), 0.0, 0.0),         # tzdata negative-DST zone (winter)
    ("Europe/Dublin", D(2001, 7, 15), 0.0, 1.0),         # summer: IST = UTC+1
    ("America/Chicago", D(2001, 3, 11), -6.0, -6.0),     # 2001 DST began 1 April
    ("America/Chicago", D(2007, 3, 11), -6.0, -6.0),     # DST transition day (02:00); midnight still CST
])
def test_standard_vs_civil_offset(tz, date, std, civil):
    assert standard_utc_offset_hours(tz, date) == std
    assert civil_utc_offset_hours(tz, date) == civil


def test_resolve_precedence():
    tz, date = "America/Chicago", D(2001, 8, 12)
    # pre-v2 default: DST included
    assert resolve_utc_offset(tz, date)[0] == -5.0
    assert resolve_utc_offset(tz, date, met_time_is_standard=False)[0] == -5.0
    # standard time
    off, desc = resolve_utc_offset(tz, date, met_time_is_standard=True)
    assert off == -6.0 and "DST" in desc
    # explicit override wins over everything
    assert resolve_utc_offset(tz, date, met_time_is_standard=True, utc_offset_hours=-7)[0] == -7.0
    assert resolve_utc_offset(tz, date, met_time_is_standard=False, utc_offset_hours=3.5)[0] == 3.5
    assert resolve_utc_offset("America/Phoenix", D(2001, 6, 27), met_time_is_standard=True)[0] == -7.0


def test_old_behaviour_matches_original_expression():
    import pytz
    tz, date = "America/Chicago", D(2001, 8, 12)
    old = pytz.timezone(tz).localize(date).utcoffset().total_seconds() / 3600
    assert resolve_utc_offset(tz, date, met_time_is_standard=False)[0] == old


def test_invalid_override():
    with pytest.raises(ValueError):
        resolve_utc_offset("UTC", D(2001, 1, 1), utc_offset_hours=20)
    with pytest.raises(ValueError):
        resolve_utc_offset("UTC", D(2001, 1, 1), utc_offset_hours=float("nan"))


def test_solar_geometry_shifts_one_hour_with_dst():
    """With a DST offset the sun is 1 h late vs standard time (Dallas, 2001-08-12)."""
    from solweig_gpu.sun_position import Solweig_2015a_metdata_noload
    met = np.zeros((24, 24))
    met[:, 0] = 2001; met[:, 1] = 224; met[:, 2] = np.arange(24); met[:, 3] = 30
    loc = {"latitude": 32.8975, "longitude": -96.7599, "altitude": 3.0}
    _, alt_std, *_ = Solweig_2015a_metdata_noload(met, loc, -6.0)
    _, alt_dst, *_ = Solweig_2015a_metdata_noload(met, loc, -5.0)
    # hour h under DST equals hour h-1 under standard time
    assert np.allclose(alt_dst[0][8:20], alt_std[0][7:19], atol=0.05)
    assert np.argmax(alt_dst[0]) - np.argmax(alt_std[0]) == 1   # DST clock reads 1 h later


# ---------------------------------------------------------------------------
# Default resolution through the public API layers
# ---------------------------------------------------------------------------
def _make_preprocess_dir(root, metname):
    for sub in ("Building_DSM", "Trees", "DEM", "walls", "aspect", "metfiles"):
        os.makedirs(root / sub, exist_ok=True)
    for sub, prefix in (("Building_DSM", "Building_DSM"), ("Trees", "Trees"), ("DEM", "DEM"),
                        ("walls", "walls"), ("aspect", "aspect")):
        (root / sub / f"{prefix}_0_0.tif").write_bytes(b"")
    rows = ["%iy id it imin Q* QH QE Qs Qf Wind RH Td press rain Kdn snow ldown fcld wuh xsmd lai_hr Kdiff Kdir Wd"]
    for h in range(24):
        rows.append(" ".join(["2001", "224", str(h), "30"] + ["-999"] * 20))
    (root / "metfiles" / metname).write_text("\n".join(rows) + "\n")


@pytest.mark.parametrize("metname,exp_std,exp_date_source", [
    ("metfile_0_0.txt", True, "auto"),                       # own met (create_met_files)
    ("metfile_0_0_2001-08-12.txt", False, "selected_date"),  # ERA5/WRF (process_metfiles)
])
def test_run_utci_tiles_defaults(tmp_path, monkeypatch, metname, exp_std, exp_date_source):
    import solweig_gpu.utci_process as up
    from solweig_gpu.solweig_gpu import run_utci_tiles
    seen = {}
    monkeypatch.setattr(up, "compute_utci", lambda *a, **k: seen.update(k))
    _make_preprocess_dir(tmp_path, metname)
    run_utci_tiles(str(tmp_path), str(tmp_path), "2001-08-12")
    assert seen["met_time_is_standard"] is exp_std
    assert seen["date_source"] == exp_date_source
    assert seen["use_met_radiation_components"] == "auto"
    assert seen["utc_offset_hours"] is None
    # explicit values always win
    run_utci_tiles(str(tmp_path), str(tmp_path), "2001-08-12", met_time_is_standard=False,
                   utc_offset_hours=-6.0, date_source="selected_date", use_met_radiation_components="never")
    assert seen["met_time_is_standard"] is False and seen["utc_offset_hours"] == -6.0
    assert seen["date_source"] == "selected_date" and seen["use_met_radiation_components"] == "never"


@pytest.mark.parametrize("use_own_met,exp_std,exp_ds", [(True, True, "auto"), (False, False, "selected_date")])
def test_thermal_comfort_defaults(monkeypatch, use_own_met, exp_std, exp_ds):
    import solweig_gpu.solweig_gpu as sg
    seen = {}
    monkeypatch.setattr(sg, "preprocess", lambda **k: "/nonexistent")
    monkeypatch.setattr(sg, "run_walls_aspect", lambda *a, **k: None)
    monkeypatch.setattr(sg, "calculate_svf", lambda *a, **k: None)
    monkeypatch.setattr(sg, "run_utci_tiles", lambda **k: seen.update(k))
    sg.thermal_comfort("/nonexistent", "2001-08-12", ERA_5_z0_find=False, use_own_met=use_own_met)
    assert seen["met_time_is_standard"] is exp_std
    assert seen["date_source"] == exp_ds
    assert seen["use_met_radiation_components"] == "auto"
    with pytest.raises(ValueError):
        sg.thermal_comfort("/nonexistent", "2001-08-12", ERA_5_z0_find=False, use_met_radiation_components="x")


def test_cli_passes_new_flags(monkeypatch, tmp_path):
    import sys
    import solweig_gpu.cli as cli
    met = tmp_path / "met.txt"; met.write_text("x\n")
    seen = {}
    monkeypatch.setattr(cli, "thermal_comfort", lambda **k: seen.update(k))
    monkeypatch.setattr(sys, "argv", ["thermal_comfort", "--base_path", str(tmp_path), "--date", "2001-08-12",
                                      "--own_metfile", str(met), "--use_met_radiation_components", "never",
                                      "--utc_offset_hours", "-6", "--met_time_is_standard", "True",
                                      "--date_source", "met_file"])
    cli.main()
    assert seen["use_met_radiation_components"] == "never" and seen["utc_offset_hours"] == -6.0
    assert seen["met_time_is_standard"] is True and seen["date_source"] == "met_file"
    monkeypatch.setattr(sys, "argv", ["thermal_comfort", "--base_path", str(tmp_path), "--date", "2001-08-12",
                                      "--own_metfile", str(met)])
    cli.main()
    assert seen["use_met_radiation_components"] == "auto" and seen["met_time_is_standard"] is None
    assert seen["utc_offset_hours"] is None and seen["date_source"] == "auto"
