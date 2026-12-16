#SOLWEIG-GPU: GPU-accelerated SOLWEIG model for urban thermal comfort simulation
#Copyright (C) 2022–2025 Harsh Kamath and Naveen Sudharsan
#
#This program is free software: you can redistribute it and/or modify
#it under the terms of the GNU General Public License as published by
#the Free Software Foundation, either version 3 of the License, or
#(at your option) any later version.
"""
Helpers for interpreting meteorological forcing files (v2 additions).

Pure numpy / stdlib code (no GPU, no GDAL) so it can be unit tested quickly:

* :func:`select_radiation_components` - per-timestep decision whether the
  file's measured diffuse (Kdiff, DHI) and direct-normal (Kdir, DNI) irradiance
  are used instead of the Reindl GHI-based split.
* :func:`resolve_utc_offset` - UTC offset used for the solar geometry, with an
  option to drop the daylight-saving component (met files in local standard time).
* :func:`resolve_simulation_date` - which calendar date drives the timezone
  offset and output timestamps (met-file iy/id vs ``selected_date_str``).
"""
import datetime
import os
import re
import warnings

import numpy as np

# --------------------------------------------------------------------------
# Met-file column indices (0-based, UMEP/SUEWS layout)
# --------------------------------------------------------------------------
COL_YEAR = 0      # iy
COL_DOY = 1       # id
COL_HOUR = 2      # it
COL_MIN = 3       # imin
COL_KDN = 14      # global horizontal irradiance, GHI (W/m2)
COL_KDIFF = 21    # diffuse horizontal irradiance, DHI (W/m2)
COL_KDIR = 22     # direct normal irradiance, DNI (W/m2)

MISSING_VALUE = -999.0
#: Values <= this are treated as missing (UMEP uses -999).
MISSING_THRESHOLD = -998.0

# --------------------------------------------------------------------------
# Radiation component validity rules (per timestep, daytime only)
# --------------------------------------------------------------------------
RADIATION_COMPONENT_MODES = ("auto", "always", "never")

#: Closure |GHI - (DHI + DNI*sin(alt))| must be <= max(ABS, REL*GHI).
#: Relative tolerances follow the BSRN "comparison" test (Long & Shi 2008):
#: 8 % for solar zenith < 75 deg, 15 % for 75 <= zenith < 90 deg.
RAD_CLOSURE_REL_TOL = 0.08
RAD_CLOSURE_REL_TOL_LOW_SUN = 0.15
RAD_CLOSURE_LOW_SUN_ZENITH_DEG = 75.0
#: Absolute floor of the closure tolerance (W/m2), avoids rejecting tiny values
#: near sunrise/sunset where relative errors are meaningless.
RAD_CLOSURE_ABS_TOL = 20.0
#: DHI must satisfy DHI <= GHI*(1 + DIFFUSE_RATIO_TOL) + DIFFUSE_ABS_TOL
#: (BSRN diffuse-ratio test uses DHI/GHI < 1.05 for zenith < 75 deg).
DIFFUSE_RATIO_TOL = 0.05
DIFFUSE_ABS_TOL = 5.0
#: Small negative irradiances (sensor/thermal offsets, e.g. -2 W/m2 at sunrise) down to
#: -NEGATIVE_TOL are treated as 0 instead of invalid.
NEGATIVE_TOL = 5.0
#: Summary prints a [WARNING] when more than this fraction of daytime steps fail closure.
CLOSURE_WARN_FRACTION = 0.25


def _is_missing(x):
    x = np.asarray(x, dtype=float)
    return ~np.isfinite(x) | (x <= MISSING_THRESHOLD)


def select_radiation_components(radG, radD, radI, altitude_deg, mode="auto"):
    """
    Decide per timestep whether the met-file DHI (Kdiff) and DNI (Kdir) are used.

    Args:
        radG, radD, radI: 1-D arrays (GHI, DHI, DNI in W/m2), one value per timestep.
        altitude_deg: 1-D array of the solar altitude (degrees) **as used by the model**
            (``altitude[0]`` from ``Solweig_2015a_metdata_noload``).
        mode: ``"never"`` - never use file components (exact pre-v2 behaviour);
            ``"auto"`` - use them for a daytime timestep only if they pass all checks,
            otherwise fall back to the GHI-based Reindl estimate;
            ``"always"`` - use them for every daytime timestep; raise ``ValueError``
            if any daytime value is missing/NaN/negative, only warn on failed
            consistency (DHI>GHI, closure) checks.

    Returns:
        (use_file, radD_used, radI_used, info): ``use_file`` is a bool numpy array
        (True -> pass ``onlyglobal=0`` for that timestep). ``radD_used``/``radI_used``
        equal the inputs except on ``use_file`` steps, where values in
        [-NEGATIVE_TOL, 0) are set to 0 and DHI is capped at GHI (as the Reindl path does).
        ``info`` is a dict of counts. Night timesteps (altitude <= 0, the model's night
        branch) are always False.

    Notes:
        The closure check uses the altitude the model actually uses, i.e. the sun at the time
        set by ``solar_time_reference`` / ``solar_time_shift_minutes`` (with the original
        'interval_end' default, ``it:imin - dt/2``). If that time does not match the time the
        irradiances refer to, closure fails at low/medium sun even for perfect data.
    """
    if mode not in RADIATION_COMPONENT_MODES:
        raise ValueError(
            f"use_met_radiation_components must be one of {RADIATION_COMPONENT_MODES}, got {mode!r}"
        )
    radG = np.asarray(radG, dtype=float).ravel()
    radD = np.asarray(radD, dtype=float).ravel()
    radI = np.asarray(radI, dtype=float).ravel()
    alt = np.asarray(altitude_deg, dtype=float).ravel()
    n = alt.shape[0]
    if not (radG.shape[0] == radD.shape[0] == radI.shape[0] == n):
        raise ValueError("radG, radD, radI and altitude must have the same length")

    day = alt > 0.0  # same test as the daytime branch in Solweig_2022a_calc
    info = {"mode": mode, "n_total": int(n), "n_day": int(day.sum()), "n_night": int((~day).sum()),
            "n_file": 0, "n_estimate": 0, "missing": 0, "negative": 0,
            "dhi_gt_ghi": 0, "closure": 0}

    radD_in, radI_in = radD.copy(), radI.copy()
    if mode == "never":
        info["n_estimate"] = info["n_day"]
        return np.zeros(n, dtype=bool), radD_in, radI_in, info

    with np.errstate(invalid="ignore"):
        missing = _is_missing(radD) | _is_missing(radI) | _is_missing(radG)
        # tiny negative offsets -> 0
        radG = np.where(~missing & (radG < 0) & (radG >= -NEGATIVE_TOL), 0.0, radG)
        radD = np.where(~missing & (radD < 0) & (radD >= -NEGATIVE_TOL), 0.0, radD)
        radI = np.where(~missing & (radI < 0) & (radI >= -NEGATIVE_TOL), 0.0, radI)
        # zero-filled component columns (DHI == DNI == 0 on every daytime step although
        # GHI > 0 somewhere) are placeholders, not data -> treat as missing
        if np.any(day & ~missing & (radG > 0)) and np.all((radD[day & ~missing] == 0) & (radI[day & ~missing] == 0)):
            missing = missing | day
            info["zero_filled"] = True
        negative = ~missing & ((radD < 0) | (radI < 0) | (radG < 0))
        ok_values = ~missing & ~negative
        dhi_gt_ghi = ok_values & (radD > radG * (1.0 + DIFFUSE_RATIO_TOL) + DIFFUSE_ABS_TOL)
        sin_alt = np.sin(np.radians(alt))
        residual = np.abs(radG - (radD + radI * sin_alt))
        rel = np.where(90.0 - alt < RAD_CLOSURE_LOW_SUN_ZENITH_DEG,
                       RAD_CLOSURE_REL_TOL, RAD_CLOSURE_REL_TOL_LOW_SUN)
        tol = np.maximum(RAD_CLOSURE_ABS_TOL, rel * np.where(ok_values, radG, 0.0))
        closure_bad = ok_values & ~(residual <= tol)

    info["missing"] = int((day & missing).sum())
    info["negative"] = int((day & negative).sum())
    info["dhi_gt_ghi"] = int((day & dhi_gt_ghi).sum())
    info["closure"] = int((day & closure_bad & ~dhi_gt_ghi).sum())
    info["max_closure_residual"] = float(np.max(residual[day & ok_values])) if np.any(day & ok_values) else float("nan")

    if mode == "always":
        bad = day & (missing | negative)
        if bad.any():
            idx = np.flatnonzero(bad)
            raise ValueError(
                "use_met_radiation_components='always' but Kdiff/Kdir (or Kdn) are missing, NaN or "
                f"negative at daytime timestep index(es) {idx.tolist()}"
            )
        if (day & (dhi_gt_ghi | closure_bad)).any():
            warnings.warn(
                "use_met_radiation_components='always': "
                f"{info['dhi_gt_ghi']} daytime step(s) have DHI > GHI and {info['closure']} fail the "
                "GHI = DHI + DNI*sin(alt) closure check; file values are used anyway.",
                RuntimeWarning, stacklevel=2)
        use_file = day.copy()
    else:  # auto
        use_file = day & ok_values & ~dhi_gt_ghi & ~closure_bad

    info["n_file"] = int(use_file.sum())
    info["n_estimate"] = int((day & ~use_file).sum())
    radD_used = np.where(use_file, np.minimum(radD, np.where(radG >= 0, radG, radD)), radD_in)
    radI_used = np.where(use_file, radI, radI_in)
    return use_file, radD_used, radI_used, info


def format_radiation_summary(info):
    """One-line [INFO] summary of :func:`select_radiation_components` output."""
    s = (f"[INFO] Radiation components (use_met_radiation_components={info['mode']}): "
         f"{info['n_file']} daytime step(s) use met-file Kdiff/Kdir, "
         f"{info['n_estimate']} use the GHI-based estimate (Reindl), {info['n_night']} night step(s)")
    if info["mode"] != "never":
        s += (f"; rejected: missing={info['missing']}, negative={info['negative']}, "
              f"DHI>GHI={info['dhi_gt_ghi']}, closure={info['closure']}")
        r = info.get("max_closure_residual", float("nan"))
        if np.isfinite(r):
            s += f"; max |GHI-(DHI+DNI*sin(alt))| = {r:.1f} W/m2"
        if info.get("zero_filled"):
            s += "; Kdiff/Kdir columns are all zero in daytime -> treated as missing"
        if info["n_day"] and info["closure"] > CLOSURE_WARN_FRACTION * info["n_day"]:
            s += ("\n[WARNING] Many daytime steps fail the radiation closure check. Typical cause: the "
                  "met timestamps mark instantaneous values (e.g. NSRDB at hh:30) while SOLWEIG evaluates "
                  "the sun half a timestep earlier, or the UTC offset/DST is wrong. File and estimated "
                  "components are mixed hour by hour.")
    return s


# --------------------------------------------------------------------------
# UTC offset / DST
# --------------------------------------------------------------------------
def standard_utc_offset_hours(timezone_name, date):
    """
    UTC offset in hours of the zone's local **standard** time (no DST) in the year of
    ``date`` (evaluated at 12:00 local to avoid DST-transition gaps at midnight).

    Computed as the minimum civil offset on the date itself and on 15 Jan / 15 Jul of
    the same year. This is robust to zones whose tzdata uses *negative* DST in winter
    (Europe/Dublin: pytz reports dst=-1 h in January, so ``utcoffset - dst`` would give
    +1 h). Caveat: zones with non-standard rules (e.g. Africa/Casablanca, offset 0 during
    Ramadan) or that changed their standard offset during the year should use an
    explicit ``utc_offset_hours``.
    """
    import pytz
    tz = pytz.timezone(timezone_name)
    d = date.date() if isinstance(date, datetime.datetime) else date
    offs = []
    for (m, dd) in ((d.month, d.day), (1, 15), (7, 15)):
        local = tz.localize(datetime.datetime(d.year, m, dd, 12, 0), is_dst=False)
        offs.append(local.utcoffset().total_seconds() / 3600.0)
    return min(offs)


def civil_utc_offset_hours(timezone_name, date_midnight):
    """Pre-v2 behaviour: offset (incl. DST) of ``tz.localize(<naive midnight datetime>)``."""
    import pytz
    tz = pytz.timezone(timezone_name)
    return tz.localize(date_midnight).utcoffset().total_seconds() / 3600.0


def resolve_utc_offset(timezone_name, date_midnight, met_time_is_standard=False, utc_offset_hours=None):
    """
    UTC offset used for the solar geometry.

    Precedence: explicit ``utc_offset_hours`` > ``met_time_is_standard=True`` (zone's
    standard offset, no DST) > pre-v2 behaviour (civil offset incl. DST at midnight of
    ``date_midnight``). One offset is used for the whole met file, so a file spanning a
    DST transition is only correct with standard time (or an explicit offset).

    Returns:
        (offset_hours, description)
    """
    if utc_offset_hours is not None:
        off = float(utc_offset_hours)
        if not np.isfinite(off) or not -14.0 <= off <= 14.0:
            raise ValueError(f"utc_offset_hours must be within [-14, 14], got {utc_offset_hours!r}")
        return off, "explicit utc_offset_hours override"
    if met_time_is_standard:
        off = standard_utc_offset_hours(timezone_name, date_midnight)
        civil = civil_utc_offset_hours(timezone_name, date_midnight)
        desc = "local standard time (DST ignored)"
        if civil != off:
            desc += f"; civil offset incl. DST would be {civil:+g} h"
            print(f"[WARNING] {timezone_name} observes DST on {date_midnight.date().isoformat()}: using the "
                  f"STANDARD offset {off:+g} h, not {civil:+g} h, because met times are assumed to be local "
                  "standard time (met_time_is_standard=True). If your met file is in civil/DST time (e.g. an "
                  "ERA5-derived metfile reused as own met), pass met_time_is_standard=False or utc_offset_hours.")
        return off, desc
    return civil_utc_offset_hours(timezone_name, date_midnight), "civil time incl. DST (pre-v2 behaviour)"


# --------------------------------------------------------------------------
# Date handling
# --------------------------------------------------------------------------
DATE_SOURCES = ("auto", "met_file", "selected_date")
PLAUSIBLE_YEAR_RANGE = (1900, 2100)
_ERA5_METFILE_RE = re.compile(r"metfile_-?\d+_-?\d+_\d{4}-\d{2}-\d{2}\.txt$")


def is_own_met_metfile(met_file_path):
    """
    Heuristic: True if a tile metfile was produced by ``create_met_files`` (own met file,
    ``metfile_<x>_<y>.txt``) rather than by the ERA5/WRF path
    (``metfile_<x>_<y>_<YYYY-MM-DD>.txt``).
    """
    return _ERA5_METFILE_RE.search(os.path.basename(str(met_file_path))) is None


def met_row_dates(met):
    """Calendar date of every met row from iy/id (same rule as the solar geometry)."""
    met = np.atleast_2d(np.asarray(met))
    out = []
    for y, d in zip(met[:, COL_YEAR], met[:, COL_DOY]):
        out.append(datetime.date(int(y), 1, 1) + datetime.timedelta(days=int(d) - 1))
    return out


def met_year_plausible(met):
    met = np.atleast_2d(np.asarray(met))
    years = met[:, COL_YEAR]
    lo, hi = PLAUSIBLE_YEAR_RANGE
    return bool(np.all(np.isfinite(years)) and np.all((years >= lo) & (years <= hi))
                and np.all(years == np.round(years)))


def resolve_simulation_date(selected_date_str, met, date_source="selected_date"):
    """
    Choose the calendar date used for the timezone offset and the output timestamps.

    Args:
        selected_date_str: 'YYYY-MM-DD' given by the user (may be None for date_source='met_file').
        met: met array (rows x columns).
        date_source: 'selected_date' (pre-v2), 'met_file' (first row's iy/id), or 'auto'
            (same as 'met_file' when iy is a plausible year, otherwise 'selected_date').

    Returns:
        (base_date, source_used): ``base_date`` is a naive ``datetime`` at 00:00.

    Always warns (``UserWarning`` + [WARNING] print) when ``selected_date_str`` and the
    met file disagree, stating which one is used.
    """
    if date_source not in DATE_SOURCES:
        raise ValueError(f"date_source must be one of {DATE_SOURCES}, got {date_source!r}")
    sel = None
    if selected_date_str:
        sel = datetime.datetime.strptime(selected_date_str, "%Y-%m-%d")

    plausible = met_year_plausible(met)
    met_dates = met_row_dates(met) if plausible else None
    first = met_dates[0] if met_dates else None

    if date_source == "auto":
        source = "met_file" if plausible else "selected_date"
    else:
        source = date_source
    if source == "met_file" and not plausible:
        raise ValueError("date_source='met_file' but the met file's iy column is not a plausible year")
    if source == "selected_date" and sel is None:
        raise ValueError("selected_date_str is required when date_source='selected_date'")

    if sel is not None and first is not None and sel.date() != first:
        if (sel.month, sel.day) == (first.month, first.day):
            detail = "same month/day, different year (met-file iy may be a synthetic placeholder)"
        else:
            detail = "different calendar day"
        used = first.isoformat() if source == "met_file" else sel.date().isoformat()
        msg = (f"selected_date_str={selected_date_str} disagrees with the met file "
               f"(iy={int(np.asarray(met)[0, COL_YEAR])}, id={int(np.asarray(met)[0, COL_DOY])} -> {first.isoformat()}; "
               f"{detail}). Solar geometry always uses the met-file iy/id; timezone offset and output "
               f"timestamps use {used} (date_source={date_source!r} -> {source}).")
        print(f"[WARNING] {msg}")
        warnings.warn(msg, UserWarning, stacklevel=2)
    if met_dates and len(set(met_dates)) > 1 and source == "met_file":
        print(f"[INFO] Met file spans {len(set(met_dates))} calendar days; timezone offset uses the first "
              f"({first.isoformat()}), output timestamps use each row's own date.")

    if source == "met_file":
        return datetime.datetime(first.year, first.month, first.day), source
    return sel, source


def band_timestamps(met, base_date, source):
    """
    ISO timestamps for output bands.

    'selected_date' reproduces pre-v2 labels exactly (``base_date.replace(hour=it, minute=imin)``);
    'met_file' uses each row's own iy/id/it/imin.
    """
    met = np.atleast_2d(np.asarray(met))
    if source == "met_file":
        dates = met_row_dates(met)
        return [datetime.datetime(d.year, d.month, d.day, int(h), int(m)).isoformat()
                for d, h, m in zip(dates, met[:, COL_HOUR], met[:, COL_MIN])]
    return [base_date.replace(hour=int(h), minute=int(m)).isoformat()
            for h, m in zip(met[:, COL_HOUR], met[:, COL_MIN])]


# --------------------------------------------------------------------------
# Per-city solar time shift table (convenience lookup, not used by the model)
# --------------------------------------------------------------------------
def lookup_solar_time_shift(city=None, csv_file=None, table_path=None):
    """
    Read the best sun-time shift (minutes) for one city from a table such as
    ``TMY_v2/solar_time_shift_by_city.csv`` (columns ``City``, ``csv_file``,
    ``data_source``, ``best_shift_min``). The table is NOT shipped with the package;
    pass its path.

    Args:
        city: value of the ``City`` column (exact match, surrounding whitespace ignored).
        csv_file: value of the ``csv_file`` column; use it to disambiguate cities that
            appear with different source files (e.g. 'Haikou, China'). Caution: in
            TMY_v2/solar_time_shift_by_city.csv the 'Haikou,_China.csv' (Meteosat) row has
            coordinates 4.85N 31.56E (Juba); only 'Haikou,_China_2.csv' is Haikou.
        table_path: path to the CSV table (required).

    Returns:
        float: ``best_shift_min`` for the matching row, suitable for
        ``solar_time_shift_minutes``.

    Raises:
        ValueError: no table path, no selector, no match, or several matching rows with
            different csv_file/shift (exact duplicate rows are tolerated).
    """
    import csv

    if table_path is None:
        raise ValueError("table_path is required (the shift table is not bundled with solweig_gpu)")
    if city is None and csv_file is None:
        raise ValueError("give city and/or csv_file")
    from .sun_position import validate_solar_time_shift

    def _cell(row, key):
        v = row.get(key)
        return "" if v is None else str(v).strip()

    with open(table_path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        reader.fieldnames = [str(h).strip() for h in (reader.fieldnames or [])]
        missing = {"City", "csv_file", "best_shift_min"} - set(reader.fieldnames)
        if missing:
            raise ValueError(f"{table_path} lacks column(s) {sorted(missing)}")
        rows = [r for r in reader
                if (city is None or _cell(r, "City") == str(city).strip())
                and (csv_file is None or _cell(r, "csv_file") == str(csv_file).strip())]
    if not rows:
        raise ValueError(f"no row for city={city!r}, csv_file={csv_file!r} in {table_path}")
    distinct = set()
    for r in rows:
        try:
            shift = float(_cell(r, "best_shift_min"))
        except ValueError:
            raise ValueError(f"invalid best_shift_min {_cell(r, 'best_shift_min')!r} for "
                             f"{_cell(r, 'City')!r} / {_cell(r, 'csv_file')!r} in {table_path}") from None
        distinct.add((_cell(r, "csv_file"), shift))
    if len(distinct) > 1:
        opts = ", ".join(f"{c} ({s:+g} min)" for c, s in sorted(distinct))
        if len({c for c, _ in distinct}) == 1:
            raise ValueError(f"conflicting best_shift_min for {opts.split(' (')[0]} in {table_path}: {opts}")
        raise ValueError(f"city={city!r} is ambiguous in {table_path}: {opts}; pass csv_file=... to choose")
    return validate_solar_time_shift(distinct.pop()[1])
