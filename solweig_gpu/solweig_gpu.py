#SOLWEIG-GPU: GPU-accelerated SOLWEIG model for urban thermal comfort simulation
#Copyright (C) 2022–2025 Harsh Kamath and Naveen Sudharsan

#This program is free software: you can redistribute it and/or modify
#it under the terms of the GNU General Public License as published by
#the Free Software Foundation, either version 3 of the License, or
#(at your option) any later version.

#This program is distributed in the hope that it will be useful,
#but WITHOUT ANY WARRANTY; without even the implied warranty of
#MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
#GNU General Public License for more details.
from typing import Optional, List

# Lazy imports used below to avoid loading heavy deps at import time.

from pathlib import Path
from typing import Optional, List, Union, Sequence

PathLike = Union[str, Path]

def preprocess(
    base_path: str,
    selected_date_str: str,
    building_dsm_filename: str = 'Building_DSM.tif',
    dem_filename: str = 'DEM.tif',
    trees_filename: str = 'Trees.tif',
    landcover_filename: Optional[str] = None,
    windcoeff_folder: Optional[str] = None,
    tile_size: int = 3600,
    overlap: int = 20,
    use_own_met: bool = True,
    start_time: Optional[str] = None,
    end_time: Optional[str] = None,
    data_source_type: Optional[str] = None,
    data_folder: Optional[str] = None,
    own_met_file: Optional[str] = None,
    preprocess_dir: Optional[str] = None,
    use_uhi: bool = True,
) -> str:
    """
    Run preprocessing only: validate rasters, create tiles, and prepare metfiles.

    Use this when you want to run preprocessing once and then call
    :func:`run_walls_aspect` and :func:`run_utci_tiles` separately.

    Args:
        base_path:
            Base directory; used to resolve relative raster paths.

        selected_date_str:
            Simulation date 'YYYY-MM-DD'.

        building_dsm_filename, dem_filename, trees_filename, landcover_filename:
            Raster paths or filenames. Relative paths are resolved against base_path.

        windcoeff_folder:
            Wind coefficient input. Can be:
              - None: do not use wind coefficients
              - folder path containing WindCoeff_dir*.tif
              - glob pattern such as "WindCoeff_dir*.tif"
              - single legacy wind coefficient raster

            Relative paths are resolved against base_path.

            For directional wind coefficients, the expected files are:
              WindCoeff_dir000.tif
              WindCoeff_dir030.tif
              ...
              WindCoeff_dir330.tif

        tile_size:
            Tile size in pixels.

        overlap:
            Overlap between tiles in pixels.

        use_own_met:
            If True, use own_met_file; else use ERA5/WRF.

        start_time, end_time:
            Required for ERA5/WRF, in UTC format 'YYYY-MM-DD HH:MM:SS'.

        data_source_type:
            'ERA5' or 'wrfout' when use_own_met is False.

        data_folder:
            Folder with ERA5/WRF NetCDF files when use_own_met is False.

        own_met_file:
            Path to custom met file when use_own_met is True.

        preprocess_dir:
            Directory for preprocessing outputs. Defaults to
            '{base_path}/processed_inputs'.

        use_uhi:
            If True, use UHI-aware ERA5 processing and write UHI_CYCLE/uhii
            into generated metfiles when available. If False, use standard ERA5
            processing and write uhii = 0.0.

    Returns:
        The path to the preprocessing directory.
    """
    import os
    from .preprocessor import ppr

    if preprocess_dir is None:
        preprocess_dir = os.path.join(base_path, "processed_inputs")

    os.makedirs(preprocess_dir, exist_ok=True)

    ppr(
        base_path,
        building_dsm_filename,
        dem_filename,
        trees_filename,
        landcover_filename,
        windcoeff_folder,
        tile_size,
        overlap,
        selected_date_str,
        use_own_met,
        start_time,
        end_time,
        data_source_type,
        data_folder,
        own_met_file,
        preprocess_dir=preprocess_dir,
        use_uhi=use_uhi,
    )

    return preprocess_dir


def build_inputs(
    lat: float,
    lon: float,
    city: Optional[str] = None,
    km_buffer: float = 8.0,
    km_reduced_lat: float = 3.0,
    km_reduced_lon: float = 1.0,
    base_folder: Optional[str] = None,
    resolution: float = 2.0,
) -> str:
    """
    Build static and meteorological inputs for SOLWEIG-GPU at a given location.

    Downloads and processes WorldCover, tree DSM, DEM, LCZ, OSM/GBA vectors,
    builds Building_DSM, Trees, DEM, Landuse rasters and meteorological NetCDF,
    and computes wind coefficient. Requires optional dependencies (e.g. earthengine-api,
    geemap, geopandas, osmnx); install them if you use this step.

    Use the returned path as ``base_path`` for :func:`preprocess` (with raster
    filenames like ``Building_DSM.tif``, ``DEM.tif``, ``Trees.tif``, ``Landuse.tif``
    in that folder) and optionally set ``use_own_met=False`` with the generated
    NetCDF in ``data_folder``.

    Args:
        lat, lon: Center of the area (degrees).
        city: Name for the output folder. If None, derived from reverse geocoding.
        km_buffer: Half-size of initial bounding box in km.
        km_reduced_lat, km_reduced_lon: Shrink (N/S and E/W) from bbox for SOLWEIG in km.
        base_folder: Workspace root. Defaults to the create_inputs module default.
        resolution: Reference grid resolution in meters.

    Returns:
        Path to the output directory (e.g. ``{base_folder}/{city}_for_solweig``)
        containing Building_DSM.tif, DEM.tif, Trees.tif, Landuse.tif and met NetCDF.
    """
    from .create_inputs import run_create_inputs

    return run_create_inputs(
        lat=lat,
        lon=lon,
        city=city,
        km_buffer=km_buffer,
        km_reduced_lat=km_reduced_lat,
        km_reduced_lon=km_reduced_lon,
        base_folder=base_folder,
        resolution=resolution,
    )

def build_wind_ext_coeff(
    input_dir: PathLike,
    era5_dir: PathLike,
    *,
    directions: Sequence[int] = tuple(range(0, 360, 30)),
    z0_ref: float = 0.03,
    hmin_b: float = 1.0,
    hmin_t: float = 1.0,
    z_eval: float = 10.0,
    zref: float = 10.0,
    LAI_t: float = 2.0,
    a0_t: float = 0.5,
    a1_t: float = 0.4,
    alpha_min_t: float = 0.2,
    alpha_max_t: float = 2.5,
    coeff_min: float = 0.1,
    coeff_max: float = 1.0,
    lp_min_open: float = 0.02,
    max_workers: Optional[int] = None,
) -> str:
    """
    Build full-domain wind-extension coefficient rasters for SOLWEIG-GPU.

    Parameters
    ----------
    input_dir
        Directory containing the processed SOLWEIG raster inputs. The function
        searches this directory for:

            Buildings.tif or Building_DSM.tif
            Trees.tif

        The output WindCoeff_dir*.tif rasters are written into this same directory.

    era5_dir
        Directory containing the ERA5 NetCDF file:

            data_stream-oper_stepType-instant.nc

        The function extracts fsr at the midpoint of the building raster and
        averages it over all available times to use as the roughness length z0.

    Returns
    -------
    str
        Path to the input/output directory.
    """
    from .wind_ext_coeff import calculate_wind_ext_coeff

    calculate_wind_ext_coeff(
        input_dir=input_dir,
        era5_dir=era5_dir,
        directions=directions,
        z0_ref=z0_ref,
        hmin_b=hmin_b,
        hmin_t=hmin_t,
        z_eval=z_eval,
        zref=zref,
        LAI_t=LAI_t,
        a0_t=a0_t,
        a1_t=a1_t,
        alpha_min_t=alpha_min_t,
        alpha_max_t=alpha_max_t,
        coeff_min=coeff_min,
        coeff_max=coeff_max,
        lp_min_open=lp_min_open,
        max_workers=max_workers,
    )

    return str(Path(input_dir))

def run_walls_aspect(preprocess_dir: str) -> None:
    """
    Run wall height and aspect calculation for all tiles in the preprocessing directory.

    Call this after :func:`preprocess`. Writes to ``{preprocess_dir}/walls`` and
    ``{preprocess_dir}/aspect``.

    Args:
        preprocess_dir: Path returned by :func:`preprocess` (contains
            Building_DSM/, DEM/, Trees/, etc.).
    """
    import os
    from .walls_aspect import run_parallel_processing

    building_dsm_dir = os.path.join(preprocess_dir, "Building_DSM")
    walls_dir = os.path.join(preprocess_dir, "walls")
    aspect_dir = os.path.join(preprocess_dir, "aspect")
    run_parallel_processing(building_dsm_dir, walls_dir, aspect_dir)

def calculate_svf(base_path: str, patch_option: int = 2, overwrite: bool = False) -> None:
    """
    Calculate standalone Sky View Factor outputs for all raster tiles in a
    preprocessing directory.

    Call this after :func:`preprocess`. Writes ``SkyViewFactor_{tile_key}.tif``,
    ``svfs_{tile_key}.zip`` and ``shadowmats_{tile_key}.npz`` to
    ``{base_path}/SVF``.

    Args:
        base_path: Directory containing the tiled ``Building_DSM/``, ``DEM/``
            and ``Trees/`` folders (i.e. the preprocessing directory returned
            by :func:`preprocess`).
        patch_option: Sky patch discretization option passed to the SVF
            calculator.
        overwrite: If False, tiles whose SVF outputs already exist are skipped.
    """
    import os
    import re
    import torch
    from tqdm import tqdm

    from .device import empty_cache, get_device

    from .shadow import is_current_svf_cache, svf_calculator

    building_dsm_dir = os.path.join(base_path, "Building_DSM")
    dem_dir = os.path.join(base_path, "DEM")
    trees_dir = os.path.join(base_path, "Trees")
    svf_output_dir = os.path.join(base_path, "SVF")

    os.makedirs(svf_output_dir, exist_ok=True)

    for required_dir in [building_dsm_dir, dem_dir, trees_dir]:
        if not os.path.isdir(required_dir):
            raise FileNotFoundError(f"Required directory not found: {required_dir}")

    def extract_tile_key(filename: str, prefix: str) -> str | None:
        """
        Extract tile key from filenames like:
            Building_DSM_0_0.tif
            DEM_0_0.tif
            Trees_0_0.tif
        """
        pattern = rf"^{re.escape(prefix)}_(.+)\.tif$"
        match = re.match(pattern, filename)
        if match:
            return match.group(1)
        return None

    def map_tiles(folder: str, prefix: str) -> dict[str, str]:
        tile_map = {}

        for filename in os.listdir(folder):
            if filename.startswith(".") or not filename.lower().endswith(".tif"):
                continue

            key = extract_tile_key(filename, prefix)

            if key is not None:
                tile_map[key] = os.path.join(folder, filename)

        return tile_map

    building_tiles = map_tiles(building_dsm_dir, "Building_DSM")
    dem_tiles = map_tiles(dem_dir, "DEM")
    tree_tiles = map_tiles(trees_dir, "Trees")

    common_keys = sorted(
        set(building_tiles.keys())
        & set(dem_tiles.keys())
        & set(tree_tiles.keys())
    )

    if not common_keys:
        raise RuntimeError(
            "No matching SVF tiles found across Building_DSM/, DEM/, and Trees/."
        )

    missing_dem = sorted(set(building_tiles.keys()) - set(dem_tiles.keys()))
    missing_trees = sorted(set(building_tiles.keys()) - set(tree_tiles.keys()))

    if missing_dem:
        print(f"[WARNING] {len(missing_dem)} Building_DSM tiles are missing matching DEM tiles.")

    if missing_trees:
        print(f"[WARNING] {len(missing_trees)} Building_DSM tiles are missing matching Trees tiles.")

    print(f"[INFO] Found {len(common_keys)} matching SVF tiles.")
    print(f"[INFO] Writing outputs to: {svf_output_dir}")

    for key in tqdm(common_keys, desc="Calculating standalone SVF", mininterval=1):
        expected_tif = os.path.join(svf_output_dir, f"SkyViewFactor_{key}.tif")
        expected_zip = os.path.join(svf_output_dir, f"svfs_{key}.zip")
        expected_npz = os.path.join(svf_output_dir, f"shadowmats_{key}.npz")

        if (
            not overwrite
            and os.path.exists(expected_tif)
            and os.path.exists(expected_zip)
            and is_current_svf_cache(expected_npz)
        ):
            continue

        svf_results = svf_calculator(patch_option=patch_option, save_rasters=True, building_dsm_path=building_tiles[key],
            tree_path=tree_tiles[key], dem_path=dem_tiles[key], output_dir=svf_output_dir, number=key,)

        # Do not keep GPU tensors in memory after each tile.
        del svf_results

        empty_cache()

    print("[INFO] Standalone SVF calculation complete.")

def run_utci_tiles(
    base_path: str,
    preprocess_dir: str,
    selected_date_str: str,
    tile_keys: Optional[List[str]] = None,
    save_tmrt: bool = True,
    save_svf: bool = False,
    save_kup: bool = False,
    save_kdown: bool = False,
    save_lup: bool = False,
    save_ldown: bool = False,
    save_shadow: bool = False,
    save_wbgt: bool = False,
    save_ta: bool = False,
    save_wind: bool = False,
    band_interleave: bool = False,
    use_met_radiation_components: str = "auto",
    met_time_is_standard: Optional[bool] = None,
    utc_offset_hours: Optional[float] = None,
    date_source: str = "auto",
    solar_time_reference: Optional[str] = None,
    solar_time_shift_minutes: Optional[float] = None,
    posture: str = "standing",
    human_abs_shortwave: Optional[float] = None,
    human_abs_longwave: Optional[float] = None,
    leaf_on: str = "window",
) -> None:
    """
    Run UTCI (and optional outputs) for tiles in the preprocessing directory.

    Call this after :func:`preprocess` and :func:`run_walls_aspect`. Writes
    GeoTIFFs to ``{base_path}/output_folder/{tile_key}/``.

    Args:
        base_path: Base directory; output_folder is created under this.
        preprocess_dir: Path returned by :func:`preprocess`.
        selected_date_str: Simulation date 'YYYY-MM-DD'.
        tile_keys: If None, process all tiles. If a list, process only those tile keys.
        save_tmrt, save_svf, save_kup, save_kdown, save_lup, save_ldown, save_shadow:
            Which outputs to save (UTCI is always saved).
        save_ta: Save diagnostic Ta field.
        save_wind: Save diagnostic wind field.
    

        band_interleave:
            Band-interleaved, tiled, compressed output GeoTIFFs (fast per-hour reads);
            default False keeps GDAL's default layout.

        use_met_radiation_components, met_time_is_standard, utc_offset_hours, date_source:
            v2 options, see :func:`thermal_comfort`. Here ``met_time_is_standard=None`` and
            ``date_source='auto'`` are resolved per tile from the metfile name: files written
            by the own-met path (``metfile_<x>_<y>.txt``) -> standard time / met-file date;
            ERA5/WRF metfiles (``metfile_<x>_<y>_<YYYY-MM-DD>.txt``) -> pre-v2 behaviour.
            ``solar_time_reference=None`` likewise -> 'timestamp' for own-met metfiles,
            'interval_end' for ERA5/WRF metfiles.
            ``solar_time_shift_minutes``: see :func:`thermal_comfort`; no inference.
            ``posture``, ``human_abs_shortwave``, ``human_abs_longwave`` (TRIAL): see
            :func:`thermal_comfort`.
            ``leaf_on``: see :func:`thermal_comfort`."""
    import os
    import numpy as np
    import torch
    from .device import empty_cache, get_device
    from .utci_process import compute_utci, map_files_by_key, map_windcoeff_files_by_key
    from .met_options import is_own_met_metfile, RADIATION_COMPONENT_MODES, DATE_SOURCES
    from .sun_position import SOLAR_TIME_REFERENCES, validate_solar_time_shift

    solar_time_shift_minutes = validate_solar_time_shift(solar_time_shift_minutes)
    from .utci_process import resolve_posture
    resolve_posture(posture, human_abs_shortwave, human_abs_longwave)  # validate before the tile loop
    from .utci_process import validate_leaf_on
    validate_leaf_on(leaf_on)
    if solar_time_reference is not None and solar_time_reference not in SOLAR_TIME_REFERENCES:
        raise ValueError(f"solar_time_reference must be one of {SOLAR_TIME_REFERENCES} or None")

    if use_met_radiation_components not in RADIATION_COMPONENT_MODES:
        raise ValueError(f"use_met_radiation_components must be one of {RADIATION_COMPONENT_MODES}")
    if date_source not in DATE_SOURCES:
        raise ValueError(f"date_source must be one of {DATE_SOURCES}")

    base_output_path = os.path.join(base_path, "output_folder")
    input_met = os.path.join(preprocess_dir, "metfiles")
    building_dsm_dir = os.path.join(preprocess_dir, "Building_DSM")
    tree_dir = os.path.join(preprocess_dir, "Trees")
    dem_dir = os.path.join(preprocess_dir, "DEM")
    landcover_dir = os.path.join(preprocess_dir, "Landcover")
    windcoeff_dir = os.path.join(preprocess_dir, "WindCoeff")
    walls_dir = os.path.join(preprocess_dir, "walls")
    aspect_dir = os.path.join(preprocess_dir, "aspect")

    building_dsm_map = map_files_by_key(building_dsm_dir, ".tif")
    tree_map = map_files_by_key(tree_dir, ".tif")
    dem_map = map_files_by_key(dem_dir, ".tif")
    landcover_map = map_files_by_key(landcover_dir, ".tif") if os.path.isdir(landcover_dir) else {}
    windcoeff_map = map_windcoeff_files_by_key(windcoeff_dir, ".tif") if os.path.isdir(windcoeff_dir) else {}
    walls_map = map_files_by_key(walls_dir, ".tif")
    aspect_map = map_files_by_key(aspect_dir, ".tif")
    met_map = map_files_by_key(input_met, ".txt")

    common_keys = set(building_dsm_map) & set(tree_map) & set(dem_map) & set(met_map) & set(walls_map) & set(aspect_map)

    if landcover_map:
        common_keys &= set(landcover_map)

    # Do NOT force intersection with windcoeff_map, because windcoeff is optional
    if tile_keys is not None:
        common_keys = common_keys & set(tile_keys)
        if not common_keys:
            raise ValueError(f"No tiles to run; tile_keys={tile_keys} not found in preprocess_dir")

    def _numeric_key(k: str):
        x, y = k.split("_")
        return (int(x), int(y))

    print("Running Solweig ...")
    for key in sorted(common_keys, key=_numeric_key):
        building_dsm_path = building_dsm_map[key]
        tree_path = tree_map[key]
        dem_path = dem_map[key]
        landcover_path = landcover_map.get(key) if landcover_map else None
        windcoeff_paths = windcoeff_map.get(key) if windcoeff_map else None
        walls_path = walls_map[key]
        aspect_path = aspect_map[key]
        met_file_path = met_map[key]

        output_folder = os.path.join(base_output_path, key)
        os.makedirs(output_folder, exist_ok=True)

        met_file_data = np.loadtxt(met_file_path, skiprows=1, delimiter=' ')

        own_met = is_own_met_metfile(met_file_path)
        tile_met_time_is_standard = own_met if met_time_is_standard is None else bool(met_time_is_standard)
        if date_source == "auto":
            tile_date_source = "auto" if own_met else "selected_date"
        else:
            tile_date_source = date_source
        if solar_time_reference is None:
            tile_solar_ref = "timestamp" if own_met else "interval_end"
        else:
            tile_solar_ref = solar_time_reference

        compute_utci(
            building_dsm_path,
            tree_path,
            dem_path,
            walls_path,
            aspect_path,
            landcover_path,
            windcoeff_paths,
            met_file_data,
            output_folder,
            key,
            selected_date_str,
            save_tmrt=save_tmrt,
            save_svf=save_svf,
            save_kup=save_kup,
            save_kdown=save_kdown,
            save_lup=save_lup,
            save_ldown=save_ldown,
            save_shadow=save_shadow,
            save_wbgt=save_wbgt,
            save_ta=save_ta,
            save_wind=save_wind,
            band_interleave=band_interleave,
            use_met_radiation_components=use_met_radiation_components,
            met_time_is_standard=tile_met_time_is_standard,
            utc_offset_hours=utc_offset_hours,
            date_source=tile_date_source,
            solar_time_reference=tile_solar_ref,
            solar_time_shift_minutes=solar_time_shift_minutes,
            posture=posture,
            human_abs_shortwave=human_abs_shortwave,
            human_abs_longwave=human_abs_longwave,
            leaf_on=leaf_on,
        )
        empty_cache()


def thermal_comfort(
    base_path,
    selected_date_str,
    building_dsm_filename='Building_DSM.tif',
    dem_filename='DEM.tif',
    trees_filename='Trees.tif',
    landcover_filename: Optional[str] = None,
    ERA_5_z0_find = True,
    tile_size=3600,
    overlap=20,
    use_own_met=True,
    start_time=None,
    end_time=None,
    data_source_type=None,
    data_folder=None,
    own_met_file=None,
    use_uhi=True,
    save_tmrt=True,
    save_svf=False,
    save_kup=False,
    save_kdown=False,
    save_lup=False,
    save_ldown=False,
    save_shadow=False,
    save_wbgt=False,
    save_ta=False,
    save_wind=False,
    band_interleave=False,
    use_met_radiation_components="auto",
    met_time_is_standard=None,
    utc_offset_hours=None,
    date_source="auto",
    solar_time_reference=None,
    solar_time_shift_minutes=None,
    posture="standing",
    human_abs_shortwave=None,
    human_abs_longwave=None,
    leaf_on="window",
):
    """
    Main function to compute urban thermal comfort using the SOLWEIG-GPU model.

    Args:
        base_path:
            Base directory for outputs and relative raster paths.

        selected_date_str:
            Simulation date in format 'YYYY-MM-DD'.

        building_dsm_filename:
            Building+terrain DSM path or filename.

        dem_filename:
            DEM path or filename.

        trees_filename:
            Vegetation DSM path or filename.

        landcover_filename:
            Optional land cover raster path or filename.

        ERA_5_z0_find:
            If True, compute directional wind-extension coefficients by calling
            :func:`build_wind_ext_coeff` before preprocessing. This expects the
            ERA5 file ``data_stream-oper_stepType-instant.nc`` (containing
            forecast surface roughness, ``fsr``) to be present in
            ``data_folder``; if it is not found, a warning is printed and the
            run continues without wind coefficients. Set False to skip wind
            coefficients.

            The generated rasters are::

                WindCoeff_dir000.tif
                WindCoeff_dir030.tif
                ...
                WindCoeff_dir330.tif

            If directional wind coefficients are used, the metfile must contain
            wind direction column Wd. For ERA5 processing, Wd is generated from
            u10/v10 as meteorological wind-from direction
            (0=N, 90=E, 180=S, 270=W).

            During UTCI calculation, the model selects the nearest 30-degree
            wind coefficient raster for each timestep.

        tile_size:
            Tile size in pixels.

        overlap:
            Overlap between tiles in pixels.

        use_own_met:
            Use custom meteorological file.

        start_time:
            Start datetime 'YYYY-MM-DD HH:MM:SS'.

        end_time:
            End datetime 'YYYY-MM-DD HH:MM:SS'.

        data_source_type:
            'ERA5' or 'wrfout'.

        data_folder:
            Folder containing ERA5/WRF NetCDF files.

        own_met_file:
            Path to custom meteorological text file.

        use_uhi:
            If True, use UHI-aware ERA5 processing and propagate UHI_CYCLE/uhii
            into generated metfiles. If False, disable it and write uhii = 0.0.

        save_tmrt:
            Save mean radiant temperature output.

        save_svf:
            Save sky view factor output.

        save_kup:
            Save upward shortwave radiation.

        save_kdown:
            Save downward shortwave radiation.

        save_lup:
            Save upward longwave radiation.

        save_ldown:
            Save downward longwave radiation.

        save_shadow:
            Save shadow maps.

        save_wbgt:
            Save WBGT output.

        save_ta:
            Save diagnostic air temperature field.

        save_wind:
            Save diagnostic wind speed field.

        band_interleave:
            Write the output GeoTIFFs band-interleaved, tiled and losslessly compressed
            (ZSTD or DEFLATE). Reading one time step of a tile then touches only that
            band, which makes hour-by-hour mosaics of many tiles much faster; files are
            about half the size. Default False keeps GDAL's default layout.

        use_met_radiation_components:
            v2. How the met file's Kdiff (DHI, col 21) and Kdir (DNI, col 22) are used:
              - 'auto' (default): per daytime step, use them when both are present
                (not -999/NaN), >= 0, DHI <= GHI*1.05+5, and |GHI - (DHI + DNI*sin(alt))|
                is within max(20 W/m2, 8 % GHI) (15 % for zenith >= 75 deg); otherwise use
                the GHI-based Reindl estimate. Files with -999 (e.g. ERA5/WRF metfiles)
                therefore behave exactly as before.
              - 'always': use them for every daytime step (error if missing/negative).
              - 'never': ignore them (bit-for-bit pre-v2 behaviour).

        met_time_is_standard:
            v2. True: met-file times are local STANDARD time; the solar geometry uses the
            zone's standard UTC offset (DST removed). False: pre-v2 (offset incl. DST).
            None (default): True when ``use_own_met`` else False.

        utc_offset_hours:
            v2. Explicit UTC offset (hours) overriding the timezone lookup, e.g. -7 for
            Phoenix. Default None.

        date_source:
            v2. Date used for the timezone offset and output timestamps:
            'met_file' (from iy/id), 'selected_date' (pre-v2), or 'auto' (default:
            'met_file' for own met files with a plausible iy year, else 'selected_date').
            The solar geometry always uses the met file's iy/id. A warning is printed if
            ``selected_date_str`` disagrees with the met file.

        solar_time_reference:
            v2. Time at which the sun position (and everything derived from it: shadows,
            radiation split, closure check, Tg) is evaluated for each met row:
              - 'interval_end': half a timestep before the row time (original UMEP
                convention; rows are averages over the interval ending at the timestamp).
              - 'timestamp': at the row time (instantaneous data, e.g. NSRDB rows at hh:30).
            None (default): 'timestamp' when ``use_own_met`` else 'interval_end'.

        solar_time_shift_minutes:
            Optional float in [-120, 120]. If given, the sun is evaluated at
            row time + shift minutes and this overrides ``solar_time_reference`` for the
            solar geometry (0 == 'timestamp'; -30 == 'interval_end' for hourly rows;
            -15 for Meteosat-based TMY cities). Use
            :func:`solweig_gpu.met_options.lookup_solar_time_shift` to read a per-city
            table. Only solar geometry / radiation split move; Ta/RH/wind rows, Tg time
            axis (dectime), jday, altmax/SNUP and output timestamps stay at row time.
            Default None (solar_time_reference decides).

        posture:
            TRIAL. 'standing' (default, pre-v2 bit-identical: Fup 0.06, Fside 0.22,
            Fcyl 0.28, height 1.1 m) or 'sitting' (Fup = Fside = 1/6, Fcyl 0.20, height 0.75 m,
            constant ``utci_process.SITTING_HEIGHT_M``). The sitting values come
            from the SOLWEIG documentation and are UNVERIFIED. The height only sets the
            ground-view-factor search distances (round(h) m and round(20h) m).

        human_abs_shortwave, human_abs_longwave:
            TRIAL. Optional overrides of the body absorptivities absK (default 0.70)
            and absL (default 0.95; ISO 7726 quotes 0.97), each in (0, 1].

        leaf_on:
            'window' (default, pre-v2: trees leaf-on only for 97 < DOY < 300, a
            northern-hemisphere season; leaf-off direct-beam transmissivity 0.5) or 'always'
            (same as utci_process.conifer_bool = True: leaf-on every day, transmissivity 0.03).
            Use 'always' for the global summer-day runs (southern-hemisphere and tropical cities).

    Returns:
        None
    """
    from .met_options import RADIATION_COMPONENT_MODES, DATE_SOURCES
    if use_met_radiation_components not in RADIATION_COMPONENT_MODES:
        raise ValueError(f"use_met_radiation_components must be one of {RADIATION_COMPONENT_MODES}")
    if date_source not in DATE_SOURCES:
        raise ValueError(f"date_source must be one of {DATE_SOURCES}")
    if met_time_is_standard is None:
        met_time_is_standard = bool(use_own_met)
    if date_source == "auto" and not use_own_met:
        date_source = "selected_date"
    from .sun_position import SOLAR_TIME_REFERENCES, validate_solar_time_shift
    solar_time_shift_minutes = validate_solar_time_shift(solar_time_shift_minutes)
    from .utci_process import resolve_posture
    resolve_posture(posture, human_abs_shortwave, human_abs_longwave)  # validate before preprocessing
    from .utci_process import validate_leaf_on
    validate_leaf_on(leaf_on)
    if solar_time_reference is None:
        solar_time_reference = "timestamp" if use_own_met else "interval_end"
    if solar_time_reference not in SOLAR_TIME_REFERENCES:
        raise ValueError(f"solar_time_reference must be one of {SOLAR_TIME_REFERENCES}")

    windcoeff_folder = None
    if ERA_5_z0_find:
        try:
            build_wind_ext_coeff(base_path, data_folder)
            windcoeff_folder = base_path
        except Exception:
            print('Could not find ERA-5 file with roughness length')
        
    preprocess_dir = preprocess(
        base_path=base_path,
        selected_date_str=selected_date_str,
        building_dsm_filename=building_dsm_filename,
        dem_filename=dem_filename,
        trees_filename=trees_filename,
        landcover_filename=landcover_filename,
        windcoeff_folder=windcoeff_folder,
        tile_size=tile_size,
        overlap=overlap,
        use_own_met=use_own_met,
        start_time=start_time,
        end_time=end_time,
        data_source_type=data_source_type,
        data_folder=data_folder,
        own_met_file=own_met_file,
        use_uhi=use_uhi,
    )

    run_walls_aspect(preprocess_dir)

    calculate_svf(
        preprocess_dir,
        patch_option=2,
        overwrite=False,
    )

    run_utci_tiles(
        base_path=base_path,
        preprocess_dir=preprocess_dir,
        selected_date_str=selected_date_str,
        tile_keys=None,
        save_tmrt=save_tmrt,
        save_svf=save_svf,
        save_kup=save_kup,
        save_kdown=save_kdown,
        save_lup=save_lup,
        save_ldown=save_ldown,
        save_shadow=save_shadow,
        save_wbgt=save_wbgt,
        save_ta=save_ta,
        save_wind=save_wind,
        band_interleave=band_interleave,
        use_met_radiation_components=use_met_radiation_components,
        met_time_is_standard=met_time_is_standard,
        utc_offset_hours=utc_offset_hours,
        date_source=date_source,
        solar_time_reference=solar_time_reference,
        solar_time_shift_minutes=solar_time_shift_minutes,
        posture=posture,
        human_abs_shortwave=human_abs_shortwave,
        human_abs_longwave=human_abs_longwave,
        leaf_on=leaf_on,
    )
