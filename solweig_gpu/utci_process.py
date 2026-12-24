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
from __future__ import absolute_import
from __future__ import division
from __future__ import print_function
import math
import numpy as np
from math import radians
from copy import deepcopy
from osgeo import gdal, osr
import datetime
import calendar
import scipy.ndimage.interpolation as sc
import torch
from .device import empty_cache, get_device
import torch.nn.functional as F
from scipy.ndimage import rotate
import time
from timezonefinder import TimezoneFinder
import pytz
import datetime
from .Tgmaps_v1 import Tgmaps_v1
from .sun_position import Solweig_2015a_metdata_noload
from .shadow import create_patches, is_current_svf_cache, svf_calculator
from .solweig import Solweig_2022a_calc, clearnessindex_2013b
from .calculate_utci import utci_calculator
from .calculate_wbgt import isobaric_wet_bulb_temperature_from_rh, black_globe_temperature
from .geotiff import geotiff_creation_options
import os
import re
import zipfile
# from .preprocessor import ppr
from .walls_aspect import run_parallel_processing
gdal.UseExceptions()

device = get_device()

script_dir = os.path.dirname(__file__)
landcover_classes_path = os.path.join(script_dir, 'landcoverclasses_2016a.txt')

# Wall and ground emissivity and albedo
albedo_b = 0.2
albedo_g = 0.15
ewall = 0.9
eground = 0.95
absK = 0.7
absL = 0.95

# Standing position
Fside = 0.22
Fup = 0.06
Fcyl = 0.28

cyl = True
elvis = 0
usevegdem = 1
onlyglobal = 1

# Use met-file Kdiff (col 21, DHI) and Kdir (col 22, DNI) when both are given (> -999).
# If either is missing (-999, -9999, or NaN), fall back to splitting global radiation (onlyglobal = 1).
MET_MISSING = -999.0


def met_radiation_rows(met_file):
    """Return a boolean array: True for met rows that give both Kdiff (col 21) and Kdir (col 22)."""
    met_file = np.atleast_2d(np.asarray(met_file, dtype=float))
    kdiff, kdir = met_file[:, 21], met_file[:, 22]
    return np.isfinite(kdiff) & np.isfinite(kdir) & (kdiff > MET_MISSING) & (kdir > MET_MISSING)


def check_met_date(met_file, selected_date_str):
    """Raise ValueError if the first met row (year col 0, day of year col 1) is not selected_date_str."""
    met_file = np.atleast_2d(np.asarray(met_file, dtype=float))
    sel = datetime.datetime.strptime(selected_date_str, "%Y-%m-%d")
    year, doy = int(met_file[0, 0]), int(met_file[0, 1])
    if (year, doy) != (sel.year, sel.timetuple().tm_yday):
        try:
            met_date = (datetime.datetime(year, 1, 1) + datetime.timedelta(days=doy - 1)).date().isoformat()
        except (ValueError, OverflowError):
            met_date = "invalid"
        raise ValueError(
            f"Met file date (year {year}, day of year {doy} = {met_date}) does not match "
            f"selected_date_str {selected_date_str} (day of year {sel.timetuple().tm_yday}). "
            "Set selected_date_str to the date of the first row of the met file.")


firstdayleaf = 97
lastdayleaf = 300
conifer_bool = False

# geotiff_creation_options lives in .geotiff (no heavy imports); re-exported here for backwards compatibility
def load_raster_to_tensor(dem_path):
    """
    Load a GeoTIFF raster file into a PyTorch tensor.
    
    Args:
        dem_path (str): Path to GeoTIFF file
    
    Returns:
        tuple: (tensor, dataset) where:
            - tensor: PyTorch tensor on GPU/CPU with raster data
            - dataset: GDAL dataset object (for accessing metadata)
    """
    dataset = gdal.Open(dem_path)
    band = dataset.GetRasterBand(1)
    array = band.ReadAsArray().astype(np.float32)
    return torch.tensor(array, device=device), dataset

def extract_key(filename, is_metfile=False):
    """
    Extract numerical key from filename for tile matching.
    
    Args:
        filename (str): Filename to parse
        is_metfile (bool): True if filename is a metfile, False if raster tile
    
    Returns:
        str: Extracted key (e.g., "0_0" from "Building_DSM_0_0.tif")
    """

    if is_metfile:
        # look for metfile_X_Y_DATE
        match = re.search(r'metfile_(\d+)_(\d+)_\d{4}-\d{2}-\d{2}', filename)
    else:
        # look for ..._X_Y.tif
        match = re.search(r'_(\d+)_(\d+)', filename)

    if match:
        return f"{match.group(1)}_{match.group(2)}"
    return None

# Function to list matching files in a directory
def get_matching_files(directory, extension):
    """
    Get sorted list of files with given extension from directory.
    
    Args:
        directory (str): Directory path to search
        extension (str): File extension to filter (e.g., '.tif')
    
    Returns:
        list: Sorted list of filenames matching extension
    """
    return sorted([f for f in os.listdir(directory) if f.endswith(extension)])

def map_files_by_key(directory, extension, is_metfile=False):
    """
    Create mapping of tile keys to filenames.
    
    Groups files by their tile coordinates (e.g., "0_0", "1000_0") to match
    corresponding raster tiles with their meteorological files.
    
    Args:
        directory (str): Directory containing files
        extension (str): File extension to filter
        is_metfile (bool): True if files are metfiles
    
    Returns:
        dict: Dictionary mapping keys to filenames
    """
    files = get_matching_files(directory, extension)
    mapping = {}
    for f in files:
        key = extract_key(f, is_metfile=is_metfile)
        if key:
            mapping[key] = os.path.join(directory, f)
    return mapping

def extract_number_from_filename(filename):
    """
    Extract tile number from Building_DSM filename.
    
    Args:
        filename (str): Filename in format "Building_DSM_X_Y.tif"
    
    Returns:
        str: Extracted number portion (e.g., "0_0")
    """
    number = filename[13:-4] # change according to the naming of building DSM files
    return number

def map_windcoeff_files_by_key(directory, extension=".tif"):
    """
    Map directional wind coefficient tiles by tile key.

    Expected filenames:
      WindCoeff_dir000_0_0.tif
      WindCoeff_dir030_0_0.tif
      ...
      WindCoeff_dir330_0_0.tif

    Returns:
      {
        "0_0": {
            0:   "/.../WindCoeff_dir000_0_0.tif",
            30:  "/.../WindCoeff_dir030_0_0.tif",
            ...
            330: "/.../WindCoeff_dir330_0_0.tif",
        },
        "0_1000": {...}
      }
    """
    if not os.path.isdir(directory):
        return {}

    files = get_matching_files(directory, extension)
    mapping = {}

    pattern = re.compile(r"^WindCoeff_dir(\d{3})_(-?\d+)_(-?\d+)\.tif$")

    for f in files:
        m = pattern.match(f)
        if not m:
            continue

        direction = int(m.group(1)) % 360
        key = f"{m.group(2)}_{m.group(3)}"

        mapping.setdefault(key, {})[direction] = os.path.join(directory, f)

    return mapping
    
def nearest_wind_dir_30(wd):
    """
    Round meteorological wind direction to nearest 30-degree bin.

    wd is wind FROM direction:
      0=N, 90=E, 180=S, 270=W
    """
    if not np.isfinite(wd) or wd < 0:
        return None

    return int((np.floor(((wd % 360.0) + 15.0) / 30.0) * 30.0) % 360.0)

def _svf_cache_paths_from_building_dsm(building_dsm_path: str, number: str):
    """
    Infer base_path/SVF cache paths from the Building_DSM tile path.

    Example:
        base_path/Building_DSM/Building_DSM_0_0.tif

    Gives:
        base_path/SVF/SkyViewFactor_0_0.tif
        base_path/SVF/svfs_0_0.zip
        base_path/SVF/shadowmats_0_0.npz
    """
    building_dsm_dir = os.path.dirname(building_dsm_path)
    base_path = os.path.dirname(building_dsm_dir)
    svf_dir = os.path.join(base_path, "SVF")

    svftotal_path = os.path.join(svf_dir, f"SkyViewFactor_{number}.tif")
    zip_path = os.path.join(svf_dir, f"svfs_{number}.zip")
    npz_path = os.path.join(svf_dir, f"shadowmats_{number}.npz")

    return base_path, svf_dir, svftotal_path, zip_path, npz_path

def _svf_cache_exists(building_dsm_path: str, number: str) -> bool:
    """
    Check whether all standalone SVF cache files exist.
    """
    _, _, svftotal_path, zip_path, npz_path = _svf_cache_paths_from_building_dsm(
        building_dsm_path,
        number,
    )

    return (
        os.path.isfile(svftotal_path)
        and os.path.isfile(zip_path)
        and is_current_svf_cache(npz_path)
    )

def _load_raster_to_tensor_from_path(raster_path: str):
    """
    Load a normal GeoTIFF path into a GPU/CPU tensor.
    """
    ds = gdal.Open(raster_path)
    if ds is None:
        raise FileNotFoundError(f"Could not open raster: {raster_path}")

    arr = ds.GetRasterBand(1).ReadAsArray().astype(np.float32)
    ds = None

    return torch.tensor(arr, device=device)


def _load_raster_to_tensor_from_zip(zip_path: str, internal_tif_name: str):
    """
    Load a GeoTIFF inside svfs_*.zip directly using GDAL /vsizip/.
    """
    vsi_path = f"/vsizip/{zip_path}/{internal_tif_name}"

    ds = gdal.Open(vsi_path)
    if ds is None:
        raise FileNotFoundError(
            f"Could not open {internal_tif_name} inside ZIP: {zip_path}"
        )

    arr = ds.GetRasterBand(1).ReadAsArray().astype(np.float32)
    ds = None

    return torch.tensor(arr, device=device)


def load_cached_svf_outputs(building_dsm_path: str, number: str):
    """
    Load cached standalone SVF outputs from base_path/SVF onto GPU.

    Expected files:
        base_path/SVF/SkyViewFactor_<number>.tif
        base_path/SVF/svfs_<number>.zip
        base_path/SVF/shadowmats_<number>.npz
    """
    _, _, svftotal_path, zip_path, npz_path = _svf_cache_paths_from_building_dsm(
        building_dsm_path,
        number,
    )

    svf = _load_raster_to_tensor_from_zip(zip_path, "svf.tif")
    svfE = _load_raster_to_tensor_from_zip(zip_path, "svfE.tif")
    svfS = _load_raster_to_tensor_from_zip(zip_path, "svfS.tif")
    svfW = _load_raster_to_tensor_from_zip(zip_path, "svfW.tif")
    svfN = _load_raster_to_tensor_from_zip(zip_path, "svfN.tif")

    svfveg = _load_raster_to_tensor_from_zip(zip_path, "svfveg.tif")
    svfEveg = _load_raster_to_tensor_from_zip(zip_path, "svfEveg.tif")
    svfSveg = _load_raster_to_tensor_from_zip(zip_path, "svfSveg.tif")
    svfWveg = _load_raster_to_tensor_from_zip(zip_path, "svfWveg.tif")
    svfNveg = _load_raster_to_tensor_from_zip(zip_path, "svfNveg.tif")

    svfaveg = _load_raster_to_tensor_from_zip(zip_path, "svfaveg.tif")
    svfEaveg = _load_raster_to_tensor_from_zip(zip_path, "svfEaveg.tif")
    svfSaveg = _load_raster_to_tensor_from_zip(zip_path, "svfSaveg.tif")
    svfWaveg = _load_raster_to_tensor_from_zip(zip_path, "svfWaveg.tif")
    svfNaveg = _load_raster_to_tensor_from_zip(zip_path, "svfNaveg.tif")

    svftotal = _load_raster_to_tensor_from_path(svftotal_path)

    with np.load(npz_path) as npz:
        shmat = torch.tensor(npz["shadowmat"].astype(np.float32), device=device)
        vegshmat = torch.tensor(npz["vegshadowmat"].astype(np.float32), device=device)
        vbshvegshmat = torch.tensor(npz["vbshmat"].astype(np.float32), device=device)

    return (
        svf, svfaveg, svfE, svfEaveg, svfEveg, svfN, svfNaveg, svfNveg, svfS, svfSaveg, svfSveg, svfveg,
        svfW, svfWaveg, svfWveg, vegshmat, vbshvegshmat, shmat, svftotal,)

def compute_utci(building_dsm_path, tree_path, dem_path, walls_path, aspect_path, landcover_path, windcoeff_path, met_file,
                output_path,number,selected_date_str,trunk_path=None,save_tmrt=False,save_svf=False, save_kup=False,save_kdown=False,save_lup=False,
                save_ldown=False,save_shadow=False,save_wbgt=False,save_ta=False,save_wind=False, band_interleave=False):
    """
    Compute UTCI and related thermal comfort outputs for a single tile.
    
    This is the main computation function that integrates shadow modeling, radiation
    calculations, and UTCI computation for urban microclimate analysis.
    
    Args:
        building_dsm_path (str): Path to Building DSM raster
        tree_path (str): Path to tree/vegetation canopy DSM raster (height in m agl)
        dem_path (str): Path to Digital Elevation Model raster
        trunk_path (str): Path to trunk-zone DSM raster (height in m agl, same grid
            as the DSM). If None, the trunk zone is derived as 25% of the canopy height.
        walls_path (str): Path to wall height raster
        aspect_path (str): Path to wall aspect raster  
        landcover_path (str): Path to land cover raster (can be None)
        windcoeff_path (str): Path to wind coefficient raster (can be None)
        met_file (str): Path to meteorological forcing file
        output_path (str): Directory for saving output rasters
        number (str): Tile identifier (e.g., "0_0")
        selected_date_str (str): Date string (YYYY-MM-DD)
        save_tmrt (bool): Save mean radiant temperature output
        save_svf (bool): Save sky view factor output
        save_kup (bool): Save upward shortwave radiation
        save_kdown (bool): Save downward shortwave radiation
        save_lup (bool): Save upward longwave radiation
        save_ldown (bool): Save downward longwave radiation
        save_shadow (bool): Save shadow maps
        save_ta (bool): Save diagnostic air temperature field
        save_wind (bool): Save diagnostic wind speed field
        band_interleave (bool): Write the output GeoTIFFs band-interleaved, tiled and compressed
            (see :func:`geotiff_creation_options`); default False keeps GDAL's default layout.

    Returns:
        None: Outputs are saved as GeoTIFF files in output_path
    
    Notes:
        - Automatically uses GPU if available
        - Outputs are multi-band rasters (one band per hour)
        - UTCI is always computed and saved
        - Other outputs are optional based on save_* flags
        - The first met row must be on selected_date_str, otherwise a ValueError is raised
        - Rows that give both Kdiff (DHI) and Kdir (DNI) use them directly; other rows estimate
          them from global radiation (see :func:`met_radiation_rows`)
    """
    check_met_date(met_file, selected_date_str)
    a, dataset = load_raster_to_tensor(building_dsm_path)
    temp1, dataset2 = load_raster_to_tensor(tree_path)
    temp2, dataset3 = load_raster_to_tensor(dem_path)

    trunk = None
    if trunk_path is not None:
        trunk, _ = load_raster_to_tensor(trunk_path)
        trunk[trunk < 0.] = 0.
    walls, dataset4 = load_raster_to_tensor(walls_path)
    dirwalls, dataset5 = load_raster_to_tensor(aspect_path)
          
    windcoeff = None
    windcoeff_by_dir = None
    dataset6 = None
    dataset7 = None

    # windcoeff_path can now be:
    #   None              -> no wind coefficient
    #   str               -> legacy single WindCoeff tile
    #   dict[int, str]    -> directional wind coefficient tiles for this tile
    if isinstance(windcoeff_path, dict):
        expected_dirs = list(range(0, 360, 30))
        missing_dirs = [d for d in expected_dirs if d not in windcoeff_path]

        if missing_dirs:
            raise FileNotFoundError(
                f"Tile {number} is missing directional wind coefficient files: "
                + ", ".join(f"WindCoeff_dir{d:03d}_{number}.tif" for d in missing_dirs)
            )

        windcoeff_by_dir = {}

        for d in expected_dirs:
            coeff_tensor, _ = load_raster_to_tensor(windcoeff_path[d])

            if coeff_tensor.shape != a.shape:
                raise ValueError(
                    f"Wind coefficient raster shape {tuple(coeff_tensor.shape)} for direction {d:03d} "
                    f"does not match Building DSM shape {tuple(a.shape)}"
                )

            windcoeff_by_dir[d] = coeff_tensor

    elif windcoeff_path is not None:
        # Legacy single-raster mode
        windcoeff, dataset7 = load_raster_to_tensor(windcoeff_path)

        if windcoeff.shape != a.shape:
            raise ValueError(
                f"Wind coefficient raster shape {tuple(windcoeff.shape)} does not match "
                f"Building DSM shape {tuple(a.shape)}"
            )
 
    # Landcover warnings
    landcover = 0

    if landcover_path is not None:
        landcover = 1
        lcgrid_torch, dataset6 = load_raster_to_tensor(landcover_path)
        lcgrid_np = lcgrid_torch.cpu().numpy()
        #lcgrid_np = lcgrid_np.astype(int)
        
        mask_invalid = (lcgrid_np < 1) | (lcgrid_np > 7)
        if mask_invalid.any():
            print("Warning: land-cover grid contains values outside 1-7. "
                "Invalid cells are set to 6 (bare soil). ")
            lcgrid_np[mask_invalid] = 6
        
        mask_vegetation = (lcgrid_np == 3) | (lcgrid_np == 4)
        if mask_vegetation.any():
            print("Attention!",
                  "The land cover grid includes values (deciduous and/or conifer) not appropriate for the SOLWEIG-formatted land cover grid (should not include 3 or 4). "
                  "Land cover under the vegetation is required. "
                  "Setting the invalid landcover types to grass.")
            lcgrid_np[mask_vegetation] = 5

        with open(landcover_classes_path) as f:
            lines = f.readlines()[1:]                            # skip header line
        lc_class = np.empty((len(lines), 6), dtype=float)
        for i, ln in enumerate(lines):
            lc_class[i, :] = [float(x) for x in ln.split()[1:]]  # cols 1-6
    # Landcover warnings
    
    base_date = datetime.datetime.strptime(selected_date_str, "%Y-%m-%d")
    rows, cols = a.shape
    geotransform = dataset.GetGeoTransform()
    scale = 1 / geotransform[1]
    projection_wkt = dataset.GetProjection()
    old_cs = osr.SpatialReference()
    old_cs.ImportFromWkt(projection_wkt) 
    old_cs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    wgs84_wkt = """GEOGCS["WGS 84",
        DATUM["WGS_1984",
            SPHEROID["WGS 84",6378137,298.257223563,
                AUTHORITY["EPSG","7030"]],
            AUTHORITY["EPSG","6326"]],
        PRIMEM["Greenwich",0,
            AUTHORITY["EPSG","8901"]],
        UNIT["degree",0.01745329251994328,
            AUTHORITY["EPSG","9122"]],
        AUTHORITY["EPSG","4326"]]"""
    new_cs = osr.SpatialReference()
    new_cs.ImportFromWkt(wgs84_wkt)
    new_cs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    transform = osr.CoordinateTransformation(old_cs, new_cs)
    widthx = dataset.RasterXSize
    heightx = dataset.RasterYSize
    geotransform = dataset.GetGeoTransform()
    #minx = geotransform[0]
    #miny = geotransform[3] + widthx * geotransform[4] + heightx * geotransform[5]
    #lonlat = transform.TransformPoint(minx, miny)
    #gdalver = float(gdal.__version__[0])
    #if gdalver == 3.:
    #    lon = lonlat[1]  # changed to gdal 3
    #    lat = lonlat[0]  # changed to gdal 3
    #else:
    #    lon = lonlat[0]  # changed to gdal 2
    #    lat = lonlat[1]  # changed to gdal 2
    centre_x = geotransform[0] + geotransform[1] * widthx  / 2.0
    centre_y = geotransform[3] + geotransform[5] * heightx / 2.0
    lon, lat = transform.TransformPoint(centre_x, centre_y)[:2]
    alt = torch.median(temp2)
    alt = alt.cpu().item()
    if alt > 0:
        alt = 3.
    location = {'longitude': lon, 'latitude': lat, 'altitude': alt}
    # After computing lat and lon
    tf = TimezoneFinder()
    timezone_name = tf.timezone_at(lat=lat, lng=lon) or "UTC"
    local_tz = pytz.timezone(timezone_name)
    # Use a sample date (today or specific) to get current UTC offset
    local_dt = local_tz.localize(base_date)
    utc = local_dt.utcoffset().total_seconds() / 3600
    print(f"[INFO] Timezone: {timezone_name}, UTC offset: {utc} hours")
    YYYY, altitude, azimuth, zen, jday, leafon, dectime, altmax = Solweig_2015a_metdata_noload(met_file, location, utc)
    temp1[temp1 < 0.] = 0.
    trunk_height = trunk if trunk is not None else temp1 * 0.25
    vegdem = temp1 + temp2
    vegdem2 = trunk_height + temp2
    bush = torch.logical_not(vegdem2 * vegdem) * vegdem
    vegdsm = temp1 + a
    vegdsm[vegdsm == a] = 0
    vegdsm2 = trunk_height + a
    vegdsm2[vegdsm2 == a] = 0
    # fveg = (temp1 > 0).float()
    amaxvalue = torch.maximum(a.max(), vegdem.max())
    buildings = a - temp2
    buildings[buildings < 2.] = 1.
    buildings[buildings >= 2.] = 0.
    valid_mask = (buildings == 1)
    if windcoeff is None and windcoeff_by_dir is None:
        windcoeff = torch.ones((rows, cols), device=device)
                    
    Knight = torch.zeros((rows, cols), device=device)
    Tgmap1 = torch.zeros((rows, cols), device=device)
    Tgmap1E = torch.zeros((rows, cols), device=device)
    Tgmap1S = torch.zeros((rows, cols), device=device)
    Tgmap1W = torch.zeros((rows, cols), device=device)
    Tgmap1N = torch.zeros((rows, cols), device=device)
    TgOut1 = torch.zeros((rows, cols), device=device)
    
    # Landcover classification based calculations 
    if landcover == 1:                                     
        (TgK_np, Tstart_np, alb_np, emis_np, TgK_wall_np, Tstart_wall_np, TmaxLST_np,
         TmaxLST_wall_np) = Tgmaps_v1(lcgrid_np, lc_class)
           
        TgK           = torch.from_numpy(TgK_np).to(device).float()
        Tstart        = torch.from_numpy(Tstart_np).to(device).float()
        alb_grid      = torch.from_numpy(alb_np).to(device).float()
        emis_grid     = torch.from_numpy(emis_np).to(device).float()
        TgK_wall = torch.as_tensor(TgK_wall_np, device=device).float()
        Tstart_wall = torch.as_tensor(Tstart_wall_np, device=device).float()
        TmaxLST = torch.as_tensor(TmaxLST_np, device=device).float()
        TmaxLST_wall = torch.as_tensor(TmaxLST_wall_np, device=device).float()
    else:
        TgK = Knight + 0.37
        Tstart = Knight - 3.41
        alb_grid = Knight + albedo_g
        emis_grid = Knight + eground
        TgK_wall = 0.37
        Tstart_wall = -3.41
        TmaxLST = 15.
        TmaxLST_wall = 15.
    
    transVeg = 3. / 100.
    # landcover = 1 # Modified
    if landcover == 1:
        lcgrid = lcgrid_torch
    else:
        lcgrid = False
    anisotropic_sky = 1
    patch_option = 2
    DOY = torch.tensor(met_file[:, 1], device=device)
    hours = torch.tensor(met_file[:, 2], device=device)
    minu = torch.tensor(met_file[:, 3], device=device)
    Ta = torch.tensor(met_file[:, 11], device=device)
    RH = torch.tensor(met_file[:, 10], device=device)
    radG = torch.tensor(met_file[:, 14], device=device)
    # Rows giving both Kdiff and Kdir use them (onlyglobal = 0 for that row); tiny negatives -> 0.
    # Other rows keep their original values and onlyglobal = 1, exactly as before.
    use_met_rad = met_radiation_rows(met_file)
    radD_np = np.where(use_met_rad, np.maximum(met_file[:, 21], 0.0), met_file[:, 21])
    radI_np = np.where(use_met_rad, np.maximum(met_file[:, 22], 0.0), met_file[:, 22])
    radD = torch.tensor(radD_np, device=device)
    radI = torch.tensor(radI_np, device=device)
    n_one = int(np.sum((met_file[:, 21] > MET_MISSING) != (met_file[:, 22] > MET_MISSING)))
    print(f"[INFO] Radiation: met-file Kdiff/Kdir used for {int(use_met_rad.sum())} of {len(use_met_rad)} rows; "
          "other rows split global radiation into diffuse/direct in the model")
    if n_one:
        print(f"[WARNING] {n_one} met rows give only one of Kdiff/Kdir; both are needed, so those rows "
              "use the model's own split of global radiation")
    P = torch.tensor(met_file[:, 12], device=device)
    Ws = torch.tensor(met_file[:, 9], device=device)

    if met_file.shape[1] > 23:
        Wdirection = torch.tensor(met_file[:, 23], device=device)
    else:
        Wdirection = torch.full((met_file.shape[0],), -999.0, device=device)

    if met_file.shape[1] > 24:
        uhii = torch.tensor(met_file[:, 24], device=device)
    else:
        uhii = torch.zeros(met_file.shape[0], device=device)

    if save_wbgt:
        Ta_np = (Ta + uhii).cpu().numpy()
        RH_np = RH.cpu().numpy()
        P_np = P.cpu().numpy()
    
        wbt_np = isobaric_wet_bulb_temperature_from_rh(p=P_np * 1000.0, T=Ta_np + 273.15, rh=RH_np, phase='liquid', method='Romps',limit=True)
        wbt = torch.tensor(wbt_np, device=device, dtype=Ta.dtype)
    # Prepare leafon based on vegetation type
    if conifer_bool:
        leafon = torch.ones((1, DOY.shape[0]), device=device)
    else:
        leafon = torch.zeros((1, DOY.shape[0]), device=device)
        if firstdayleaf > lastdayleaf:
            leaf_bool = ((DOY > firstdayleaf) | (DOY < lastdayleaf))
        else:
            leaf_bool = ((DOY > firstdayleaf) & (DOY < lastdayleaf))
        leafon[0, leaf_bool] = 1
    psi = leafon * transVeg
    psi[leafon == 0] = 0.5
    Twater = []
    height = 1.1
    height = torch.tensor(height, device=device)
    #first = torch.round(torch.tensor(height, device=device))
    first = torch.round(height.clone().detach().to(device))
    if first == 0.:
        first = torch.tensor(1., device=device)
    second = torch.round(height * 20.)
    if len(Ta) == 1:
        timestepdec = 0
    else:
        timestepdec = dectime[1] - dectime[0]
    timeadd = 0.
    firstdaytime = 1.
    start_time = time.time()
    # Calculate SVF and related parameters (remains unchanged)
    #svf, svfaveg, svfE, svfEaveg, svfEveg, svfN, svfNaveg, svfNveg, svfS, svfSaveg, svfSveg, svfveg, svfW, svfWaveg, svfWveg, vegshmat, vbshvegshmat, shmat, svftotal = svf_calculator(patch_option, amaxvalue, a, vegdsm, vegdsm2, bush, scale)

    base_path, svf_cache_dir, svftotal_cache_path, svf_zip_path, svf_npz_path = (_svf_cache_paths_from_building_dsm(building_dsm_path, number))
    
    svf_cache_available = _svf_cache_exists(building_dsm_path, number)
    
    if svf_cache_available:
        print(f"[INFO] Loading cached SVF outputs for tile {number} from {svf_cache_dir}")

        (
        svf, svfaveg, svfE, svfEaveg, svfEveg, svfN, svfNaveg, svfNveg, svfS, svfSaveg, svfSveg,
        svfveg, svfW, svfWaveg, svfWveg, vegshmat, vbshvegshmat, shmat, svftotal,) = load_cached_svf_outputs(building_dsm_path, number)

    else:
        print(f"[INFO] Cached SVF outputs not found for tile {number}. Calculating SVF.")

        (
        svf, svfaveg, svfE, svfEaveg, svfEveg, svfN, svfNaveg, svfNveg, svfS, svfSaveg, svfSveg,
        svfveg, svfW, svfWaveg, svfWveg, vegshmat, vbshvegshmat, shmat, svftotal,) = svf_calculator(
        patch_option, amaxvalue, a, vegdsm, vegdsm2, bush, scale, save_rasters=True,
        output_dir=svf_cache_dir, number=number, gdal_dsm=dataset,)
    
    svfbuveg = svf - (1.0 - svfveg) * (1.0 - transVeg)
    asvf = torch.acos(torch.sqrt(svf))
    diffsh = torch.zeros((rows, cols, shmat.shape[2]), device=device)
    for i in range(shmat.shape[2]):
        diffsh[:, :, i] = shmat[:, :, i] - (1 - vegshmat[:, :, i]) * (1 - transVeg)
    tmp = svf + svfveg - 1.0
    tmp[tmp < 0.0] = 0.0
    svfalfa = torch.asin(torch.exp(torch.log(1.0 - tmp) / 2.0))
    # Prepare lists to store results for all time steps
    UTCI_all  = []
    TMRT_all  = []
    Kup_all   = []
    Kdown_all = []
    Lup_all   = []
    Ldown_all = []
    Shadow_all= []
    wbgt_all = []
    Ta_all = []
    Wind_all = []

    CI = 1.0
    for i in np.arange(0, Ta.__len__()):
        if landcover == 1:
            if ((dectime[i] - np.floor(dectime[i]))) == 0 or (i == 0):
                Ta_      = Ta.cpu().numpy()  # Added
                Twater = np.mean(Ta_[jday[0] == np.floor(dectime[i])])  # Added
        if (dectime[i] - np.floor(dectime[i])) == 0:
            daylines = np.where(np.floor(dectime) == dectime[i])
            if daylines.__len__() > 1:
                alt = altitude[0][daylines]
                alt2 = np.where(alt > 1)
                rise = alt2[0][0]
                [_, CI, _, _, _] = clearnessindex_2013b(zen[0, i + rise + 1], jday[0, i + rise + 1], Ta[i + rise + 1],
                                                        RH[i + rise + 1] / 100., radG[i + rise + 1], location, P[i + rise + 1])
                if (CI > 1.) or (CI == np.inf):
                    CI = 1.
            else:
                CI = 1.
        Tmrt, Kdown, Kup, Ldown, Lup, Tg, ea, esky, I0, CI, shadow, firstdaytime, timestepdec, timeadd, \
        Tgmap1, Tgmap1E, Tgmap1S, Tgmap1W, Tgmap1N, Keast, Ksouth, Kwest, Knorth, Least, Lsouth, Lwest, Lnorth, \
        KsideI, TgOut1, TgOut, radIout, radDout, Lside, Lsky_patch_characteristics, CI_Tg, CI_TgG, KsideD, dRad, Kside = Solweig_2022a_calc(
            i, a, scale, rows, cols, svf, svfN, svfW, svfE, svfS, svfveg, svfNveg, svfEveg, svfSveg, svfWveg, svfaveg, svfEaveg, svfSaveg, svfWaveg, svfNaveg, vegdsm, vegdsm2, albedo_b, absK, absL, ewall, Fside, Fup, Fcyl,
            altitude[0][i], azimuth[0][i], zen[0][i], jday[0][i], usevegdem, (0 if use_met_rad[i] else onlyglobal), buildings, location, psi[0][i], landcover, lcgrid, dectime[i], altmax[0][i], dirwalls, walls, cyl, elvis, Ta[i], RH[i], radG[i], radD[i], radI[i], P[i],
            amaxvalue, bush, Twater, TgK, Tstart, alb_grid, emis_grid, TgK_wall, Tstart_wall, TmaxLST, TmaxLST_wall, first, second, svfalfa, svfbuveg, firstdaytime, timeadd, timestepdec, Tgmap1, Tgmap1E, Tgmap1S, Tgmap1W, Tgmap1N,
            CI, TgOut1, diffsh, shmat, vegshmat, vbshvegshmat, anisotropic_sky, asvf, patch_option)
        # Create matrices for meteorological parameters for the current time step
        RH_mat = torch.zeros((rows, cols), device=device) + RH[i]
        Tmrt_mat = torch.zeros((rows, cols), device=device) + Tmrt
        if windcoeff_by_dir is not None:
            wd_i = float(Wdirection[i].detach().cpu().item())
            dir_bin = nearest_wind_dir_30(wd_i)

            if dir_bin is None:
                coeff_i = torch.ones((rows, cols), device=device)
            else:
                coeff_i = windcoeff_by_dir[dir_bin]
        else:
            coeff_i = windcoeff

        va10m_mat = coeff_i * Ws[i]
        va10m_mat = torch.clamp(va10m_mat, min=0.15) #WGBT works for u > 0.15 m/s
        Ta_mat = torch.zeros((rows, cols), device=device) + Ta[i] + uhii[i]
        #wind_factor = torch.pow(va10m_mat, -0.25)
        #uhi_term = (2.0 - svf - fveg) * uhii[i] * wind_factor
        #Ta_mat = Ta_mat + uhi_term
        
        if save_wbgt:
            coef = 6.3 / 0.46821
            hcg = coef*torch.pow(va10m_mat, 0.6)
            bgt_mat = black_globe_temperature(hcg, Tmrt_mat, Ta_mat, emissivity=0.95)
            cond = shadow < 0.1
            wbgt_sun = 0.7 * wbt[i] + 0.3 * bgt_mat
            wbgt_shade = 0.7 * wbt[i] + 0.2 * bgt_mat + 0.1 * Ta_mat
            wbgt_mat = torch.where(cond, wbgt_sun, wbgt_shade)
        
        UTCI_mat = utci_calculator(Ta_mat, RH_mat, Tmrt_mat, va10m_mat)
        UTCI = torch.full(UTCI_mat.shape, float('nan'), device=device)
        UTCI[valid_mask] = UTCI_mat[valid_mask]
        # Append results (converted to CPU numpy arrays) to the lists
        UTCI_all.append(UTCI.cpu().numpy())
        TMRT_all.append(Tmrt.cpu().numpy())
        Kup_all.append(Kup.cpu().numpy())
        Kdown_all.append(Kdown.cpu().numpy())
        Lup_all.append(Lup.cpu().numpy())
        Ldown_all.append(Ldown.cpu().numpy())
        Shadow_all.append(shadow.cpu().numpy())
        if save_wbgt:
            wbgt_all.append(wbgt_mat.cpu().numpy())
        if save_ta:
            Ta_all.append(Ta_mat.cpu().numpy())
        if save_wind:
            Wind_all.append(va10m_mat.cpu().numpy())

    # Convert the lists to numpy arrays with shape (time_steps, rows, cols)
    UTCI_all  = np.array(UTCI_all)
    TMRT_all  = np.array(TMRT_all)
    Kup_all   = np.array(Kup_all)
    Kdown_all = np.array(Kdown_all)
    Lup_all   = np.array(Lup_all)
    Ldown_all = np.array(Ldown_all)
    Shadow_all= np.array(Shadow_all)
    if save_wbgt:
        wbgt_all = np.array(wbgt_all)
    if save_ta:
        Ta_all = np.array(Ta_all)
    if save_wind:
        Wind_all = np.array(Wind_all)

    # Write a multi-band GeoTIFF for UTCI (each band corresponds to one time step)
    driver = gdal.GetDriverByName('GTiff')
    create_options = geotiff_creation_options(band_interleave)
    out_file_path = os.path.join(output_path, f'UTCI_{number}.tif')
    num_bands = UTCI_all.shape[0]
    out_dataset = driver.Create(out_file_path, cols, rows, num_bands, gdal.GDT_Float32, options=create_options)
    out_dataset.SetGeoTransform(dataset.GetGeoTransform())
    out_dataset.SetProjection(dataset.GetProjection())
    for band in range(num_bands):
        out_band = out_dataset.GetRasterBand(band + 1)
        out_band.WriteArray(UTCI_all[band])
        out_band.FlushCache()
        hour = int(hours[band].cpu().item())
        minute = int(minu[band].cpu().item())
        timestamp = base_date.replace(hour=hour, minute=minute).isoformat()
        out_band.SetMetadata({'Time': timestamp})
    out_dataset = None
    # Optionally, you can similarly write TMRT to a single multi-band file:
    if save_tmrt:
        out_file_path_op = os.path.join(output_path, f'TMRT_{number}.tif')
        num_bands_op = TMRT_all.shape[0]
        out_dataset_op = driver.Create(out_file_path_op, cols, rows, num_bands_op, gdal.GDT_Float32, options=create_options)
        out_dataset_op.SetGeoTransform(dataset.GetGeoTransform())
        out_dataset_op.SetProjection(dataset.GetProjection())
        for band in range(num_bands_op):
            out_band = out_dataset_op.GetRasterBand(band + 1)
            out_band.WriteArray(TMRT_all[band])
            out_band.FlushCache()
            hour = int(hours[band].cpu().item())
            minute = int(minu[band].cpu().item())
            timestamp = base_date.replace(hour=hour, minute=minute).isoformat()
            out_band.SetMetadata({'Time': timestamp})
        out_dataset_op = None

    if save_svf and not svf_cache_available:
        out_file_path_op = os.path.join(output_path, f"SVF_{number}.tif")
        SVF = svftotal.detach().cpu().numpy().astype(np.float32)

        out_dataset_op = driver.Create(
            out_file_path_op,
            cols,
            rows,
            1,
            gdal.GDT_Float32,
            options=create_options,
        )
        out_dataset_op.SetGeoTransform(dataset.GetGeoTransform())
        out_dataset_op.SetProjection(dataset.GetProjection())

        out_band = out_dataset_op.GetRasterBand(1)
        out_band.WriteArray(SVF)
        out_band.FlushCache()

        out_dataset_op = None
    elif save_svf and svf_cache_available:
        print(
            f"[INFO] SVF cache already exists for tile {number}; "
            f"skipping duplicate SVF_{number}.tif write."
        )
                    
    if save_kup:
        out_file_path_op = os.path.join(output_path, f'Kup_{number}.tif')
        num_bands_op = Kup_all.shape[0]
        out_dataset_op = driver.Create(out_file_path_op, cols, rows, num_bands_op, gdal.GDT_Float32, options=create_options)
        out_dataset_op.SetGeoTransform(dataset.GetGeoTransform())
        out_dataset_op.SetProjection(dataset.GetProjection())
        for band in range(num_bands_op):
            out_band = out_dataset_op.GetRasterBand(band + 1)
            out_band.WriteArray(Kup_all[band])
            out_band.FlushCache()
            hour = int(hours[band].cpu().item())
            minute = int(minu[band].cpu().item())
            timestamp = base_date.replace(hour=hour, minute=minute).isoformat()
            out_band.SetMetadata({'Time': timestamp})
        out_dataset_op = None
    if save_kdown:
        out_file_path_op = os.path.join(output_path, f'Kdown_{number}.tif')
        num_bands_op = Kdown_all.shape[0]
        out_dataset_op = driver.Create(out_file_path_op, cols, rows, num_bands_op, gdal.GDT_Float32, options=create_options)
        out_dataset_op.SetGeoTransform(dataset.GetGeoTransform())
        out_dataset_op.SetProjection(dataset.GetProjection())
        for band in range(num_bands_op):
            out_band = out_dataset_op.GetRasterBand(band + 1)
            out_band.WriteArray(Kdown_all[band])
            out_band.FlushCache()
            hour = int(hours[band].cpu().item())
            minute = int(minu[band].cpu().item())
            timestamp = base_date.replace(hour=hour, minute=minute).isoformat()
            out_band.SetMetadata({'Time': timestamp})
        out_dataset_op = None
    if save_lup:
        out_file_path_op = os.path.join(output_path, f'Lup_{number}.tif')
        num_bands_op = Lup_all.shape[0]
        out_dataset_op = driver.Create(out_file_path_op, cols, rows, num_bands_op, gdal.GDT_Float32, options=create_options)
        out_dataset_op.SetGeoTransform(dataset.GetGeoTransform())
        out_dataset_op.SetProjection(dataset.GetProjection())
        for band in range(num_bands_op):
            out_band = out_dataset_op.GetRasterBand(band + 1)
            out_band.WriteArray(Lup_all[band])
            out_band.FlushCache()
            hour = int(hours[band].cpu().item())
            minute = int(minu[band].cpu().item())
            timestamp = base_date.replace(hour=hour, minute=minute).isoformat()
            out_band.SetMetadata({'Time': timestamp})
        out_dataset_op = None
    if save_ldown:
        out_file_path_op = os.path.join(output_path, f'Ldown_{number}.tif')
        num_bands_op = Ldown_all.shape[0]
        out_dataset_op = driver.Create(out_file_path_op, cols, rows, num_bands_op, gdal.GDT_Float32, options=create_options)
        out_dataset_op.SetGeoTransform(dataset.GetGeoTransform())
        out_dataset_op.SetProjection(dataset.GetProjection())
        for band in range(num_bands_op):
            out_band = out_dataset_op.GetRasterBand(band + 1)
            out_band.WriteArray(Ldown_all[band])
            out_band.FlushCache()
            hour = int(hours[band].cpu().item())
            minute = int(minu[band].cpu().item())
            timestamp = base_date.replace(hour=hour, minute=minute).isoformat()
            out_band.SetMetadata({'Time': timestamp})
        out_dataset_op = None
    if save_shadow:
        out_file_path_op = os.path.join(output_path, f'Shadow_{number}.tif')
        num_bands_op = Shadow_all.shape[0]
        out_dataset_op = driver.Create(out_file_path_op, cols, rows, num_bands_op, gdal.GDT_Float32, options=create_options)
        out_dataset_op.SetGeoTransform(dataset.GetGeoTransform())
        out_dataset_op.SetProjection(dataset.GetProjection())
        for band in range(num_bands_op):
            out_band = out_dataset_op.GetRasterBand(band + 1)
            out_band.WriteArray(Shadow_all[band])
            out_band.FlushCache()
            hour = int(hours[band].cpu().item())
            minute = int(minu[band].cpu().item())
            timestamp = base_date.replace(hour=hour, minute=minute).isoformat()
            out_band.SetMetadata({'Time': timestamp})
        out_dataset_op = None
    if save_wbgt:
        out_file_path_op = os.path.join(output_path, f'WBGT_{number}.tif')
        num_bands_op = wbgt_all.shape[0]
        out_dataset_op = driver.Create(out_file_path_op, cols, rows, num_bands_op, gdal.GDT_Float32, options=create_options)
        out_dataset_op.SetGeoTransform(dataset.GetGeoTransform())
        out_dataset_op.SetProjection(dataset.GetProjection())
        for band in range(num_bands_op):
            out_band = out_dataset_op.GetRasterBand(band + 1)
            out_band.WriteArray(wbgt_all[band])
            out_band.FlushCache()
            hour = int(hours[band].cpu().item())
            minute = int(minu[band].cpu().item())
            timestamp = base_date.replace(hour=hour, minute=minute).isoformat()
            out_band.SetMetadata({'Time': timestamp})
        out_dataset_op = None

    if save_ta:
        out_file_path_op = os.path.join(output_path, f'Ta_{number}.tif')
        num_bands_op = Ta_all.shape[0]
        out_dataset_op = driver.Create(out_file_path_op, cols, rows, num_bands_op, gdal.GDT_Float32, options=create_options)
        out_dataset_op.SetGeoTransform(dataset.GetGeoTransform())
        out_dataset_op.SetProjection(dataset.GetProjection())
        for band in range(num_bands_op):
            out_band = out_dataset_op.GetRasterBand(band + 1)
            out_band.WriteArray(Ta_all[band])
            out_band.FlushCache()
            hour = int(hours[band].cpu().item())
            minute = int(minu[band].cpu().item())
            timestamp = base_date.replace(hour=hour, minute=minute).isoformat()
            out_band.SetMetadata({'Time': timestamp})
        out_dataset_op = None

    if save_wind:
        out_file_path_op = os.path.join(output_path, f'Wind_{number}.tif')
        num_bands_op = Wind_all.shape[0]
        out_dataset_op = driver.Create(out_file_path_op, cols, rows, num_bands_op, gdal.GDT_Float32, options=create_options)
        out_dataset_op.SetGeoTransform(dataset.GetGeoTransform())
        out_dataset_op.SetProjection(dataset.GetProjection())
        for band in range(num_bands_op):
            out_band = out_dataset_op.GetRasterBand(band + 1)
            out_band.WriteArray(Wind_all[band])
            out_band.FlushCache()
            hour = int(hours[band].cpu().item())
            minute = int(minu[band].cpu().item())
            timestamp = base_date.replace(hour=hour, minute=minute).isoformat()
            out_band.SetMetadata({'Time': timestamp})
        out_dataset_op = None

    # Clean up datasets
    dataset = None
    dataset2 = None
    dataset3 = None
    dataset4 = None
    dataset5 = None
    dataset6 = None
    dataset7 = None
    end_time = time.time()
    time_taken = end_time - start_time
    print(f"Time taken to execute tile {number}: {time_taken:.2f} seconds")

