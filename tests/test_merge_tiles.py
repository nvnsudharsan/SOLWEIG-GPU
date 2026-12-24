"""Merging tile outputs with a middle cut of each overlap (solweig_gpu.merge_tiles)."""
import os

import numpy as np
import pytest

gdal = pytest.importorskip("osgeo.gdal")

from solweig_gpu.merge_tiles import merge_tiles, keep_window  # noqa: E402

BAD = 999.0


def _write(path, arr, gt):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    ds = gdal.GetDriverByName("GTiff").Create(path, arr.shape[2], arr.shape[1], arr.shape[0], gdal.GDT_Float32)
    ds.SetGeoTransform(gt)
    for b in range(arr.shape[0]):
        band = ds.GetRasterBand(b + 1)
        band.WriteArray(arr[b])
        band.SetMetadata({"Time": f"2020-01-01 {b:02d}:00:00"})
    ds = None


def _make_run(tmp_path, truth, T, O, edge=2, var="UTCI"):
    """Cut ``truth`` like preprocessor.create_tiles_to_folder and spoil ``edge`` px on every inner tile edge."""
    nb, H, W = truth.shape
    out = tmp_path / "output_folder"
    for i in range(0, W, T):
        for j in range(0, H, T):
            w, h = min(T + O, W - i), min(T + O, H - j)
            t = truth[:, j:j + h, i:i + w].copy()
            if i > 0:
                t[:, :, :edge] = BAD                 # left edge cannot see the tile to the left
            if i + w < W:
                t[:, :, w - edge:] = BAD             # right edge cannot see past the buffer
            if j > 0:
                t[:, :edge, :] = BAD
            if j + h < H:
                t[:, h - edge:, :] = BAD
            _write(str(out / f"{i}_{j}" / f"{var}_{i}_{j}.tif"), t, (100.0 + i * 3, 3.0, 0, 500.0 - j * 3, 0, -3.0))
    return str(out)


def _read(path):
    ds = gdal.Open(path)
    a = ds.ReadAsArray()
    gt = ds.GetGeoTransform()
    md = ds.GetRasterBand(min(2, ds.RasterCount)).GetMetadata()
    ds = None
    return (a if a.ndim == 3 else a[None]), gt, md


@pytest.mark.parametrize("W,H,T,O", [(40, 40, 20, 8),   # 2 x 2 tiles
                                     (37, 29, 10, 8),   # ragged last tiles, including 7 px and 9 px slivers
                                     (25, 12, 10, 6)])  # one tile row
def test_middle_cut_recovers_truth(tmp_path, W, H, T, O):
    rng = np.random.default_rng(0)
    truth = rng.normal(30, 3, size=(3, H, W)).astype("float32")
    folder = _make_run(tmp_path, truth, T, O)
    r = merge_tiles(folder, "UTCI", str(tmp_path / "m.tif"))
    assert (r["tile_size"], r["overlap"], r["width"], r["height"]) == (T, O, W, H)
    merged, gt, md = _read(str(tmp_path / "m.tif"))
    np.testing.assert_array_equal(merged, truth)
    assert gt == (100.0, 3.0, 0, 500.0, 0, -3.0)
    assert md == {"Time": "2020-01-01 01:00:00"}


def test_last_wins_keeps_seam_line(tmp_path):
    truth = np.full((1, 40, 40), 30.0, dtype="float32")
    folder = _make_run(tmp_path, truth, 20, 8)
    merge_tiles(folder, "UTCI", str(tmp_path / "lw.tif"), method="last_wins")
    merged = _read(str(tmp_path / "lw.tif"))[0][0]
    assert np.all(merged[:, 20:22] == BAD)  # the later tile's bad left edge is a line at the seam
    assert np.all(merged[20:22, :] == BAD)  # and at the horizontal seam
    assert np.all(merged[:20, :20] == 30.0)


def test_single_tile_and_explicit_sizes(tmp_path):
    truth = np.arange(2 * 6 * 9, dtype="float32").reshape(2, 6, 9)
    folder = _make_run(tmp_path, truth, 50, 4)
    merge_tiles(folder, "UTCI", str(tmp_path / "s.tif"))
    np.testing.assert_array_equal(_read(str(tmp_path / "s.tif"))[0], truth)
    folder2 = _make_run(tmp_path / "b", np.zeros((1, 40, 40), "float32"), 20, 8)
    with pytest.raises(ValueError):
        merge_tiles(folder2, "UTCI", str(tmp_path / "x.tif"), overlap=100)
    with pytest.raises(ValueError):
        merge_tiles(folder2, "UTCI", str(tmp_path / "x.tif"), tile_size=30)


def test_keep_window_halves():
    # middle tile of a 3-tile row: gives up 4 px on the left, keeps 4 px of its 8 px buffer
    assert keep_window(20, 0, 28, 10, 20, 8, 60, 10) == (4, 24, 0, 10)
    # last tile keeps everything to the domain edge
    assert keep_window(40, 0, 20, 10, 20, 8, 60, 10) == (4, 20, 0, 10)
