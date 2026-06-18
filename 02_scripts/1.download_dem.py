# -*- coding: utf-8 -*-
"""
download_dem.py

功能：
1. 下载 Copernicus DEM GLO-30 数据
2. 拼接 DEM 瓦片
3. 按项目边界裁剪 DEM
4. 输出 DEM 标准边界
5. 生成 DEM 目视检查图

注意：
Copernicus_DSM_COG_10 中的 10 表示 1.0 arc-second，约 30m，
不是 10m 分辨率。Sierra Leone 区域公开可用的是 GLO-30。
"""

from pathlib import Path
import math
import requests
import geopandas as gpd
import rasterio
from rasterio.merge import merge
from rasterio.mask import mask
from rasterio.plot import show
from shapely.geometry import box, mapping
import matplotlib.pyplot as plt


# =========================================================
# 1. 项目路径设置
# =========================================================

PROJECT_ROOT = Path(r"D:\mineral exploration")

RAW_DEM_DIR = PROJECT_ROOT / "01_data" / "raw" / "dem" / "copernicus_glo30"
PROCESSED_DEM_DIR = PROJECT_ROOT / "01_data" / "processed" / "dem"
FIGURE_DIR = PROJECT_ROOT / "04_reports" / "figures" / "dem"

AOI_FILE = PROJECT_ROOT / "01_data" / "aoi" / "aoi_boundary.geojson"

RAW_DEM_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DEM_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)


# =========================================================
# 2. 如果没有 AOI 文件，使用 Kenema 默认范围
# =========================================================

DEFAULT_BBOX = (-11.6, 7.5, -10.6, 8.3)  # lon_min, lat_min, lon_max, lat_max

AWS_BASE = "https://copernicus-dem-30m.s3.amazonaws.com"


# =========================================================
# 3. 工具函数
# =========================================================

def format_lat(lat_int: int) -> str:
    if lat_int >= 0:
        return f"N{lat_int:02d}"
    return f"S{abs(lat_int):02d}"


def format_lon(lon_int: int) -> str:
    if lon_int >= 0:
        return f"E{lon_int:03d}"
    return f"W{abs(lon_int):03d}"


def get_tile_name(lat_int: int, lon_int: int) -> str:
    lat_text = format_lat(lat_int)
    lon_text = format_lon(lon_int)
    return f"Copernicus_DSM_COG_10_{lat_text}_00_{lon_text}_00_DEM"


def get_required_tiles(bounds):
    lon_min, lat_min, lon_max, lat_max = bounds

    lon_start = math.floor(lon_min)
    lon_end = math.floor(lon_max)
    lat_start = math.floor(lat_min)
    lat_end = math.floor(lat_max)

    tiles = []

    for lat in range(lat_start, lat_end + 1):
        for lon in range(lon_start, lon_end + 1):
            tile = get_tile_name(lat, lon)
            url = f"{AWS_BASE}/{tile}/{tile}.tif"
            out_file = RAW_DEM_DIR / f"{tile}.tif"
            tiles.append((tile, url, out_file))

    return tiles


def download_file(url, out_file):
    if out_file.exists() and out_file.stat().st_size > 0:
        print(f"[SKIP] 文件已存在: {out_file.name}")
        return True

    print(f"[DOWNLOAD] {url}")

    try:
        with requests.get(url, stream=True, timeout=60) as response:
            if response.status_code != 200:
                print(f"[MISS] 无法下载，HTTP {response.status_code}: {url}")
                return False

            total_size = int(response.headers.get("content-length", 0))
            downloaded_size = 0

            with open(out_file, "wb") as f:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
                        downloaded_size += len(chunk)

                        if total_size > 0:
                            percent = downloaded_size / total_size * 100
                            print(f"\r    下载进度: {percent:5.1f}%", end="")

            print()
            return True

    except Exception as e:
        print(f"[ERROR] 下载失败: {url}")
        print(e)
        return False


def load_aoi():
    if AOI_FILE.exists():
        print(f"[AOI] 使用项目边界: {AOI_FILE}")
        aoi = gpd.read_file(AOI_FILE)

        if aoi.crs is None:
            raise ValueError("AOI 文件没有 CRS，请先定义坐标系。")

        aoi = aoi.to_crs("EPSG:4326")
        bounds = aoi.total_bounds
        return aoi, bounds

    print("[AOI] 未找到 AOI 文件，使用 Kenema 默认范围。")
    geom = box(*DEFAULT_BBOX)
    aoi = gpd.GeoDataFrame({"id": [1]}, geometry=[geom], crs="EPSG:4326")
    bounds = DEFAULT_BBOX
    return aoi, bounds


# =========================================================
# 4. 主流程
# =========================================================

def main():
    print("=" * 80)
    print("下载并裁剪 Copernicus DEM GLO-30")
    print("=" * 80)

    aoi, bounds = load_aoi()
    print(f"[BOUNDS] {bounds}")

    tiles = get_required_tiles(bounds)

    print("\n[1] 需要下载的 DEM 瓦片:")
    for tile, _, _ in tiles:
        print(f"    {tile}")

    print("\n[2] 开始下载 DEM 瓦片...")
    downloaded_files = []

    for _, url, out_file in tiles:
        ok = download_file(url, out_file)
        if ok:
            downloaded_files.append(out_file)

    if not downloaded_files:
        raise RuntimeError("没有成功下载任何 DEM 瓦片，请检查网络或 AOI 范围。")

    print(f"\n[OK] 可用 DEM 瓦片数量: {len(downloaded_files)}")

    print("\n[3] 拼接 DEM...")

    src_files = [rasterio.open(fp) for fp in downloaded_files]
    mosaic, mosaic_transform = merge(src_files)

    mosaic_meta = src_files[0].meta.copy()
    mosaic_meta.update({
        "driver": "GTiff",
        "height": mosaic.shape[1],
        "width": mosaic.shape[2],
        "transform": mosaic_transform,
        "compress": "lzw",
        "nodata": src_files[0].nodata,
    })

    mosaic_file = PROCESSED_DEM_DIR / "dem_mosaic.tif"

    with rasterio.open(mosaic_file, "w", **mosaic_meta) as dst:
        dst.write(mosaic)

    for src in src_files:
        src.close()

    print(f"[SAVED] {mosaic_file}")

    print("\n[4] 按 AOI 裁剪 DEM...")

    with rasterio.open(mosaic_file) as src:
        aoi_proj = aoi.to_crs(src.crs)
        geoms = [mapping(geom) for geom in aoi_proj.geometry]

        clipped, clipped_transform = mask(
            src,
            geoms,
            crop=True,
            nodata=src.nodata,
        )

        clipped_meta = src.meta.copy()
        clipped_meta.update({
            "height": clipped.shape[1],
            "width": clipped.shape[2],
            "transform": clipped_transform,
            "compress": "lzw",
        })

    clipped_file = PROCESSED_DEM_DIR / "dem_clip.tif"

    with rasterio.open(clipped_file, "w", **clipped_meta) as dst:
        dst.write(clipped)

    print(f"[SAVED] {clipped_file}")

    print("\n[5] 生成 DEM 标准边界...")

    with rasterio.open(clipped_file) as src:
        dem = src.read(1, masked=True)

        plt.figure(figsize=(10, 8))

        image = plt.imshow(dem, cmap="terrain")

        plt.title("DEM Preview")
        plt.xlabel("X")
        plt.ylabel("Y")

        plt.colorbar(image, label="Elevation")

        plt.tight_layout()
        plt.savefig(preview_file, dpi=300)
        plt.close()

    print(f"[SAVED] {preview_file}")

    print("\n完成。")
    print("=" * 80)


if __name__ == "__main__":
    main()
