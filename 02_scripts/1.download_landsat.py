# -*- coding: utf-8 -*-
"""
1.download_landsat.py

功能：
1. 读取 DEM 标准边界 dem_boundary.geojson
2. 搜索 Sierra Leone / Kenema 旱季 Landsat 8/9 Collection 2 Level-2 数据
3. 优先选择少云影像，并检查覆盖率
4. 读取 Surface Reflectance 与 Surface Temperature 波段
5. 使用 QA_PIXEL 进行云、云影、雪、水体、无效像元掩膜
6. 按 DEM 边界裁剪，并统一投影到 UTM Zone 29N
7. 多景 median composite
8. 输出 Landsat 旱季合成影像

输出：
01_data/processed/landsat/landsat_dry_median_30m.tif

波段顺序：
1 blue
2 green
3 red
4 nir08
5 swir16
6 swir22
7 surface_temperature_celsius
"""

from pathlib import Path
import json
import warnings
import numpy as np

import geopandas as gpd
import rasterio
from rasterio.mask import mask
from rasterio.vrt import WarpedVRT
from rasterio.enums import Resampling
from rasterio.warp import reproject
from rasterio.transform import from_origin
from shapely.geometry import mapping, shape, box
from shapely.ops import unary_union

from pystac_client import Client
import planetary_computer

warnings.filterwarnings("ignore")


# =========================================================
# 1. 项目路径
# =========================================================

PROJECT_ROOT = Path("D:/mineral exploration")

DEM_FILE = PROJECT_ROOT / "01_data" / "processed" / "dem" / "dem_clip.tif"
DEM_BOUNDARY = PROJECT_ROOT / "01_data" / "processed" / "dem" / "dem_boundary.geojson"

OUT_DIR = PROJECT_ROOT / "01_data" / "processed" / "landsat"
REPORT_DIR = PROJECT_ROOT / "04_reports" / "landsat"

OUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# =========================================================
# 2. 参数设置
# =========================================================

DRY_SEASON_RANGES = [
    "2022-11-01/2023-04-30",
    "2023-11-01/2024-04-30",
    "2024-11-01/2025-04-30",
    "2025-11-01/2026-04-30",
]

# Landsat 云洞较多，因此这里放宽检索条件。
# 后续会用 QA_PIXEL 严格云掩膜，不是直接使用高云影像。
MAX_CLOUD = 60
MAX_CANDIDATES = 200
MAX_DOWNLOAD_SCENES = 25
TARGET_COVERAGE = 99.0
TARGET_RESOLUTION = 30
TARGET_CRS = "EPSG:32629"

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
COLLECTION = "landsat-c2-l2"
NODATA = -9999.0

REFLECTANCE_BANDS = ["blue", "green", "red", "nir08", "swir16", "swir22"]
THERMAL_BAND = "lwir11"
QA_BAND = "qa_pixel"
OUTPUT_BANDS = REFLECTANCE_BANDS + ["surface_temperature_celsius"]

BAND_DESCRIPTIONS = {
    "blue": "Landsat SR Blue",
    "green": "Landsat SR Green",
    "red": "Landsat SR Red",
    "nir08": "Landsat SR NIR",
    "swir16": "Landsat SR SWIR1",
    "swir22": "Landsat SR SWIR2",
    "surface_temperature_celsius": "Landsat Surface Temperature Celsius",
}


# =========================================================
# 3. 基础函数
# =========================================================

def load_boundary():
    if not DEM_BOUNDARY.exists():
        raise FileNotFoundError(f"找不到 DEM 标准边界: {DEM_BOUNDARY}")

    boundary = gpd.read_file(DEM_BOUNDARY)
    if boundary.crs is None:
        raise ValueError("dem_boundary.geojson 没有 CRS。")

    boundary_wgs84 = boundary.to_crs("EPSG:4326")
    bbox = boundary_wgs84.total_bounds.tolist()
    aoi_geom = unary_union(boundary_wgs84.geometry)

    return boundary, bbox, aoi_geom


def get_reference_grid():
    if not DEM_FILE.exists():
        raise FileNotFoundError(f"找不到 DEM 文件: {DEM_FILE}")

    with rasterio.open(DEM_FILE) as dem:
        dem_bounds = dem.bounds
        dem_crs = dem.crs

    dem_box = gpd.GeoDataFrame(
        {"id": [1]},
        geometry=[box(dem_bounds.left, dem_bounds.bottom, dem_bounds.right, dem_bounds.top)],
        crs=dem_crs,
    ).to_crs(TARGET_CRS)

    minx, miny, maxx, maxy = dem_box.total_bounds

    width = int(np.ceil((maxx - minx) / TARGET_RESOLUTION))
    height = int(np.ceil((maxy - miny) / TARGET_RESOLUTION))
    transform = from_origin(minx, maxy, TARGET_RESOLUTION, TARGET_RESOLUTION)

    profile = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": len(OUTPUT_BANDS),
        "dtype": "float32",
        "crs": TARGET_CRS,
        "transform": transform,
        "nodata": NODATA,
        "compress": "lzw",
        "tiled": True,
        "blockxsize": 512,
        "blockysize": 512,
    }

    return profile


def item_geometry(item):
    return shape(item.geometry)


def calculate_coverage(item, aoi_geom):
    geom = item_geometry(item)
    inter = geom.intersection(aoi_geom)
    if aoi_geom.area == 0:
        return 0.0
    return inter.area / aoi_geom.area * 100


# =========================================================
# 4. 搜索和选择影像
# =========================================================

def search_one_window(catalog, bbox, date_range, aoi_geom):
    print(f"\n[SEARCH] Landsat 旱季窗口: {date_range}")

    search = catalog.search(
        collections=[COLLECTION],
        bbox=bbox,
        datetime=date_range,
        query={
            "eo:cloud_cover": {"lt": MAX_CLOUD},
            "platform": {"in": ["landsat-8", "landsat-9"]},
        },
        max_items=MAX_CANDIDATES,
    )

    items = list(search.items())
    records = []

    for item in items:
        if THERMAL_BAND not in item.assets or QA_BAND not in item.assets:
            continue

        records.append({
            "item": item,
            "id": item.id,
            "date": item.datetime.strftime("%Y-%m-%d"),
            "cloud": float(item.properties.get("eo:cloud_cover", 999)),
            "coverage": calculate_coverage(item, aoi_geom),
            "platform": item.properties.get("platform", "unknown"),
            "path": item.properties.get("landsat:wrs_path", "unknown"),
            "row": item.properties.get("landsat:wrs_row", "unknown"),
            "date_range": date_range,
        })

    print(f"[FOUND] 可用候选影像数量: {len(records)}")
    return records


def search_items(bbox, aoi_geom):
    catalog = Client.open(STAC_URL)

    records = []
    for date_range in DRY_SEASON_RANGES:
        records.extend(search_one_window(catalog, bbox, date_range, aoi_geom))

    if not records:
        raise RuntimeError("没有找到 Landsat 8/9 旱季少云 Level-2 数据。")

    unique = {}
    for rec in records:
        unique[rec["id"]] = rec
    records = list(unique.values())

    records = sorted(records, key=lambda x: (-x["coverage"], x["cloud"], x["date"]))

    print("\n[TOP] Landsat 候选影像前 20 景:")
    for i, rec in enumerate(records[:20], 1):
        print(
            f"{i:02d}. {rec['date']} | {rec['platform']} | "
            f"path/row={rec['path']}/{rec['row']} | "
            f"cloud={rec['cloud']:.2f}% | coverage={rec['coverage']:.2f}%"
        )

    selected = select_full_coverage(records, aoi_geom)
    return selected, records


def select_full_coverage(records, aoi_geom):
    print("\n[SELECT] 选择覆盖全区并尽量补充云洞的 Landsat 影像组合...")

    selected = []
    remaining = records.copy()
    covered_geom = None
    reached_full_coverage = False

    while remaining and len(selected) < MAX_DOWNLOAD_SCENES:
        best = None
        best_new_area = -1

        for rec in remaining:
            geom = item_geometry(rec["item"]).intersection(aoi_geom)
            new_geom = geom if covered_geom is None else geom.difference(covered_geom)
            new_area = new_geom.area

            if best is None:
                best = rec
                best_new_area = new_area
            else:
                # 覆盖率未达到目标前，优先新增覆盖面积。
                if not reached_full_coverage:
                    if new_area > best_new_area:
                        best = rec
                        best_new_area = new_area
                    elif abs(new_area - best_new_area) < 1e-12 and rec["cloud"] < best["cloud"]:
                        best = rec
                        best_new_area = new_area
                # 覆盖率达到目标后，继续选择低云影像用于补云洞。
                else:
                    if rec["cloud"] < best["cloud"]:
                        best = rec
                        best_new_area = new_area
                    elif abs(rec["cloud"] - best["cloud"]) < 1e-12 and rec["coverage"] > best["coverage"]:
                        best = rec
                        best_new_area = new_area

        if best is None:
            break

        # 如果还没有达到全覆盖，但当前影像没有新增覆盖面积，则停止几何补充。
        if not reached_full_coverage and best_new_area <= 0:
            reached_full_coverage = True
            continue

        selected.append(best)
        best_geom = item_geometry(best["item"]).intersection(aoi_geom)
        covered_geom = best_geom if covered_geom is None else covered_geom.union(best_geom)

        coverage_now = covered_geom.area / aoi_geom.area * 100

        print(
            f"选择 {len(selected):02d}: {best['date']} | {best['platform']} | "
            f"cloud={best['cloud']:.2f}% | single={best['coverage']:.2f}% | total={coverage_now:.2f}%"
        )

        remaining = [r for r in remaining if r["id"] != best["id"]]

        if coverage_now >= TARGET_COVERAGE:
            reached_full_coverage = True

    final_coverage = 0.0 if covered_geom is None else covered_geom.area / aoi_geom.area * 100
    print(f"\n[COVERAGE] Landsat 组合几何覆盖率: {final_coverage:.2f}%")
    print(f"[SELECTED] 最终参与合成影像数量: {len(selected)}")

    if final_coverage < TARGET_COVERAGE:
        print("[WARNING] 几何覆盖率不足，合成影像可能存在边界空洞。")

    return selected


# =========================================================
# 5. 读取、云掩膜、对齐
# =========================================================

def read_asset_to_reference(item, asset_name, boundary, reference_profile, resampling):
    signed = planetary_computer.sign(item)

    if asset_name not in signed.assets:
        raise KeyError(f"影像 {item.id} 缺少资产: {asset_name}")

    href = signed.assets[asset_name].href

    with rasterio.open(href) as src:
        boundary_src = boundary.to_crs(src.crs)
        geoms = [mapping(geom) for geom in boundary_src.geometry]

        with WarpedVRT(src, resampling=resampling) as vrt:
            clipped, clipped_transform = mask(
                vrt,
                geoms,
                crop=True,
                nodata=src.nodata,
            )

            clipped_profile = vrt.profile.copy()
            clipped_profile.update({
                "height": clipped.shape[1],
                "width": clipped.shape[2],
                "transform": clipped_transform,
                "crs": vrt.crs,
            })

        src_nodata = src.nodata

    src_array = clipped[0]

    dst_array = np.full(
        (reference_profile["height"], reference_profile["width"]),
        NODATA,
        dtype=np.float32,
    )

    reproject(
        source=src_array,
        destination=dst_array,
        src_transform=clipped_profile["transform"],
        src_crs=clipped_profile["crs"],
        src_nodata=src_nodata,
        dst_transform=reference_profile["transform"],
        dst_crs=reference_profile["crs"],
        dst_nodata=NODATA,
        resampling=resampling,
    )

    return dst_array


def build_landsat_valid_mask(qa):
    qa_uint = qa.astype(np.uint16)
    invalid_bits = [0, 1, 2, 3, 4, 5, 7]
    mask_valid = np.ones(qa_uint.shape, dtype=bool)

    for bit in invalid_bits:
        mask_valid &= ((qa_uint & (1 << bit)) == 0)

    return mask_valid


def scale_reflectance(arr):
    out = arr.astype(np.float32)
    out[out == NODATA] = np.nan
    out = out * 0.0000275 - 0.2
    return out


def scale_temperature_celsius(arr):
    out = arr.astype(np.float32)
    out[out == NODATA] = np.nan
    out = out * 0.00341802 + 149.0 - 273.15
    return out


def process_one_scene(rec, boundary, reference_profile):
    item = rec["item"]
    print("-" * 80)
    print(
        f"[PROCESS] {rec['date']} | {rec['platform']} | "
        f"cloud={rec['cloud']:.2f}% | coverage={rec['coverage']:.2f}%"
    )

    qa = read_asset_to_reference(
        item,
        QA_BAND,
        boundary,
        reference_profile,
        Resampling.nearest,
    )

    valid_mask = build_landsat_valid_mask(qa)
    scene_bands = []

    for band in REFLECTANCE_BANDS:
        print(f"    [BAND] {band}")
        arr = read_asset_to_reference(
            item,
            band,
            boundary,
            reference_profile,
            Resampling.bilinear,
        )
        arr = scale_reflectance(arr)
        arr[~valid_mask] = np.nan
        scene_bands.append(arr)

    print(f"    [BAND] {THERMAL_BAND} -> surface_temperature_celsius")
    temp = read_asset_to_reference(
        item,
        THERMAL_BAND,
        boundary,
        reference_profile,
        Resampling.bilinear,
    )
    temp = scale_temperature_celsius(temp)
    temp[~valid_mask] = np.nan
    scene_bands.append(temp)

    scene_stack = np.stack(scene_bands, axis=0)

    valid_pixels = np.isfinite(scene_stack[0]).sum()
    total_pixels = scene_stack[0].size
    valid_percent = valid_pixels / total_pixels * 100
    print(f"    [VALID] QA 掩膜后有效像元比例: {valid_percent:.2f}%")

    return scene_stack


# =========================================================
# 6. 报告与输出
# =========================================================

def save_report(selected, all_records):
    report_file = REPORT_DIR / "landsat_search_and_select_report.json"

    report = {
        "dry_season_ranges": DRY_SEASON_RANGES,
        "max_cloud": MAX_CLOUD,
        "target_coverage": TARGET_COVERAGE,
        "max_download_scenes": MAX_DOWNLOAD_SCENES,
        "target_resolution": TARGET_RESOLUTION,
        "target_crs": TARGET_CRS,
        "output_bands": OUTPUT_BANDS,
        "selected": [],
        "candidates": [],
    }

    for rec in selected:
        report["selected"].append({
            "id": rec["id"],
            "date": rec["date"],
            "platform": rec["platform"],
            "cloud_cover": rec["cloud"],
            "coverage_percent": rec["coverage"],
            "wrs_path": rec["path"],
            "wrs_row": rec["row"],
            "date_range": rec["date_range"],
        })

    for rec in all_records:
        report["candidates"].append({
            "id": rec["id"],
            "date": rec["date"],
            "platform": rec["platform"],
            "cloud_cover": rec["cloud"],
            "coverage_percent": rec["coverage"],
            "wrs_path": rec["path"],
            "wrs_row": rec["row"],
            "date_range": rec["date_range"],
        })

    with open(report_file, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"[SAVED] 搜索与选择报告: {report_file}")


def save_composite(composite, reference_profile):
    out_file = OUT_DIR / "landsat_dry_median_30m.tif"

    profile = reference_profile.copy()
    profile.update({
        "count": len(OUTPUT_BANDS),
        "dtype": "float32",
        "nodata": NODATA,
    })

    out_arr = composite.copy()
    out_arr[~np.isfinite(out_arr)] = NODATA

    with rasterio.open(out_file, "w", **profile) as dst:
        for i, band in enumerate(OUTPUT_BANDS, 1):
            dst.write(out_arr[i - 1].astype(np.float32), i)
            dst.set_band_description(i, BAND_DESCRIPTIONS[band])

    print(f"[SAVED] Landsat 旱季合成影像: {out_file}")
    return out_file


# =========================================================
# 7. 主流程
# =========================================================

def main():
    print("=" * 80)
    print("Landsat 8/9 旱季少云下载、裁剪、云掩膜、拼接、合成")
    print("=" * 80)

    boundary, bbox, aoi_geom = load_boundary()
    reference_profile = get_reference_grid()

    print(f"[DEM] 对齐 DEM 边界: {DEM_FILE}")
    print(f"[BOUNDARY] DEM 标准边界: {DEM_BOUNDARY}")
    print(f"[BBOX] {bbox}")
    print(f"[OUTPUT GRID] {reference_profile['width']} x {reference_profile['height']} | {TARGET_RESOLUTION}m")

    selected, all_records = search_items(bbox, aoi_geom)
    save_report(selected, all_records)

    scene_stacks = []

    for rec in selected:
        scene_stack = process_one_scene(rec, boundary, reference_profile)
        scene_stacks.append(scene_stack)

    if not scene_stacks:
        raise RuntimeError("没有成功处理任何 Landsat 影像。")

    print("\n[COMPOSITE] 正在进行多景 median composite...")
    all_scenes = np.stack(scene_stacks, axis=0)
    composite = np.nanmedian(all_scenes, axis=0)

    valid_pixels = np.isfinite(composite[0]).sum()
    total_pixels = composite[0].size
    valid_percent = valid_pixels / total_pixels * 100
    print(f"[COMPOSITE VALID] 合成后有效像元比例: {valid_percent:.2f}%")

    save_composite(composite, reference_profile)

    print("\n[DONE] Landsat 已完成下载、裁剪、云掩膜、拼接和旱季合成。")
    print("下一步建议：检查 Landsat 结果，然后进入 ASTER 或 Sentinel-1。")
    print("=" * 80)


if __name__ == "__main__":
    main()
