# -*- coding: utf-8 -*-
"""
1.download_aster_final2.py  ——  ASTER AST_L1T V004  最终校正版

运行方式：
    conda activate sierraleone
    python "D:/mineral exploration/02_scripts/1.download_aster_final2.py"

首次运行（无本地数据）：
    ALWAYS_SEARCH_AND_SUPPLEMENT = False  → 自动检测到无本地文件 → 进入下载流程

已有本地数据，直接处理：
    ALWAYS_SEARCH_AND_SUPPLEMENT = False  → 检测到本地文件 → 跳过搜索/下载/登录

需要补充下载（覆盖不足）：
    ALWAYS_SEARCH_AND_SUPPLEMENT = True   → 重新搜索并补充下载

校正说明（对照审查版）：
  [校正1] ALWAYS_SEARCH_AND_SUPPLEMENT 默认改为 False
  [校正2] main() 重构：本地文件存在时完全跳过 Earthdata 登录和搜索
  [校正3] weighted_blend_raw 空列表 bug 修复（原代码会 IndexError）
  [校正4] list_local_files 最小文件大小 10KB（过滤损坏的空文件）
  [校正5] scene_id_from_path 增加 _B01 尾部残留清理
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Any
import json
import re
import warnings

import numpy as np
import geopandas as gpd
import rasterio
from rasterio.enums import Resampling
from rasterio.features import geometry_mask
from rasterio.transform import from_origin
from rasterio.warp import reproject, transform_bounds
from shapely.geometry import box, mapping
from scipy.ndimage import gaussian_filter, distance_transform_edt, binary_erosion

import earthaccess

warnings.filterwarnings("ignore")


# =============================================================================
# 1. 路径
# =============================================================================

PROJECT_ROOT = Path(r"D:/mineral exploration")
TARGET_CRS   = "EPSG:32629"
NODATA       = -9999.0
SHORT_NAME   = "AST_L1T"

RAW_DIR    = PROJECT_ROOT / "01_data" / "raw"    / "aster"
OUT_DIR    = PROJECT_ROOT / "01_data" / "processed" / "aster"
REPORT_DIR = PROJECT_ROOT / "04_reports" / "03_spatial_validation" / "aster"

for _d in [RAW_DIR, OUT_DIR, REPORT_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

REFERENCE_CANDIDATES = [
    PROJECT_ROOT / "01_data" / "processed" / "dem" / "dem_clip.tif",
    PROJECT_ROOT / "01_data" / "processed" / "dem" / "dem_mosaic.tif",
    PROJECT_ROOT / "01_data" / "reference_grid" / "REF_GRID_10m.tif",
]
AOI_CANDIDATES = [
    PROJECT_ROOT / "01_data" / "processed" / "dem" / "dem_boundary.geojson",
    PROJECT_ROOT / "01_data" / "processed" / "dem" / "dem_boundary.shp",
    PROJECT_ROOT / "01_data" / "aoi" / "aoi.geojson",
    PROJECT_ROOT / "01_data" / "aoi" / "kenema_aoi.geojson",
]


# =============================================================================
# 2. 参数
# =============================================================================

GROUPS            = ["VNIR", "TIR"]
RESOLUTION_GROUPS = {"VNIR": 15, "TIR": 90}
ASTER_BANDS       = {
    # ★ VNIR 波段顺序按假彩色显示排列：
    #   波段1 = B3N（近红外）→ ArcGIS 红色通道 → 植被显红
    #   波段2 = B02（红可见）→ ArcGIS 绿色通道 → 裸地显棕
    #   波段3 = B01（绿可见）→ ArcGIS 蓝色通道
    # ArcGIS/QGIS 默认 RGB = 波段1/2/3，无需手动调整即可正确显示假彩色。
    "VNIR": ["B3N", "B02", "B01"],
    "TIR" : ["B10", "B11", "B12", "B13", "B14"],
}

# 波段文件名正则（V004 B03N + 旧版兼容）
BAND_REGEX = {
    "B01": [r"(^|[_\-.])B01($|[_\-.])", r"(^|[_\-.])B1($|[_\-.])",
            r"(^|[_\-.])ImageData1($|[_\-.])", r"(^|[_\-.])Band1($|[_\.])"],
    "B02": [r"(^|[_\-.])B02($|[_\-.])", r"(^|[_\-.])B2($|[_\-.])",
            r"(^|[_\-.])ImageData2($|[_\-.])", r"(^|[_\-.])Band2($|[_\.])"],
    "B3N": [r"(^|[_\-.])B3N($|[_\-.])",  r"(^|[_\-.])B03N($|[_\-.])",   # ← V004 B03N
            r"(^|[_\-.])ImageData3N($|[_\-.])", r"(^|[_\-.])Band3N($|[_\.])"],
    "B10": [r"(^|[_\-.])B10($|[_\-.])", r"(^|[_\-.])ImageData10($|[_\-.])",
            r"(^|[_\-.])Band10($|[_\.])"],
    "B11": [r"(^|[_\-.])B11($|[_\-.])", r"(^|[_\-.])ImageData11($|[_\-.])",
            r"(^|[_\-.])Band11($|[_\.])"],
    "B12": [r"(^|[_\-.])B12($|[_\-.])", r"(^|[_\-.])ImageData12($|[_\-.])",
            r"(^|[_\-.])Band12($|[_\.])"],
    "B13": [r"(^|[_\-.])B13($|[_\-.])", r"(^|[_\-.])ImageData13($|[_\-.])",
            r"(^|[_\-.])Band13($|[_\.])"],
    "B14": [r"(^|[_\-.])B14($|[_\-.])", r"(^|[_\-.])ImageData14($|[_\-.])",
            r"(^|[_\-.])Band14($|[_\.])"],
}

# 白天时间窗口（UTC，HHMMSS 整数）
# Kenema ~-11°W → 白天过境约 11:14 UTC（Terra 降轨）
DAYTIME_UTC_MIN = 93000    # 09:30:00
DAYTIME_UTC_MAX = 130000   # 13:00:00

SEARCH_YEARS              = list(range(2000, 2026))
SEARCH_COUNT_PER_SEASON   = 200
MAX_DOWNLOAD_GRANULES     = 600   # bbox 扩至 0.75° 后粒子更多，上限同步提高
# [改动①] 扩大最大使用场景数：更多场景参与 nanmedian 可填补云空洞
MAX_SCENES_TO_USE         = {"VNIR": 50, "TIR": 50}
MIN_FINAL_COVERAGE_PERCENT= {"VNIR": 96.0, "TIR": 92.0}
# [改动③] 降低最小有效像素门槛：允许更多边缘/东南角小覆盖场景进入合成
# 原值 2.0% → 0.5%，使只覆盖东南角局部的场景不再被过滤掉
MIN_SCENE_VALID_PERCENT   = {"VNIR": 0.5, "TIR": 0.5}
MIN_NEW_COVERAGE_PERCENT  = {"VNIR": 0.10, "TIR": 0.10}

# [改动②] 扩展 bbox：
# 0.50°（55km）实测后东南/西北角仍有缺口，
# 扩至 0.75°（≈ 83km）> 单景宽度（60km），确保所有倾斜角度的边缘场景均被检索到。
# 四个方向均等扩展：北/南/东/西各 +0.75°。
SEARCH_BBOX_BUFFER_DEG    = 0.75

# ★ [校正1] 默认 False：有本地文件则直接处理，跳过搜索和下载
# 改为 True：重新搜索 Earthdata 并补充下载（覆盖不足时使用）
ALWAYS_SEARCH_AND_SUPPLEMENT = False

# 最小有效文件大小（字节），过滤损坏/空文件
# ★ [校正4] 原代码为 > 0，改为 > 10000（10KB），避免空文件干扰
MIN_FILE_SIZE_BYTES       = 10_000

MAX_METADATA_CLOUD_COVER  = 95.0
MAX_ESTIMATED_BAD_PIXEL_PERCENT = {"VNIR": 65.0, "TIR": 70.0}
MAX_SATURATION_PERCENT    = {"VNIR": 25.0, "TIR": 25.0}
CONSERVATIVE_CLOUD_MASK   = True

FEATHER_SIGMA_PIXELS      = {"VNIR": 45, "TIR": 10}
# [改动③] 减小 VNIR 边缘腐蚀：
# 原值 6px（90m 地面距离）→ 3px（45m），东南角小覆盖场景的边缘像素不再被过度削除。
# TIR 保持 2px 不变（90m 分辨率下已足够）。
EDGE_EROSION_PIXELS       = {"VNIR": 3,  "TIR": 2}
TIR_DESTRIPE_ROW_STRENGTH = 0.80
TIR_DESTRIPE_COL_STRENGTH = 0.20


# =============================================================================
# 3. 数据结构
# =============================================================================

@dataclass
class GranuleRecord:
    title:        str
    temporal:     str
    cloud_cover:  Optional[float]
    result_index: int


@dataclass
class SceneRecord:
    scene_id:              str
    group:                 str
    acquisition_datetime:  Optional[str]
    is_daytime:            Optional[bool]   # 白天/夜间标记
    metadata_cloud_cover:  Optional[float]
    source_files:          Dict[str, str]
    raw_stack:             np.ndarray
    norm_stack:            np.ndarray
    valid_percent:         float
    estimated_bad_percent: float
    saturation_percent:    float
    score:                 float
    new_coverage_percent:  float = 0.0
    selected_order:        int   = 0
    status:                str   = "candidate"
    reason:                str   = ""


# =============================================================================
# 4. 基础工具
# =============================================================================

def first_existing(paths: List[Path], label: str) -> Path:
    for p in paths:
        if p.exists():
            return p
    raise FileNotFoundError(f"找不到 {label}:\n" + "\n".join(str(p) for p in paths))


def parse_utc_from_scene_id(scene_id: str) -> Optional[int]:
    """
    提取场景 UTC 获取时间（HHMMSS 整数）。
    V004: AST_L1T_004{MMDDYYYY}{HHMMSS}_{处理时间}
    示例: AST_L1T_00401292001113357 → 113357 = 11:33:57 UTC（白天）
          AST_L1T_00402062019231107 → 231107 = 23:11:07 UTC（夜间）
    """
    m = re.search(r"AST_L1T_\d{3}\d{8}(\d{6})", scene_id)
    return int(m.group(1)) if m else None


def is_daytime_scene(utc_time: Optional[int]) -> bool:
    """白天判断。无法解析时保守返回 True（保留，不丢弃）。"""
    if utc_time is None:
        return True
    return DAYTIME_UTC_MIN <= utc_time <= DAYTIME_UTC_MAX


def load_aoi_and_bbox() -> Tuple[gpd.GeoDataFrame, Tuple]:
    aoi_path = first_existing(AOI_CANDIDATES, "AOI boundary")
    aoi = gpd.read_file(aoi_path)
    if aoi.crs is None:
        raise ValueError(f"AOI 无 CRS: {aoi_path}")
    aoi  = aoi.dissolve().reset_index(drop=True)
    bbox0 = tuple(aoi.to_crs("EPSG:4326").total_bounds.tolist())
    bbox  = (
        bbox0[0] - SEARCH_BBOX_BUFFER_DEG,
        bbox0[1] - SEARCH_BBOX_BUFFER_DEG,
        bbox0[2] + SEARCH_BBOX_BUFFER_DEG,
        bbox0[3] + SEARCH_BBOX_BUFFER_DEG,
    )
    print(f"[AOI] {aoi_path.name}")
    print(f"[BBOX original] {bbox0}")
    print(f"[BBOX buffered] {bbox}  (+{SEARCH_BBOX_BUFFER_DEG}° ≈ 20km)")
    return aoi, bbox


def get_reference_grid(aoi: gpd.GeoDataFrame, resolution: int) -> Tuple[dict, np.ndarray]:
    """从 DEM 读取精确原点，构建与 DEM 像素完全对齐的目标格网。"""
    ref_path = first_existing(REFERENCE_CANDIDATES, "DEM/reference grid")
    with rasterio.open(ref_path) as ref:
        if ref.crs is None:
            raise ValueError(f"DEM 无 CRS: {ref_path}")
        if ref.crs.to_string() != TARGET_CRS:
            minx, miny, maxx, maxy = transform_bounds(
                ref.crs, TARGET_CRS, *ref.bounds, densify_pts=21)
        else:
            minx, miny, maxx, maxy = ref.bounds

    width     = int(np.ceil((maxx - minx) / resolution))
    height    = int(np.ceil((maxy - miny) / resolution))
    transform = from_origin(minx, maxy, resolution, resolution)  # ★ DEM 精确原点

    inside = geometry_mask(
        [mapping(g) for g in aoi.to_crs(TARGET_CRS).geometry],
        out_shape=(height, width),
        transform=transform,
        invert=True,
        all_touched=False,
    )
    profile = {
        "driver": "GTiff", "height": height, "width": width, "count": 1,
        "dtype": "float32", "crs": TARGET_CRS, "transform": transform,
        "nodata": NODATA, "compress": "lzw", "tiled": True,
        "blockxsize": 512, "blockysize": 512, "BIGTIFF": "IF_SAFER",
    }
    print(f"[REF] {ref_path.name} → {resolution}m  {width}×{height}  AOI={inside.sum():,}px")
    return profile, inside


def dry_season_range(year: int) -> Tuple[str, str]:
    return f"{year}-11-01", f"{year + 1}-04-30"


def parse_date_from_scene_id(scene_id: str) -> Optional[str]:
    m = re.search(r"AST_L1T_\d{3}(\d{14})", scene_id)
    if not m:
        return None
    try:
        return datetime.strptime(m.group(1), "%m%d%Y%H%M%S").isoformat()
    except Exception:
        return None


def scene_id_from_path(path: Path) -> str:
    """
    从文件路径提取场景 ID。
    ★ [校正5] 增加 _B\d+ 尾部残留清理，处理部分 V004 文件名变体。
    """
    stem = path.stem
    stem = re.sub(r"_(VNIR|TIR|SWIR)_B\d+N?$", "", stem, flags=re.IGNORECASE)
    stem = re.sub(r"_(ImageData|Band)\d+N?$",   "", stem, flags=re.IGNORECASE)
    stem = re.sub(r"_B\d+N?$",                  "", stem, flags=re.IGNORECASE)  # ← 新增
    return stem


def get_result_title(result: Any, index: int) -> str:
    try:
        return result["umm"]["GranuleUR"]
    except Exception:
        try:
            return result.get("meta", {}).get("native-id", f"granule_{index}")
        except Exception:
            return f"granule_{index}"


def get_result_temporal(result: Any) -> str:
    try:
        return result["umm"]["TemporalExtent"]["RangeDateTime"]["BeginningDateTime"]
    except Exception:
        return ""


def get_result_cloud_cover(result: Any) -> Optional[float]:
    try:
        umm = result["umm"]
        for k in ["CloudCover", "cloud_cover", "Cloud Cover", "CLOUD_COVER"]:
            if k in umm and umm[k] is not None:
                return float(umm[k])
        for a in umm.get("AdditionalAttributes", []):
            if "cloud" in str(a.get("Name", "")).lower():
                vals = a.get("Values") or []
                if vals:
                    return float(vals[0])
    except Exception:
        pass
    return None


# =============================================================================
# 5. 本地文件管理
# =============================================================================

def list_local_tifs() -> List[Path]:
    """
    ★ [校正4] 只返回 GeoTIFF 文件，且大小 > MIN_FILE_SIZE_BYTES（过滤损坏/空文件）。
    原代码包含 HDF 文件，且只过滤 size > 0（无法过滤损坏文件）。
    """
    files = []
    for pat in ["*.tif", "*.tiff", "*.TIF", "*.TIFF"]:
        files.extend(RAW_DIR.rglob(pat))
    return sorted([
        p for p in files
        if p.exists() and p.stat().st_size >= MIN_FILE_SIZE_BYTES
    ])


def list_all_local() -> List[Path]:
    """返回所有本地文件（含 HDF），供下载后完整性确认用。"""
    files = []
    for pat in ["*.tif", "*.tiff", "*.TIF", "*.TIFF", "*.hdf", "*.HDF"]:
        files.extend(RAW_DIR.rglob(pat))
    return sorted([p for p in files if p.exists() and p.stat().st_size > 0])


# =============================================================================
# 6. Earthdata 搜索与下载
# =============================================================================

def search_aster_results(bbox) -> Tuple[List[Any], Dict[str, GranuleRecord]]:
    print("=" * 80)
    print("搜索 ASTER AST_L1T V004（Earthdata）")
    print("=" * 80)
    earthaccess.login(strategy="interactive")

    all_results: List[Any] = []
    granule_records: Dict[str, GranuleRecord] = {}
    seen: set = set()

    for year in SEARCH_YEARS:
        start, end = dry_season_range(year)
        print(f"[SEARCH] {start} / {end}", end="  ")
        try:
            results = earthaccess.search_data(
                short_name=SHORT_NAME, bounding_box=bbox,
                temporal=(start, end), count=SEARCH_COUNT_PER_SEASON,
            )
        except Exception as e:
            print(f"[WARN] {e}"); continue
        print(f"found={len(results)}")
        for r in results:
            title = get_result_title(r, len(all_results))
            if title in seen:
                continue
            seen.add(title)
            cc = get_result_cloud_cover(r)
            if cc is not None and cc > MAX_METADATA_CLOUD_COVER:
                continue
            all_results.append(r)
            granule_records[title] = GranuleRecord(
                title=title, temporal=get_result_temporal(r),
                cloud_cover=cc, result_index=len(all_results) - 1,
            )

    all_results.sort(key=lambda r: (
        999.0 if get_result_cloud_cover(r) is None else get_result_cloud_cover(r),
        get_result_temporal(r),
    ))
    print(f"[SEARCH DONE] granules={len(all_results)}")
    return all_results, granule_records


def download_granules(results: List[Any]) -> None:
    """下载到 RAW_DIR，已存在的文件 earthaccess 会自动跳过。"""
    selected = results[:MAX_DOWNLOAD_GRANULES]
    print(f"[DOWNLOAD] {len(selected)} granules → {RAW_DIR}")
    print("  注：earthaccess 会自动跳过已存在文件，无需手动管理。")
    try:
        earthaccess.download(selected, local_path=str(RAW_DIR))
    except Exception as e:
        print(f"[WARN] 下载中断（继续使用已下载文件）: {e}")


# =============================================================================
# 7. ★ [校正2] main() 入口逻辑重构
#    有本地文件 + ALWAYS_SEARCH_AND_SUPPLEMENT=False → 完全跳过 Earthdata
# =============================================================================

def prepare_files_and_granules(
    bbox,
) -> Tuple[List[Path], Dict[str, GranuleRecord]]:
    """
    统一入口：根据本地文件状态和参数决定是否搜索/下载。
    返回 (tif_files, granule_records)。
    """
    local_tifs = list_local_tifs()

    if local_tifs and not ALWAYS_SEARCH_AND_SUPPLEMENT:
        # ── 情况A：本地有文件 + 不补充 → 直接使用本地，无需联网 ──
        print(f"\n[LOCAL] 发现 {len(local_tifs)} 个本地 GeoTIFF 文件。")
        print("[LOCAL] ALWAYS_SEARCH_AND_SUPPLEMENT=False → 跳过搜索和下载。")
        print("[LOCAL] 如需补充下载，将参数改为 True 后重新运行。")
        return local_tifs, {}

    # ── 情况B：无本地文件 或 需要补充 → 联网搜索下载 ──
    if not local_tifs:
        print("\n[INFO] 未发现本地 GeoTIFF，进入下载流程...")
    else:
        print(f"\n[INFO] 发现 {len(local_tifs)} 个本地文件，")
        print("[INFO] ALWAYS_SEARCH_AND_SUPPLEMENT=True → 搜索并补充下载。")

    results, granules = search_aster_results(bbox)

    if not results:
        print("[WARN] Earthdata 未返回结果，使用现有本地文件。")
        return list_local_tifs(), {}

    download_granules(results)

    final_tifs = list_local_tifs()
    if not final_tifs:
        raise RuntimeError(
            f"下载后仍无有效 GeoTIFF 文件。\n"
            f"请检查 {RAW_DIR} 目录，确认文件名包含 VNIR/TIR 关键字。"
        )
    print(f"[READY] 共 {len(final_tifs)} 个 GeoTIFF 可用于处理。")
    return final_tifs, granules


# =============================================================================
# 8. 场景文件组织
# =============================================================================

def is_band_file(path: Path, group: str, band: str) -> bool:
    if path.suffix.lower() not in [".tif", ".tiff"]:
        return False
    name = path.stem
    if group.lower() not in name.lower():
        return False
    return any(re.search(p, name, flags=re.IGNORECASE) for p in BAND_REGEX[band])


def collect_scene_sources(files: List[Path], group: str) -> Dict[str, Dict[str, str]]:
    bands     = ASTER_BANDS[group]
    scene_map: Dict[str, Dict[str, str]] = {}

    for path in files:
        matched = [b for b in bands if is_band_file(path, group, b)]
        if len(matched) != 1:
            continue
        sid = scene_id_from_path(path)
        scene_map.setdefault(sid, {})[matched[0]] = str(path)

    complete = {sid: d for sid, d in scene_map.items() if all(b in d for b in bands)}
    partial  = {sid: d for sid, d in scene_map.items() if sid not in complete}
    print(f"[SOURCE] {group}: complete={len(complete)}  partial={len(partial)}")

    if complete == 0 and group == "VNIR":
        print("  [HINT] VNIR=0 时请确认 raw/aster 目录中存在 *_VNIR_B03N.tif 文件")

    if partial:
        sid = next(iter(partial))
        missing = [b for b in bands if b not in partial[sid]]
        print(f"  [DEBUG] 不完整示例: {sid}  缺={missing}  有={sorted(partial[sid].keys())}")

    return complete


def scene_cloud_from_metadata(scene_id: str, granules: Dict[str, GranuleRecord]) -> Optional[float]:
    for title, rec in granules.items():
        if scene_id in title or title in scene_id:
            return rec.cloud_cover
    return None


# =============================================================================
# 9. 重投影到 DEM 精确格网
# =============================================================================

def read_band_to_reference(src_name: str, aoi: gpd.GeoDataFrame,
                            ref_profile: dict, inside_mask: np.ndarray) -> np.ndarray:
    """显式传 dst_transform，确保与 DEM 像素精确对齐（无亚像素偏移）。"""
    dst = np.full((ref_profile["height"], ref_profile["width"]), NODATA, dtype=np.float32)
    with rasterio.open(src_name) as src:
        if src.crs is None:
            raise ValueError(f"无 CRS: {src_name}")
        if src.transform.is_identity:
            raise ValueError(f"Identity transform: {src_name}")
        src_b = transform_bounds(src.crs, "EPSG:4326", *src.bounds, densify_pts=21)
        if not box(*src_b).intersects(box(*aoi.to_crs("EPSG:4326").total_bounds)):
            raise ValueError(f"不与 AOI 相交: {src_name}")
        arr = src.read(1).astype(np.float32)
        if src.nodata is not None:
            arr[arr == src.nodata] = np.nan
        arr[arr <= 0] = np.nan
        reproject(
            source=arr, destination=dst,
            src_transform=src.transform, src_crs=src.crs, src_nodata=np.nan,
            dst_transform=ref_profile["transform"],   # ★ DEM 精确格网
            dst_crs=ref_profile["crs"], dst_nodata=NODATA,
            resampling=Resampling.bilinear,
        )
    out = dst.astype(np.float32)
    out[out == NODATA] = np.nan
    out[~inside_mask]  = np.nan
    out[out <= 0]      = np.nan
    return out


# =============================================================================
# 10. 质量控制（norm 仅用于云检测，不输出）
# =============================================================================

def robust_normalize(arr: np.ndarray, p_low=2, p_high=98) -> np.ndarray:
    valid = np.isfinite(arr)
    if valid.sum() < 100:
        return np.full_like(arr, np.nan, dtype=np.float32)
    lo = np.nanpercentile(arr, p_low)
    hi = np.nanpercentile(arr, p_high)
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return np.full_like(arr, np.nan, dtype=np.float32)
    out = np.clip((arr - lo) / (hi - lo), 0, 1).astype(np.float32)
    out[~valid] = np.nan
    return out


def destripe_tir(arr: np.ndarray) -> np.ndarray:
    """TIR 去条带（行/列中值偏差校正）。"""
    out   = arr.astype(np.float32).copy()
    valid = np.isfinite(out)
    if valid.sum() < 100:
        return out
    g   = float(np.nanmedian(out))
    out -= gaussian_filter(
        (np.nanmedian(out, axis=1) - g).astype(np.float32), sigma=1
    )[:, None] * TIR_DESTRIPE_ROW_STRENGTH
    out -= gaussian_filter(
        (np.nanmedian(out, axis=0) - float(np.nanmedian(out))).astype(np.float32), sigma=3
    )[None, :] * TIR_DESTRIPE_COL_STRENGTH
    out[~valid] = np.nan
    return out


def preprocess_stack(raw_stack: np.ndarray, group: str) -> np.ndarray:
    """
    归一化（仅用于云检测，不作为最终输出）。
    [改动④] VNIR 归一化前先做列去条带，减少条纹对云检测的干扰。
    """
    out = []
    for b in range(raw_stack.shape[0]):
        arr = raw_stack[b]
        if group == "TIR":
            arr = destripe_tir(arr)
        elif group == "VNIR":
            arr = destripe_vnir(arr)    # ← 新增 VNIR 列去条带
        out.append(robust_normalize(arr))
    return np.stack(out, axis=0).astype(np.float32)


def estimated_bad_mask(norm_stack: np.ndarray, group: str) -> np.ndarray:
    valid = np.all(np.isfinite(norm_stack), axis=0)
    bad   = np.zeros(valid.shape, dtype=bool)
    if valid.sum() == 0:
        return bad
    with np.errstate(invalid="ignore"):
        brightness = np.nanmean(norm_stack, axis=0)
        if group == "VNIR":
            whiteness = np.nanstd(norm_stack, axis=0)
            if CONSERVATIVE_CLOUD_MASK:
                cloud_like  = (brightness > 0.965) & (whiteness < 0.045)
                shadow_like = brightness < 0.010
                saturated   = np.any(norm_stack > 0.998, axis=0)
            else:
                cloud_like  = (brightness > 0.90) & (whiteness < 0.10)
                shadow_like = brightness < 0.025
                saturated   = np.any(norm_stack > 0.995, axis=0)
            bad = (cloud_like | shadow_like | saturated) & valid
        else:
            if CONSERVATIVE_CLOUD_MASK:
                extreme   = (brightness < 0.003) | (brightness > 0.999)
                saturated = np.any(norm_stack > 0.999, axis=0)
            else:
                extreme   = (brightness < 0.01)  | (brightness > 0.995)
                saturated = np.any(norm_stack > 0.998, axis=0)
            bad = (extreme | saturated) & valid
    return bad


def destripe_vnir(arr: np.ndarray) -> np.ndarray:
    """
    VNIR 列方向去条带（推扫式 CCD 探测器响应率不一致造成）。
    [改动④] 新增函数：对 VNIR 各波段做列中值偏差校正。
    原理：计算每列中值，减去全局中值得到列偏差，用高斯平滑后减除。
    仅在归一化前对 raw DN 值操作，不影响最终输出的 DN 量级。
    sigma=5：平滑尺度约 75px（1.1km），只消除宽条纹，保留真实地物边界。
    """
    out   = arr.astype(np.float32).copy()
    valid = np.isfinite(out) & (out > 0)
    if valid.sum() < 200:
        return out
    g       = float(np.nanmedian(out[valid]))
    col_med = np.nanmedian(np.where(valid, out, np.nan), axis=0)
    col_off = gaussian_filter((col_med - g).astype(np.float32), sigma=5)
    out     = out - col_off[None, :]   # 广播到每行
    out[~valid] = np.nan
    return out


def erode_valid(valid: np.ndarray, group: str) -> np.ndarray:
    out = valid.copy()
    for _ in range(EDGE_EROSION_PIXELS[group]):
        out = binary_erosion(out, structure=np.ones((3, 3), dtype=bool), border_value=0)
    return out


def quality_metrics(raw_stack, norm_stack, inside_mask, group):
    valid     = np.all(np.isfinite(raw_stack), axis=0) & inside_mask
    valid_pct = valid.sum() / max(inside_mask.sum(), 1) * 100
    bad       = estimated_bad_mask(norm_stack, group) & valid
    bad_pct   = bad.sum() / max(valid.sum(), 1) * 100
    sat       = (np.any(norm_stack > 0.995, axis=0) | np.any(norm_stack < 0.005, axis=0)) & valid
    sat_pct   = sat.sum() / max(valid.sum(), 1) * 100
    score     = bad_pct * 1.5 + sat_pct * 0.8 - valid_pct * 0.75
    return float(score), float(valid_pct), float(bad_pct), float(sat_pct)


def apply_quality_mask(raw_stack, norm_stack, group):
    valid = np.all(np.isfinite(norm_stack), axis=0)
    bad   = estimated_bad_mask(norm_stack, group)
    keep  = erode_valid(valid & (~bad), group)
    raw2  = raw_stack.copy();  raw2[:,  ~keep] = np.nan
    norm2 = norm_stack.copy(); norm2[:, ~keep] = np.nan
    return raw2, norm2


# =============================================================================
# 11. 场景构建（白天过滤）
# =============================================================================

def build_scene_records(
    files: List[Path], granules: Dict[str, GranuleRecord],
    aoi: gpd.GeoDataFrame, group: str,
    ref_profile: dict, inside_mask: np.ndarray,
) -> List[SceneRecord]:
    sources    = collect_scene_sources(files, group)
    bands      = ASTER_BANDS[group]
    records: List[SceneRecord] = []
    day_count  = 0
    night_skip = 0

    for sid, band_files in sources.items():

        # ── 白天过滤 ──────────────────────────────────────────────────────────
        utc     = parse_utc_from_scene_id(sid)
        daytime = is_daytime_scene(utc)
        utc_str = f"{utc:06d}" if utc is not None else "??????"

        if not daytime:
            night_skip += 1
            print(f"  [🌙 SKIP] UTC={utc_str}  {sid}")
            continue

        day_count += 1
        print(f"  [☀ READ] UTC={utc_str}  {group}  {sid}")
        # ─────────────────────────────────────────────────────────────────────

        raw_bands = []
        failed    = False
        for band in bands:
            try:
                raw_bands.append(
                    read_band_to_reference(band_files[band], aoi, ref_profile, inside_mask)
                )
            except Exception as e:
                print(f"    [SKIP band] {band}: {e}")
                failed = True
                break
        if failed:
            continue

        raw_stack  = np.stack(raw_bands, axis=0).astype(np.float32)
        norm_stack = preprocess_stack(raw_stack, group)   # 仅用于云检测
        raw_stack, norm_stack = apply_quality_mask(raw_stack, norm_stack, group)
        score, valid_pct, bad_pct, sat_pct = quality_metrics(
            raw_stack, norm_stack, inside_mask, group)

        cc  = scene_cloud_from_metadata(sid, granules)
        acq = parse_date_from_scene_id(sid)
        if cc is not None:
            score += cc * 0.15

        rec = SceneRecord(
            scene_id=sid, group=group,
            acquisition_datetime=acq, is_daytime=daytime,
            metadata_cloud_cover=cc, source_files=band_files,
            raw_stack=raw_stack, norm_stack=norm_stack,
            valid_percent=valid_pct, estimated_bad_percent=bad_pct,
            saturation_percent=sat_pct, score=score,
        )

        if valid_pct < MIN_SCENE_VALID_PERCENT[group]:
            rec.status = "rejected"; rec.reason = f"valid {valid_pct:.2f}%"
        elif bad_pct > MAX_ESTIMATED_BAD_PIXEL_PERCENT[group]:
            rec.status = "rejected"; rec.reason = f"bad {bad_pct:.2f}%"
        elif sat_pct > MAX_SATURATION_PERCENT[group]:
            rec.status = "rejected"; rec.reason = f"sat {sat_pct:.2f}%"

        print(
            f"    valid={valid_pct:.1f}%  bad={bad_pct:.1f}%  "
            f"sat={sat_pct:.1f}%  cloud={cc}  score={score:.2f}"
            f"  {rec.status} {rec.reason}"
        )
        records.append(rec)

    print(f"  [{group}] 白天={day_count}  夜间跳过={night_skip}  候选={sum(1 for r in records if r.status=='candidate')}")
    return records


# =============================================================================
# 12. 场景选择
# =============================================================================

def nanmedian_stack(stacks: List[np.ndarray]) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(np.stack(stacks, axis=0), axis=0).astype(np.float32)


def match_to_reference(candidate: np.ndarray, reference: np.ndarray,
                        overlap: np.ndarray) -> np.ndarray:
    """重叠区直方图匹配（norm 空间，用于覆盖度跟踪）。"""
    out = candidate.copy().astype(np.float32)
    if overlap.sum() < 500:
        return out
    for b in range(candidate.shape[0]):
        c = candidate[b]; r = reference[b]
        m = overlap & np.isfinite(c) & np.isfinite(r)
        if m.sum() < 500:
            continue
        c_med = np.nanmedian(c[m]); r_med = np.nanmedian(r[m])
        c_mad = np.nanmedian(np.abs(c[m] - c_med)) * 1.4826
        r_mad = np.nanmedian(np.abs(r[m] - r_med)) * 1.4826
        if np.isfinite(c_mad) and c_mad > 1e-5 and np.isfinite(r_mad) and r_mad > 1e-5:
            out[b] = ((c - c_med) / c_mad) * r_mad + r_med
        else:
            out[b] = c - c_med + r_med
    out = np.clip(out, 0, 1)
    out[~np.isfinite(candidate)] = np.nan
    return out


def select_records(records: List[SceneRecord], group: str,
                   inside_mask: np.ndarray) -> List[SceneRecord]:
    candidates = [r for r in records if r.status == "candidate"]
    candidates.sort(key=lambda r: (
        999 if r.metadata_cloud_cover is None else r.metadata_cloud_cover,
        r.score
    ))
    selected: List[SceneRecord] = []
    covered     = np.zeros_like(inside_mask, dtype=bool)
    current_ref = None

    print(f"[SELECT {group}] candidates={len(candidates)}")
    while candidates and len(selected) < MAX_SCENES_TO_USE[group]:
        best_idx, best_val, best_new = None, -1e18, 0.0
        for i, rec in enumerate(candidates):
            valid   = np.all(np.isfinite(rec.norm_stack), axis=0) & inside_mask
            new     = valid & (~covered)
            new_pct = new.sum() / max(inside_mask.sum(), 1) * 100
            if selected and new_pct < MIN_NEW_COVERAGE_PERCENT[group]:
                continue
            cc  = 999 if rec.metadata_cloud_cover is None else rec.metadata_cloud_cover
            val = new_pct * 100.0 - rec.score - cc * 0.1
            if val > best_val:
                best_val = val; best_idx = i; best_new = new_pct
        if best_idx is None:
            break

        rec = candidates.pop(best_idx)
        valid = np.all(np.isfinite(rec.norm_stack), axis=0) & inside_mask
        if current_ref is not None:
            rec.norm_stack = match_to_reference(rec.norm_stack, current_ref, valid & covered)

        selected.append(rec)
        rec.status         = "selected"
        rec.selected_order = len(selected)
        rec.new_coverage_percent = best_new
        covered    |= valid
        current_ref = nanmedian_stack([r.norm_stack for r in selected])

        total = covered.sum() / max(inside_mask.sum(), 1) * 100
        print(
            f"  #{rec.selected_order:02d}  {rec.scene_id}"
            f"  new={best_new:.2f}%  total={total:.2f}%"
            f"  cloud={rec.metadata_cloud_cover}"
        )
        if total >= MIN_FINAL_COVERAGE_PERCENT[group]:
            break

    total = covered.sum() / max(inside_mask.sum(), 1) * 100
    print(f"[COVERAGE {group}] {total:.2f}%  target={MIN_FINAL_COVERAGE_PERCENT[group]:.2f}%")
    if total < MIN_FINAL_COVERAGE_PERCENT[group]:
        print("  [WARN] 覆盖不足。可增大 SEARCH_BBOX_BUFFER_DEG 或 MAX_DOWNLOAD_GRANULES。")
    return selected


# =============================================================================
# 13. 融合与保存
#     ★ weighted_blend_raw：融合 raw_stack（真实 DN），不融合 norm_stack
# =============================================================================

def feather_weight(valid: np.ndarray, group: str) -> np.ndarray:
    """
    距离权重：计算到实际有效数据边界的距离²，正确处理倾斜斜边。
    distance_transform_edt 计算每个有效像素到边界的欧氏距离。
    """
    if valid.sum() == 0:
        return np.zeros(valid.shape, dtype=np.float32)
    dist = distance_transform_edt(valid).astype(np.float32)
    dist[~valid] = 0.0
    if np.nanmax(dist) > 0:
        dist /= np.nanmax(dist)
    w = gaussian_filter(dist, sigma=FEATHER_SIGMA_PIXELS[group])
    w[~valid] = 0.0
    if np.nanmax(w) > 0:
        w /= np.nanmax(w)
    return w.astype(np.float32)


def weighted_blend_raw(raw_stacks: List[np.ndarray], group: str) -> np.ndarray:
    """
    对 raw_stack（原始 DN 值）做距离权重羽化融合。

    ★ [校正3] 修复原代码 IndexError bug：
      原代码第一行：
        if not raw_stacks:
            return np.full_like(raw_stacks[0], np.nan) if raw_stacks else np.array([])
      逻辑矛盾：not raw_stacks 为 True 时 raw_stacks 为空，raw_stacks[0] 会报 IndexError。
      修复：直接 return np.array([])

    融合流程：
      1. 按覆盖面积降序排列（最大场景作辐射参考）
      2. 重叠区直方图匹配（仅用重叠像素，避免非重叠区失真）
      3. distance_transform_edt 距离权重²（正确处理倾斜边缘）
      4. 加权平均
    """
    # ★ [校正3] 修复后的空列表处理
    if not raw_stacks:
        return np.array([])
    if len(raw_stacks) == 1:
        return raw_stacks[0].copy()

    # 按覆盖面积降序（最大场景作辐射参考）
    order      = sorted(range(len(raw_stacks)),
                        key=lambda i: np.isfinite(raw_stacks[i][0]).sum(),
                        reverse=True)
    raw_stacks = [raw_stacks[i] for i in order]

    # 重叠区直方图匹配（DN 空间，仅用重叠像素）
    ref     = raw_stacks[0]
    aligned = [ref]
    for s in raw_stacks[1:]:
        out_s = s.copy()
        for b in range(s.shape[0]):
            sv  = np.isfinite(s[b]) & (s[b] > 0)
            rv  = np.isfinite(ref[b]) & (ref[b] > 0)
            ov  = sv & rv
            if ov.sum() < 200:
                continue
            sm   = float(np.median(s[b][ov]))
            rm   = float(np.median(ref[b][ov]))
            smad = float(np.median(np.abs(s[b][ov] - sm))) * 1.4826
            rmad = float(np.median(np.abs(ref[b][ov] - rm))) * 1.4826
            if smad > 1 and rmad > 1:
                out_s[b][sv] = (s[b][sv] - sm) / smad * rmad + rm
            else:
                out_s[b][sv] = s[b][sv] - sm + rm
            out_s[b][~sv] = np.nan
        aligned.append(out_s)

    # 距离权重羽化融合
    n_bands, h, w = aligned[0].shape
    num = np.zeros((n_bands, h, w), dtype=np.float64)
    den = np.zeros((h, w),          dtype=np.float64)
    for stack in aligned:
        valid = np.all(np.isfinite(stack) & (stack > 0), axis=0)
        wgt   = feather_weight(valid, group).astype(np.float64)
        data  = stack.astype(np.float64)
        data[~np.isfinite(data)] = 0.0
        num += data * wgt[None, :, :]
        den += wgt

    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(den[None] > 0, num / den[None], np.nan).astype(np.float32)
    return out


def save_stack(stack: np.ndarray, ref_profile: dict,
               group: str, suffix: str, resolution: int) -> Path:
    """保存为 float32 GeoTIFF，附带 DN 范围和显示建议 metadata。"""
    bands    = ASTER_BANDS[group]
    out_file = OUT_DIR / f"aster_{group.lower()}_{suffix}_{resolution}m.tif"
    profile  = ref_profile.copy()
    profile.update(count=len(bands), dtype="float32", nodata=NODATA)

    arr = stack.copy().astype(np.float32)
    arr[~np.isfinite(arr)] = NODATA

    with rasterio.open(out_file, "w", **profile) as dst:
        for i, band in enumerate(bands, 1):
            dst.write(arr[i - 1], i)
            dst.set_band_description(i, f"ASTER {group} {band} {suffix}")
        dst.update_tags(
            DISPLAY_HINT      = "2-98 percentile stretch in ArcGIS/QGIS",
            VNIR_BAND_ORDER   = "Band1=B3N(NIR)=Red  Band2=B02(Red)=Green  Band3=B01(Green)=Blue",
            VNIR_NOTE         = "Default RGB load gives correct false color. No manual adjustment needed.",
            TIR_BAND_ORDER    = "Band1=B10=Red  Band2=B11=Green  Band3=B12=Blue",
            DN_RANGE_VNIR     = "1-255 (8-bit source)",
            DN_RANGE_TIR      = "1-4095 (12-bit source)",
            ACQUISITION       = "Daytime only UTC 09:30-13:00",
            COMPOSITE         = suffix,
        )

    # 输出统计（每个波段）
    stats = []
    for i in range(len(bands)):
        v = arr[i]; v = v[v != NODATA]
        if v.size > 0:
            stats.append(f"{bands[i]}: min={v.min():.0f} max={v.max():.0f} mean={v.mean():.0f}")
        else:
            stats.append(f"{bands[i]}: 无有效像素")
    print(f"[SAVED] {out_file.name}")
    for s in stats:
        print(f"  {s}")
    return out_file


# =============================================================================
# 14. 主处理流程
# =============================================================================

def process_group(files: List[Path], granules: Dict[str, GranuleRecord],
                  aoi: gpd.GeoDataFrame, group: str) -> Tuple[List[Path], List[SceneRecord]]:
    print("\n" + "=" * 80)
    print(f"PROCESS ASTER {group}  ({RESOLUTION_GROUPS[group]}m)")
    print("=" * 80)

    resolution          = RESOLUTION_GROUPS[group]
    ref_profile, inside = get_reference_grid(aoi, resolution)

    records  = build_scene_records(files, granules, aoi, group, ref_profile, inside)
    selected = select_records(records, group, inside)

    if not selected:
        print(f"[ERROR] {group}: 无白天有效场景，跳过输出。")
        return [], records

    # ── 合成 ──────────────────────────────────────────────────────────────────
    # raw:   各景 nanmedian（保留真实 DN，供参考对比）
    # blend: 距离权重羽化融合 DN（最终产品，用于后续光谱指数计算）
    raw_composite = nanmedian_stack([r.raw_stack for r in selected])
    # [改动④] blend 前对 raw_stack 做去条带处理，确保最终输出 DN 也无条纹
    destriped = []
    for r in selected:
        stack = r.raw_stack.copy()
        if group == "VNIR":
            for b in range(stack.shape[0]):
                stack[b] = destripe_vnir(stack[b])
        elif group == "TIR":
            for b in range(stack.shape[0]):
                stack[b] = destripe_tir(stack[b])
        destriped.append(stack)
    blend = weighted_blend_raw(destriped, group)

    outputs = [
        save_stack(raw_composite, ref_profile, group, "raw",   resolution),
        save_stack(blend,         ref_profile, group, "blend", resolution),
    ]
    return outputs, records


# =============================================================================
# 15. 报告
# =============================================================================

def save_report(outputs: List[Path], records: List[SceneRecord],
                granules: Dict[str, GranuleRecord]) -> Path:
    report_file = REPORT_DIR / "aster_download_report.json"
    safe_records = []
    for r in records:
        d = asdict(r)
        d.pop("raw_stack",  None)
        d.pop("norm_stack", None)
        safe_records.append(d)
    data = {
        "created_at"   : datetime.now().isoformat(),
        "corrections"  : [
            "[校正1] ALWAYS_SEARCH_AND_SUPPLEMENT 默认 False，有本地文件直接处理",
            "[校正2] main() 重构：本地文件存在时完全跳过 Earthdata 登录和搜索",
            "[校正3] weighted_blend_raw 空列表 IndexError bug 修复",
            "[校正4] list_local_tifs 最小文件 10KB，过滤损坏/空文件",
            "[校正5] scene_id_from_path 增加 _B\\d+ 尾部残留清理",
        ],
        "preserved"    : [
            "DEM 精确格网：from_origin + 显式 dst_transform",
            "feather_weight：distance_transform_edt（处理倾斜斜边）",
            "SEARCH_BBOX_BUFFER_DEG 0.18°（角部场景覆盖）",
            "match_to_reference：重叠区直方图匹配",
            "CONSERVATIVE_CLOUD_MASK：保守云检测",
            "白天过滤：UTC 09:30-13:00",
            "输出真实 DN 值：raw + blend（非归一化 0-1）",
        ],
        "parameters"   : {
            "always_supplement"      : ALWAYS_SEARCH_AND_SUPPLEMENT,
            "daytime_utc"            : f"{DAYTIME_UTC_MIN}-{DAYTIME_UTC_MAX}",
            "search_bbox_buffer_deg" : SEARCH_BBOX_BUFFER_DEG,
            "max_download_granules"  : MAX_DOWNLOAD_GRANULES,
            "min_coverage_pct"       : MIN_FINAL_COVERAGE_PERCENT,
        },
        "outputs"      : [str(p) for p in outputs],
        "scene_records": safe_records,
        "granules"     : {k: asdict(v) for k, v in granules.items()},
    }
    with open(report_file, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"\n[REPORT] {report_file}")
    return report_file


# =============================================================================
# 16. 主程序
# =============================================================================

def main():
    print("=" * 80)
    print("ASTER AST_L1T  最终校正版")
    print(f"  下载模式: {'补充下载' if ALWAYS_SEARCH_AND_SUPPLEMENT else '优先使用本地文件'}")
    print(f"  白天窗口: UTC {DAYTIME_UTC_MIN//10000:02d}:{DAYTIME_UTC_MIN%10000//100:02d}"
          f"–{DAYTIME_UTC_MAX//10000:02d}:{DAYTIME_UTC_MAX%10000//100:02d}")
    print(f"  BBOX 扩展: ±{SEARCH_BBOX_BUFFER_DEG}°")
    print("=" * 80)

    aoi, bbox = load_aoi_and_bbox()

    # ★ [校正2] 统一入口：有本地文件+False → 跳过登录和搜索
    files, granules = prepare_files_and_granules(bbox)

    all_outputs: List[Path] = []
    all_records: List[SceneRecord] = []
    for group in GROUPS:
        outputs, records = process_group(files, granules, aoi, group)
        all_outputs.extend(outputs)
        all_records.extend(records)

    save_report(all_outputs, all_records, granules)

    print("\n" + "=" * 80)
    print("[DONE] 输出文件：")
    for p in all_outputs:
        print(f"  {p}")
    print()
    print("【ArcGIS/QGIS 显示】百分比截断 2%-98%")
    print("【VNIR 假彩色】★ 波段1(B3N)=红  波段2(B02)=绿  波段3(B01)=蓝")
    print("              （近红外为红色通道，植被显红，裸地显棕）")
    print("【TIR  假彩色】波段1(B10)=红  波段2(B11)=绿  波段3(B12)=蓝")
    print()
    print("【再次运行时（无需重新下载）】")
    print("  确认 ALWAYS_SEARCH_AND_SUPPLEMENT = False  → 直接跳过登录和下载")
    print("【需要补充下载时】")
    print("  将 ALWAYS_SEARCH_AND_SUPPLEMENT 改为 True  → 重新搜索并追加下载")
    print("=" * 80)


if __name__ == "__main__":
    main()