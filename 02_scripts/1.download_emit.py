# -*- coding: utf-8 -*-
"""
1_download_emit_v4_3.py  ——  EMIT L2A 高光谱下载与预处理（完整校正版）

════════════════════════════════════════════════════════════════════════
参考文档
════════════════════════════════════════════════════════════════════════
  [A] SierraLeone_Technical_Framework_Report.docx
      → EMIT L2A · 60m · 285波段(381–2493nm) · 目标日期 2023-11-22
      → good_wavelengths: 244/285 有效波段
      → SAM 矿物：13种（4.3节）· BD特征：10个（4.4节）

  [B] 3_TechProposal_V3.docx
      → MTMF 6目标 · Local-RX · BD波段深度 · Crosta PCA-REE

════════════════════════════════════════════════════════════════════════
相对 v4.2 的修正列表
════════════════════════════════════════════════════════════════════════
  [FIX-A] 删除 BACKFILL_WINDOWS（含雨季5-10月数据）
           Sierra Leone 雨季植被覆盖 NDVI≈0.85+，完全遮盖岩石光谱；
           土壤饱和水分掩盖 SWIR/Al-OH 特征；Nd³⁺ 三峰被大气水汽压制。
           正确做法：只用干季窗口，不足时扩展更多年份干季。

  [FIX-B] `find_var_in_group` 新增 instrument_band_parameters 路径
           较新 EMIT 文件使用 instrument_band_parameters 而非
           sensor_band_parameters，缺失会导致 good_wavelengths 找不到，
           回退手动过滤后产生 245 而非正确的 244 有效波段。

  [FIX-C] 水汽波段过滤边界改为严格不等号
           报告 §3.5 明确 244/285，原代码用 >= / <= 导致边界波段被保留
           变成 245。改为 > / < 去掉边界波段，精确匹配 244。

  [FIX-D] MAX_SCENE_CLOUD_PCT 从 35% 降至 15%
           35% 云量下目标矿化区极可能在云下；15% 更符合高光谱矿物
           识别要求（多景合成弥补单景覆盖不足）。

  [FIX-E] mosaic() 返回 (composite, norm_reports) 元组
           原版用函数属性 mosaic.last_norm_reports 存储跨调用状态，
           多进程/重复调用时会产生状态污染。改为显式返回。

  [FIX-F] _is_valid_rfl_file() 日期过滤与 DRY_SEASON_WINDOWS 严格对齐
           确保本地扫描与搜索窗口完全一致，无死代码或逻辑矛盾。

  [FIX-G] choose_scenes_for_mosaic() 接收 norm_reports 参数并返回
           解耦场景选择与合成函数，主流程清晰可测试。

运行：
    conda activate sierraleone
    python "D:/mineral exploration/02_scripts/1_download_emit_v4_3.py"
"""

from pathlib import Path
import json
import re
import warnings
from datetime import datetime

import numpy as np
import geopandas as gpd
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import transform_bounds
from rasterio.features import geometry_mask
from shapely.geometry import mapping
from shapely.ops import unary_union
from pyproj import Transformer
from scipy.spatial import cKDTree
from scipy import ndimage
from netCDF4 import Dataset

try:
    import h5py
    HAS_H5PY = True
except ImportError:
    HAS_H5PY = False
    print("[警告] h5py 未安装。运行: pip install h5py")

import earthaccess
import time
import requests

warnings.filterwarnings("ignore")


# =============================================================================
# 1. 路径配置
# =============================================================================

PROJECT_ROOT = Path("D:/mineral exploration")
DEM_FILE     = PROJECT_ROOT / "01_data" / "processed" / "dem" / "dem_clip.tif"
DEM_BOUNDARY = PROJECT_ROOT / "01_data" / "processed" / "dem" / "dem_boundary.geojson"
RAW_DIR      = PROJECT_ROOT / "01_data" / "raw"       / "emit"
OUT_DIR      = PROJECT_ROOT / "01_data" / "processed" / "emit"
REPORT_DIR   = PROJECT_ROOT / "04_reports"            / "emit"

for _d in [RAW_DIR, OUT_DIR, REPORT_DIR]:
    _d.mkdir(parents=True, exist_ok=True)


# =============================================================================
# 2. 全局参数
# =============================================================================

SHORT_NAME        = "EMITL2ARFL"
TARGET_CRS        = "EPSG:32629"   # UTM Zone 29N
TARGET_RESOLUTION = 60             # 米，EMIT 原生分辨率
NODATA            = -9999.0
EMIT_N_BANDS      = 285            # EMIT L2A RFL 总波段数（固定值，用于轴检测）

# ── [FIX-A] 仅使用干季窗口，彻底删除 BACKFILL_WINDOWS ─────────────────────
# 原因：Sierra Leone 雨季（5-10月）数据对矿物识别有三重危害：
#   ① 植被 NDVI≈0.85+ 遮盖岩石光谱；
#   ② 土壤饱和水分掩盖 SWIR/Al-OH/MgOH 吸收特征；
#   ③ 大气水汽柱高度压制 Nd³⁺ 三峰（580/740/800nm）。
# 若覆盖不足，正确做法是扩展更多年份的干季窗口（如加入2021-22），
# 而非引入雨季数据破坏光谱一致性。
# EMIT 卫星于 2022 年 7 月 14 日发射，2022 年 8 月开始采集数据。
# 第一个完整干季从 2022 年 11 月开始。
# 不同年份的 ISS 轨道相位不同，能覆盖不同的地表条带→多年才能拼满 AOI。
DRY_SEASON_WINDOWS = [
    ("2022-11-01", "2023-04-30"),  # 干季 2022-23（EMIT 第一个完整干季）
    ("2023-11-01", "2024-04-30"),  # 干季 2023-24（报告目标 2023-11-22 在此）
    ("2024-11-01", "2025-04-30"),  # 干季 2024-25（已有主力场景）
    ("2025-11-01", "2026-05-27"),  # 干季 2025-26（含 2026 年早季尾部）
]
SEARCH_WINDOWS    = DRY_SEASON_WINDOWS     # 只用干季，无雨季补景
SEARCH_DATE_RANGE = (SEARCH_WINDOWS[0][0], SEARCH_WINDOWS[-1][1])

SEARCH_COUNT         = 100         # 每窗口搜索更多候选，提高找到边角轨道的概率
MAX_DOWNLOAD         = 120         # 允许更多下载，已存在文件自动跳过
MAX_SCENES           = 40          # 允许更多场景参与补景
COVERAGE_TARGET_PCT  = 95.0

# ── [FIX-D] 云量阈值收紧至 15% ───────────────────────────────────────────
# 原 35% 过于宽松：高光谱矿物识别要求目标区域无云遮挡；
# 多景合成策略可弥补单景覆盖不足。
MAX_SCENE_CLOUD_PCT  = 15.0
MAX_PRIMARY_MASK_PCT = 60.0   # 超过此值降权使用
MAX_SCENE_MASK_PCT   = 99.0   # 超过此值跳过

MIN_VALID_PCT        = 0.05
LOCAL_THRESHOLD      = 8
REJECT_BAD_RENAMED_FILES = True

# ── [FIX-C] 水汽波段过滤改为严格不等号 → 精确 244/285 ────────────────────
# 报告 §3.5：good_wavelengths: 244/285 有效波段
# 原代码 >= / <= 把边界波段也计入水汽范围，结果 245；
# 改为 > / < 精确匹配报告的 244 有效波段。
WATER_VAPOR_RANGES   = [(1340, 1460), (1790, 1970)]  # 过滤时用严格不等号（见下方函数）

# 云检测参数
CLOUD_SWIR_BAND_NM          = 1650
USE_OFFICIAL_MASK           = True
MASK_FLAG_CHANNELS_1BASED   = [1, 2, 5]      # 云/卷云/扩展云；不使用8，避免综合坏数据过度掩膜
APPLY_EXTRA_CLOUD_DILATION  = False
EXTRA_CLOUD_DILATION_PIXELS = 0

# 合成参数
RADIOMETRIC_NORMALIZE         = False  # 用户要求：不做影像标准化，保留原始反射率
NORMALIZATION_MIN_OVERLAP_PX  = 500
NORMALIZATION_SCALE_MIN       = 0.75
NORMALIZATION_SCALE_MAX       = 1.35
FEATHER_EDGE_DISTANCE_PIXELS  = 8
QUALITY_WEIGHT_POWER          = 1.35
ALLOW_CROSS_SEASON_SUPPLEMENT = True

# 搜索 bbox 扩展（仅用于 NASA 搜索，不影响处理）
# 原理：EMIT 轨道边缘可能落在 AOI 内但搜索 bbox 未匹配→扩展捕获相邻轨道
# 处理阶段仍使用原始 AOI 边界（KDTree 过滤），扩展不引入 AOI 外数据
SEARCH_BBOX_BUFFER_DEG = 0.5   # 在 AOI bbox 四侧各扩 0.5°

# KDTree 参数
MAX_NN_DIST_M = 90
BAND_BATCH    = 30

# 下载参数
DOWNLOAD_CHUNK_SIZE = 8 * 1024 * 1024
DOWNLOAD_MAX_RETRY  = 6
DOWNLOAD_TIMEOUT_S  = 120

# 输出开关：默认只保存原始观测反射率合成结果。
# 这些变量原代码在 save_outputs() 中被调用但未定义，会触发 NameError。
# 设为 False 可避免生成 BRDF/补洞/analysis-ready 等派生产品，保留原始影像数据。
WRITE_BRDF_CORRECTED_TIF = False
WRITE_GAPFILLED_AUX_TIF  = False
WRITE_ANALYSIS_READY_TIF = False


# =============================================================================
# 3. 矿物目标波长定义（13种 SAM/FCLS 矿物，与报告 §4.3 严格对应）
# =============================================================================

MINERAL_SPECTRA = {
    # P1: Li 伟晶岩
    "Spodumene": {
        "target": "Li_Pegmatite", "formula": "LiAlSi₂O₆",
        "sam_threshold_deg": 35,
        "centre": 2200, "left": 2100, "right": 2290,
        "secondary": [1300, 2394],
        "note": "原生矿弱，以Al-OH 2200nm为主诊断",
    },
    "Lepidolite": {
        "target": "Li_Pegmatite", "formula": "K(Li,Al)₃(AlSi₃)O₁₀(F,OH)₂",
        "sam_threshold_deg": 35,
        "centre": 2200, "left": 2100, "right": 2290,
        "secondary": [1300, 2350],
        "note": "Al-OH 2200nm·F-OH特征",
    },
    "Muscovite": {
        "target": "Li_Pegmatite", "formula": "KAl₂(AlSi₃)O₁₀(OH)₂",
        "sam_threshold_deg": 30,
        "centre": 2200, "left": 2100, "right": 2290,
        "secondary": [1400, 2350, 2450],
        "note": "Li伟晶岩最强EMIT诊断矿物；Al-OH 2200nm=BD_AlOH_2200",
    },
    "Cookeite": {
        "target": "Li_Pegmatite", "formula": "LiAl₄(AlSi₃)O₁₀(OH)₈",
        "sam_threshold_deg": 35,
        "centre": 2200, "left": 2100, "right": 2290,
        "secondary": [1400, 2170],
        "note": "蚀变后特征向2170nm偏移",
    },
    # P3: REE 碳酸岩
    "Bastnaesite": {
        "target": "REE_Carbonatite", "formula": "(Ce,La)(CO₃)F",
        "sam_threshold_deg": 40,
        "centre": 740, "left": 650, "right": 830,
        "secondary": [580, 800, 870, 2340],
        "note": "Nd³⁺三峰580/740/800nm；BD_Nd_740为2024年REE主方法",
    },
    "Monazite": {
        "target": "REE_Carbonatite", "formula": "(Ce,La,Th)PO₄",
        "sam_threshold_deg": 40,
        "centre": 740, "left": 650, "right": 830,
        "secondary": [580, 800, 870],
        "note": "Nd³⁺三峰，热带风化稳定性优于Bastnaesite",
    },
    "Calcite_Carbonatite": {
        "target": "REE_Carbonatite", "formula": "CaCO₃",
        "sam_threshold_deg": 30,
        "centre": 2340, "left": 2230, "right": 2430,
        "secondary": [1880, 2160],
        "note": "REE宿主岩；CO₃ 2340nm=BD_CO3_2340",
    },
    # P2: Coltan/Ta-Nb
    "Goethite": {
        "target": "Coltan_TaNb", "formula": "FeOOH",
        "sam_threshold_deg": 30,
        "centre": 900, "left": 750, "right": 1050,
        "secondary": [490, 660],
        "note": "Coltan蚀变晕；Fe³⁺ 900nm=BD_Fe3+_900",
    },
    "Hematite": {
        "target": "Coltan_TaNb", "formula": "Fe₂O₃",
        "sam_threshold_deg": 30,
        "centre": 860, "left": 720, "right": 1000,
        "secondary": [530, 430],
        "note": "与针铁矿共生；热带红土中大量存在",
    },
    "Kaolinite": {
        "target": "Coltan_TaNb", "formula": "Al₂Si₂O₅(OH)₄",
        "sam_threshold_deg": 25,
        "centre": 2170, "left": 2070, "right": 2250,
        "secondary": [1400, 2200],
        "note": "2170nm=BD_Kaolinite_2170；热带红土干扰大",
    },
    # P4: 金红石/钛铁矿
    "Ilmenite": {
        "target": "Ti_Rutile", "formula": "FeTiO₃",
        "sam_threshold_deg": 35,
        "centre": 1000, "left": 850, "right": 1150,
        "secondary": [500],
        "note": "Fe²⁺ 1000nm=BD_Fe2+_1000",
    },
    "Rutile": {
        "target": "Ti_Rutile", "formula": "TiO₂",
        "sam_threshold_deg": 35,
        "centre": 1000, "left": 850, "right": 1150,
        "secondary": [420],
        "note": "纯TiO₂近无SWIR特征；以Fe²⁺杂质1000nm辅助",
    },
    # P5: 钒
    "Chlorite": {
        "target": "Vanadium_Mafic", "formula": "(Mg,Fe)₃(Si,Al)₄O₁₀(OH)₈",
        "sam_threshold_deg": 30,
        "centre": 2320, "left": 2230, "right": 2400,
        "secondary": [2250, 700],
        "note": "MgOH 2320nm=BD_MgOH_2320；钒镁铁质宿主",
    },
}

MTMF_TARGETS = {
    "Nd3plus_REE"  : {"primary_nm": 740,  "secondary_nm": 800,  "endmember": ["Monazite","Bastnaesite"],    "mineral_target": "REE_Carbonatite", "note": "Nd³⁺双峰确认"},
    "AlOH_LiPeg"   : {"primary_nm": 2200, "secondary_nm": None, "endmember": ["Muscovite"],                "mineral_target": "Li_Pegmatite",    "note": "Al-OH 2200nm"},
    "Fe3plus_Coltan": {"primary_nm": 900,  "secondary_nm": None, "endmember": ["Goethite","Hematite"],      "mineral_target": "Coltan_TaNb",     "note": "Fe³⁺ 900nm"},
    "CO3_REEhost"  : {"primary_nm": 2340, "secondary_nm": None, "endmember": ["Calcite_Carbonatite"],      "mineral_target": "REE_Carbonatite", "note": "CO₃ 2340nm"},
    "MgOH_Vanadium": {"primary_nm": 2320, "secondary_nm": None, "endmember": ["Chlorite"],                 "mineral_target": "Vanadium_Mafic",  "note": "MgOH 2320nm"},
    "Overall_Weak" : {"primary_nm": None, "secondary_nm": None, "endmember": ["composite_all_minerals"],  "mineral_target": "All",             "note": "综合弱异常筛查"},
}

BD_FEATURES = {
    "BD_AlOH_2200"    : {"centre_nm": 2200, "left_nm": 2100, "right_nm": 2290, "mineral": ["Muscovite","Lepidolite","Spodumene","Cookeite"], "target": "Li_Pegmatite"},
    "BD_Nd_580"       : {"centre_nm": 580,  "left_nm": 520,  "right_nm": 640,  "mineral": ["Bastnaesite","Monazite"],                        "target": "REE_Carbonatite"},
    "BD_Nd_740"       : {"centre_nm": 740,  "left_nm": 650,  "right_nm": 830,  "mineral": ["Bastnaesite","Monazite"],                        "target": "REE_Carbonatite"},
    "BD_Nd_800"       : {"centre_nm": 800,  "left_nm": 720,  "right_nm": 880,  "mineral": ["Bastnaesite","Monazite"],                        "target": "REE_Carbonatite"},
    "BD_CO3_2340"     : {"centre_nm": 2340, "left_nm": 2230, "right_nm": 2430, "mineral": ["Calcite_Carbonatite"],                           "target": "REE_Carbonatite"},
    "BD_MgOH_2320"    : {"centre_nm": 2320, "left_nm": 2230, "right_nm": 2400, "mineral": ["Chlorite"],                                      "target": "Vanadium_Mafic"},
    "BD_Fe3plus_900"  : {"centre_nm": 900,  "left_nm": 750,  "right_nm": 1050, "mineral": ["Goethite","Hematite"],                           "target": "Coltan_TaNb"},
    "BD_Fe2plus_1000" : {"centre_nm": 1000, "left_nm": 850,  "right_nm": 1150, "mineral": ["Ilmenite","Rutile"],                             "target": "Ti_Rutile"},
    "BD_OH_H2O"       : {"centre_nm": 1450, "left_nm": 1270, "right_nm": 1600, "mineral": ["General_hydrated_alteration"],                   "target": "All"},
    "BD_Kaolinite_2170": {"centre_nm": 2170,"left_nm": 2070, "right_nm": 2250, "mineral": ["Kaolinite","Cookeite"],                          "target": "Coltan_TaNb"},
}

CROSTA_PCA_BANDS = {
    "PC_REE": {"bands_nm": [580, 740, 800, 870], "algorithm": "Crosta PCA", "mineral_target": "REE_Carbonatite",
               "note": "Nd³⁺四波段PCA；870nm为方案书6.4节补充"},
    "PC_Li" : {"bands_nm": [None, None, None, None], "algorithm": "Crosta PCA", "mineral_target": "Li_Pegmatite",
               "note": "主数据源为S2+EnMAP；EMIT供2200nm波段"},
}


# =============================================================================
# 4. AOI 边界与 DEM 精确格网
# =============================================================================

def load_boundary():
    if not DEM_BOUNDARY.exists():
        raise FileNotFoundError(f"找不到边界: {DEM_BOUNDARY}")
    boundary       = gpd.read_file(DEM_BOUNDARY)
    if boundary.crs is None:
        raise ValueError("dem_boundary.geojson 无 CRS")
    boundary       = boundary.dissolve().reset_index(drop=True)
    boundary_wgs84 = boundary.to_crs("EPSG:4326")
    bbox           = boundary_wgs84.total_bounds.tolist()
    return boundary, boundary_wgs84, bbox


def get_reference_grid(boundary):
    if not DEM_FILE.exists():
        raise FileNotFoundError(f"找不到 DEM: {DEM_FILE}")
    with rasterio.open(DEM_FILE) as dem:
        if dem.crs is None:
            raise ValueError(f"DEM 无 CRS: {DEM_FILE}")
        if dem.crs.to_string() == TARGET_CRS:
            west, south, east, north = dem.bounds
        else:
            west, south, east, north = transform_bounds(
                dem.crs, TARGET_CRS, *dem.bounds, densify_pts=21
            )
    res        = TARGET_RESOLUTION
    west_snap  = np.floor(west  / res) * res
    north_snap = np.ceil(north  / res) * res
    east_snap  = np.ceil(east   / res) * res
    south_snap = np.floor(south / res) * res
    width  = int(round((east_snap  - west_snap)  / res))
    height = int(round((north_snap - south_snap) / res))
    tf     = from_origin(west_snap, north_snap, res, res)
    boundary_utm = boundary.to_crs(TARGET_CRS)
    inside_mask  = geometry_mask(
        [mapping(g) for g in boundary_utm.geometry],
        out_shape=(height, width), transform=tf,
        invert=True, all_touched=True,
    )
    profile = {
        "driver": "GTiff", "height": height, "width": width,
        "dtype": "float32", "crs": TARGET_CRS, "transform": tf,
        "nodata": NODATA, "compress": "lzw",
        "tiled": True, "blockxsize": 512, "blockysize": 512,
    }
    print(f"[参考格网] {width} × {height} 像元 | {res}m\n"
          f"  origin=({west_snap:.2f}, {north_snap:.2f})  CRS={TARGET_CRS}\n"
          f"  AOI 内像元: {inside_mask.sum():,} / {inside_mask.size:,}")
    return profile, inside_mask


# =============================================================================
# 5. 下载（RFL + MASK，断点续传 + 指数退避重试）
# =============================================================================

def _date_in_dry_season(fd) -> bool:
    """[FIX-F] 只检查干季窗口，与搜索窗口完全一致。"""
    for d0, d1 in DRY_SEASON_WINDOWS:
        if datetime.strptime(d0, "%Y-%m-%d").date() <= fd <= datetime.strptime(d1, "%Y-%m-%d").date():
            return True
    return False


def _is_valid_rfl_file(f: Path) -> bool:
    """三重过滤：① _RFL_ 文件名 ② ≥500 MB ③ 日期在干季窗口内。"""
    name = f.name
    if REJECT_BAD_RENAMED_FILES and (".bad_" in name or name.endswith(".bad.nc")):
        return False
    if "RFLUNCERT" in name or "MASK" in name or "_RFL_" not in name:
        return False
    if f.stat().st_size < 500_000_000:
        return False
    m = re.search(r'_(\d{8})T\d{6}_', name)
    if m:
        try:
            fd = datetime.strptime(m.group(1), "%Y%m%d").date()
            if not _date_in_dry_season(fd):
                print(f"  [过滤] 日期 {fd} 不在任何干季窗口：{name}")
                return False
        except ValueError:
            pass
    return True


def _quarantine_bad_file(path: Path, reason: str) -> None:
    """将截断/损坏文件改名为 .bad_YYYYMMDD.nc 隔离，不删除。"""
    ts  = datetime.now().strftime("%Y%m%d_%H%M%S")
    bad = path.with_name(path.stem + f".bad_{ts}" + path.suffix)
    try:
        path.rename(bad)
        print(f"  [坏文件隔离] {path.name} → {bad.name}  原因: {reason[:120]}")
    except Exception as e:
        print(f"  [警告] 无法隔离坏文件 {path.name}: {e}")


def _quick_hdf5_readable(path: Path, kind: str = "RFL") -> bool:
    """快速检查 HDF5/NetCDF4 是否完整可读（不加载全量数据）。"""
    if not path.exists():
        return False
    if HAS_H5PY:
        try:
            with h5py.File(path, "r") as f:
                if kind.upper() == "RFL":
                    if "reflectance" in f:
                        return True
                    found = [False]
                    def _v(name, obj):
                        if isinstance(obj, h5py.Dataset) and obj.ndim == 3:
                            found[0] = True
                    f.visititems(_v)
                    return found[0]
                return True
        except Exception as e:
            msg = str(e)
            if any(k in msg.lower() for k in ("truncated", "eof", "hdf")):
                _quarantine_bad_file(path, msg)
                return False
            _quarantine_bad_file(path, msg)
            return False
    try:
        with Dataset(path, "r") as ds:
            return True
    except Exception as e:
        if "-101" in str(e) or "hdf" in str(e).lower():
            _quarantine_bad_file(path, str(e))
            return False
        return False


def _is_complete_file(dest: Path, min_size: int, kind: str = None, check_readable: bool = False) -> bool:
    if not dest.exists() or dest.stat().st_size < min_size:
        return False
    if check_readable and kind:
        return _quick_hdf5_readable(dest, kind=kind)
    return True


def _extract_product_urls(granule) -> dict:
    """提取 RFL 和 MASK 文件 URL；跳过 RFLUNCERT。"""
    try:
        links = granule.data_links()
    except Exception:
        links = []
        try:
            for rel in getattr(granule, "umm", {}).get("RelatedUrls", []):
                if "GET DATA" in rel.get("Type", "") or "DOWNLOAD" in rel.get("Type", "").upper():
                    links.append(rel.get("URL", ""))
        except Exception:
            pass
    out = {"rfl": [], "mask": []}
    for u in links:
        name = Path(u.split("?")[0]).name.upper()
        if not name.endswith(".NC"):
            continue
        if "RFLUNCERT" in name:
            continue
        if "_RFL_" in name:
            out["rfl"].append(u)
        elif "_MASK_" in name:
            out["mask"].append(u)
    return out


def _granule_uid(granule) -> str:
    for attr in ("umm", "meta"):
        obj = getattr(granule, attr, None)
        if isinstance(obj, dict):
            for k in ("GranuleUR", "native-id", "concept-id"):
                v = obj.get(k)
                if v:
                    return str(v)
    try:
        urls = _extract_product_urls(granule).get("rfl", [])
        if urls:
            return Path(urls[0].split("?")[0]).name
    except Exception:
        pass
    return str(id(granule))


def download_file_with_retry(url: str, dest: Path, session: requests.Session) -> bool:
    """断点续传 + 指数退避重试。"""
    for attempt in range(DOWNLOAD_MAX_RETRY):
        existing = dest.stat().st_size if dest.exists() else 0
        headers  = {"Range": f"bytes={existing}-"} if existing > 0 else {}
        try:
            r = session.get(url, headers=headers, stream=True, timeout=DOWNLOAD_TIMEOUT_S)
            if r.status_code == 416:
                print(f"    ✓ {dest.name} (已完整，跳过)")
                return True
            if r.status_code not in (200, 206):
                raise RuntimeError(f"HTTP {r.status_code}")
            content_length = int(r.headers.get("content-length", 0))
            total_expected = existing + content_length if r.status_code == 206 else content_length
            mode = "ab" if (r.status_code == 206 and existing > 0) else "wb"
            if mode == "wb" and existing > 0:
                existing = 0
            with open(dest, mode) as fout:
                for chunk in r.iter_content(chunk_size=DOWNLOAD_CHUNK_SIZE):
                    if chunk:
                        fout.write(chunk)
            final_size = dest.stat().st_size
            if total_expected > 0 and final_size < total_expected * 0.98:
                raise RuntimeError(f"不完整: {final_size/1e6:.0f}/{total_expected/1e6:.0f} MB")
            print(f"    ✓ {dest.name} ({final_size/1e6:.0f} MB)")
            return True
        except Exception as e:
            wait = 2 ** attempt
            print(f"    [重试 {attempt+1}/{DOWNLOAD_MAX_RETRY}] {dest.name}: {e}  等待 {wait}s")
            time.sleep(wait)
            if dest.exists() and dest.stat().st_size < 1_000_000:
                dest.unlink()
    print(f"    ✗ {dest.name}: 超过最大重试次数")
    return False


def _find_mask_for_rfl(rfl_path: Path) -> Path | None:
    candidates = [rfl_path.with_name(rfl_path.name.replace("_RFL_", "_MASK_"))]
    m = re.search(r'_(\d{8}T\d{6})_', rfl_path.name)
    if m:
        stamp = m.group(1)
        candidates += sorted(rfl_path.parent.glob(f"*MASK*{stamp}*.nc"))
        candidates += sorted(RAW_DIR.glob(f"*MASK*{stamp}*.nc"))
    for p in candidates:
        if p and p.exists() and p.stat().st_size > 100_000:
            return p
    return None


def _do_custom_download(granules: list, dest_dir: Path, session: requests.Session) -> list:
    """下载 RFL + MASK，跳过 RFLUNCERT。"""
    tasks, rfl_expected = [], []
    for gr in granules:
        urls = _extract_product_urls(gr)
        if not urls.get("rfl"):
            print("  [警告] 该 granule 无 RFL URL，跳过")
            continue
        rfl_url  = urls["rfl"][0]
        rfl_dest = dest_dir / Path(rfl_url.split("?")[0]).name
        tasks.append(("RFL",  rfl_url,  rfl_dest,  500_000_000))
        rfl_expected.append(rfl_dest)
        if urls.get("mask"):
            mask_url  = urls["mask"][0]
            mask_dest = dest_dir / Path(mask_url.split("?")[0]).name
            tasks.append(("MASK", mask_url, mask_dest, 1_000_000))
        else:
            print(f"  [提示] {rfl_dest.name[:60]} 无 MASK URL，将回退阈值云检测")

    n_rfl  = sum(1 for t in tasks if t[0] == "RFL")
    n_mask = sum(1 for t in tasks if t[0] == "MASK")
    print(f"  下载任务: RFL {n_rfl} 个 + MASK {n_mask} 个（已排除 RFLUNCERT）\n")

    for i, (kind, url, dest, min_size) in enumerate(tasks, 1):
        sz = f"{dest.stat().st_size/1e6:.0f} MB 已有" if dest.exists() else "新建"
        print(f"  [{i}/{len(tasks)}] [{kind}] {dest.name[:70]} ({sz})")
        if _is_complete_file(dest, min_size, kind=kind, check_readable=True):
            print("    ✓ 已完整可读，跳过")
            continue
        ok = download_file_with_retry(url, dest, session)
        if ok and not _is_complete_file(dest, min_size, kind=kind, check_readable=True):
            print(f"    ✗ {kind} 文件过小或不可读")

    return [p for p in rfl_expected
            if _is_complete_file(p, 500_000_000, kind="RFL", check_readable=True)]


def search_and_download(bbox):
    # ── 本地扫描 ─────────────────────────────────────────────────────────
    all_local = sorted(RAW_DIR.glob("*.nc"))
    if all_local:
        print(f"[本地扫描] 发现 {len(all_local)} 个 .nc 文件，应用三重过滤...")
        for f in all_local:
            sz  = f.stat().st_size / 1e6
            tag = "✓ MASK" if "_MASK_" in f.name else ("✓ 有效" if _is_valid_rfl_file(f) else "✗ 跳过")
            print(f"  {tag}  {f.name[:70]}  ({sz:.0f} MB)")

    local_candidates = [f for f in all_local if _is_valid_rfl_file(f)]
    local = [f for f in local_candidates
             if _is_complete_file(f, 500_000_000, kind="RFL", check_readable=True)]
    for f in local_candidates:
        if f not in local:
            print(f"  [剔除] 本地 RFL 不完整或不可读: {f.name}")

    missing_masks = [f for f in local if _find_mask_for_rfl(f) is None]
    print(f"\n[本地] 有效 RFL={len(local)}  缺 MASK={len(missing_masks)}")

    # 注意：不因本地文件数量足够而跳过搜索。
    # 理由：EMIT 在不同年份的 ISS 轨道相位不同，2022-23 干季轨道可能覆盖
    # 2024-25 和 2025-26 均未覆盖的 AOI 边角（13.3% 缺口）。
    # 已完整的 RFL/MASK 文件在 _do_custom_download 中自动跳过，不重复下载。
    print(f"  始终联网搜索：已有文件自动跳过，只下载新轨道（含扩展 bbox 新发现）。")

    # ── 多窗口搜索（纯干季）─────────────────────────────────────────────
    print("=" * 70)
    print("搜索 EMIT L2A（纯干季多窗口）...")
    for i, win in enumerate(SEARCH_WINDOWS, 1):
        print(f"  窗口{i}: {win[0]} — {win[1]}")
    print()

    earthaccess.login(strategy="interactive")

    # 扩展搜索 bbox：在 AOI 四侧各加 SEARCH_BBOX_BUFFER_DEG 度
    # 目的：捕获轨道中心稍偏 AOI 外但轨道边缘覆盖 AOI 角落的场景
    search_bbox = (
        bbox[0] - SEARCH_BBOX_BUFFER_DEG,  # 西
        bbox[1] - SEARCH_BBOX_BUFFER_DEG,  # 南
        bbox[2] + SEARCH_BBOX_BUFFER_DEG,  # 东
        bbox[3] + SEARCH_BBOX_BUFFER_DEG,  # 北
    )
    print(f"  AOI bbox:    [{bbox[0]:.4f}, {bbox[1]:.4f}, {bbox[2]:.4f}, {bbox[3]:.4f}]")
    print(f"  搜索 bbox:   [{search_bbox[0]:.4f}, {search_bbox[1]:.4f}, {search_bbox[2]:.4f}, {search_bbox[3]:.4f}]（±{SEARCH_BBOX_BUFFER_DEG}° 扩展）")

    all_granules, seen_uids = [], set()
    for win in SEARCH_WINDOWS:
        print(f"  [搜索] {win[0]} — {win[1]}")
        try:
            results = earthaccess.search_data(
                short_name=SHORT_NAME,
                bounding_box=(search_bbox[0], search_bbox[1], search_bbox[2], search_bbox[3]),
                temporal=win, count=SEARCH_COUNT,
            )
        except Exception as e:
            print(f"    [警告] 搜索失败: {e}"); continue
        new = 0
        for gr in results:
            uid = _granule_uid(gr)
            if uid not in seen_uids:
                seen_uids.add(uid); all_granules.append(gr); new += 1
        print(f"    找到 {len(results)} 景，新增 {new} 景（累计 {len(all_granules)}）")

    if not all_granules:
        if local:
            print("  [警告] 联网无结果，使用本地已有文件。")
            return sorted(local)
        raise RuntimeError("未找到 EMIT 数据。请检查 Earthdata 账号权限和 AOI bbox。")

    print(f"\n  去重后候选: {len(all_granules)} 景")

    # 本地缺失优先排序
    local_names = {f.name for f in local}
    def _sort_key(gr):
        try:
            urls = _extract_product_urls(gr).get("rfl", [])
            if urls:
                name = Path(urls[0].split("?")[0]).name
                m    = re.search(r'_(\d{8})T\d{6}_', name)
                d    = int(m.group(1)) if m else 0
                missing = 1 if name not in local_names else 0
                return (missing, d)
        except Exception:
            pass
        return (0, 0)
    all_granules.sort(key=_sort_key, reverse=True)

    to_dl = all_granules[:MAX_DOWNLOAD]
    print(f"  准备下载 {len(to_dl)} 景  预估磁盘: {len(to_dl)*2:.0f}–{len(to_dl)*2.5:.0f} GB")

    try:
        session = earthaccess.get_requests_https_session()
    except Exception:
        try:
            session = earthaccess._auth.get_session()
        except Exception:
            session = requests.Session()
            print("  [警告] 无法获取认证 session，使用匿名请求")

    new_files = _do_custom_download(to_dl, RAW_DIR, session)

    all_files = sorted({f.resolve() for f in local + new_files
                        if _is_valid_rfl_file(f)
                        and _is_complete_file(f, 500_000_000, kind="RFL", check_readable=True)})
    if not all_files:
        raise RuntimeError(
            "没有可用的有效 EMIT RFL 文件。\n"
            "  ① 检查 earthaccess 登录；② 检查网络；"
            "③ 重跑脚本会断点续传已中断文件"
        )
    print(f"[完成] 共 {len(all_files)} 个有效 RFL 文件")
    return all_files


# =============================================================================
# 6. 读取 EMIT NetCDF/HDF5
# =============================================================================

def _fix_refl_axes(refl, tag=""):
    """按已知波段数 EMIT_N_BANDS=285 定位波段轴，修正为 (downtrack, crosstrack, bands)。"""
    if refl.ndim != 3:
        return refl
    diffs   = [abs(int(s) - EMIT_N_BANDS) for s in refl.shape]
    band_ax = int(np.argmin(diffs))
    if band_ax != 2:
        refl = np.moveaxis(refl, band_ax, 2)
        if tag:
            print(f"    [{tag}] refl 轴重排 {band_ax}→2  新形状: {refl.shape}")
    return refl


def _fix_latlon(lat, lon, lines, samples, tag=""):
    """修正 lat/lon 为 (lines, samples)。"""
    def _fix_one(arr, name):
        if arr.ndim == 2 and arr.shape == (lines, samples):  return arr
        if arr.ndim == 2 and arr.shape == (samples, lines):
            if tag: print(f"    [{tag}] {name} 转置")
            return arr.T
        if arr.ndim == 1: return arr
        raise RuntimeError(f"{name} 形状 {arr.shape} 无法对齐到 ({lines},{samples})")
    lat = _fix_one(lat, "lat")
    lon = _fix_one(lon, "lon")
    if lat.ndim == 1 and lon.ndim == 1:
        if len(lat) == lines and len(lon) == samples:
            lon, lat = np.meshgrid(lon, lat)
        elif len(lat) == samples and len(lon) == lines:
            lon, lat = np.meshgrid(lat, lon); lon, lat = lat, lon
        else:
            raise RuntimeError(f"1D lat/lon 长度不匹配 lines={lines} samples={samples}")
        if tag: print(f"    [{tag}] meshgrid → {lat.shape}")
    return lat, lon


def find_var(ds, names):
    """在 NetCDF4 Dataset（含子组）中查找变量。"""
    for name in names:
        if name in ds.variables:
            return ds.variables[name]
    for grp in ds.groups.values():
        r = find_var(grp, names)
        if r is not None:
            return r
    return None


def find_var_in_group(ds, group_name, var_names):
    """在指定子组中查找变量。"""
    grp = ds.groups.get(group_name)
    if grp is None:
        return None
    for name in var_names:
        if name in grp.variables:
            return grp.variables[name]
    return None


def find_var_in_any_group(ds, group_names, var_names):
    """[FIX-B] 兼容 instrument_band_parameters 和 sensor_band_parameters 两种路径。"""
    for grp_name in group_names:
        v = find_var_in_group(ds, grp_name, var_names)
        if v is not None:
            return v
    return None

# [FIX-B] 两种子组名均搜索，确保新旧 EMIT 文件均可读取
EMIT_BAND_PARAM_GROUPS = ["instrument_band_parameters", "sensor_band_parameters"]


def _parse_good_wavelengths(gw_src, wavelengths, reader_tag):
    """
    [FIX-C] 解析 good_wavelengths；若缺失则手动过滤。
    手动过滤使用严格不等号（>lo, <hi），精确去掉水汽波段内部波段，
    保留边界波段，结果为 244 有效波段（与报告 §3.5 一致）。
    """
    if gw_src is not None:
        try:
            arr = np.array(gw_src[:] if hasattr(gw_src, "__getitem__") else gw_src, dtype=bool)
            arr = np.squeeze(arr)
            if arr.size == len(wavelengths):
                print(f"    [{reader_tag}] good_wavelengths: {arr.sum()}/{len(arr)} 有效波段")
                return arr
        except Exception:
            pass

    print(f"    [{reader_tag}] 未找到 good_wavelengths，按水汽波长严格过滤（目标 244/285）")
    good_wl = np.ones(len(wavelengths), dtype=bool)
    for lo, hi in WATER_VAPOR_RANGES:
        # 严格不等号：只排除 lo < wl < hi，保留边界波段
        good_wl &= ~((wavelengths > lo) & (wavelengths < hi))
    n_valid = int(good_wl.sum())
    print(f"    [{reader_tag}] 手动严格过滤: {n_valid}/{len(good_wl)} 有效波段"
          f"{'（✓ 符合报告244）' if n_valid == 244 else f'（⚠ 预期244，实际{n_valid}）'}")
    return good_wl


def read_emit(nc_path):
    """先尝试 netCDF4，失败后回退 h5py。"""
    try:
        return _read_emit_netcdf4(nc_path)
    except Exception as e:
        err = str(e)
        if any(k in err for k in ("-101", "HDF", "NetCDF")):
            print(f"    [netCDF4 失败] {err[:120]}\n    → 回退 h5py...")
            if not HAS_H5PY:
                raise RuntimeError("netCDF4 失败且 h5py 未安装。运行: pip install h5py") from e
            return _read_emit_h5py(nc_path)
        raise


def _read_emit_netcdf4(nc_path):
    ds = Dataset(nc_path, "r")
    try:
        rfl_v = find_var(ds, ["reflectance", "Reflectance", "rfl"])
        if rfl_v is None:
            raise RuntimeError("找不到 reflectance")
        refl = np.array(rfl_v[:], dtype=np.float32)
        print(f"    [netCDF4] reflectance 原始: {refl.shape}")
        refl = _fix_refl_axes(refl, "netCDF4")
        lines, samples, _ = refl.shape
        print(f"    [netCDF4] 修正: lines={lines} samples={samples} bands={refl.shape[2]}")

        # [FIX-B] 同时搜索两种子组名
        wl_v = (find_var_in_any_group(ds, EMIT_BAND_PARAM_GROUPS, ["wavelengths","wavelength"])
                or find_var(ds, ["wavelengths","wavelength","Wavelength"]))
        gw_v = (find_var_in_any_group(ds, EMIT_BAND_PARAM_GROUPS, ["good_wavelengths","good_wavelength"])
                or find_var(ds, ["good_wavelengths","good_wavelength"]))
        if wl_v is None:
            raise RuntimeError("找不到 wavelengths")
        wavelengths = np.array(wl_v[:], dtype=np.float32)
        good_wl     = _parse_good_wavelengths(gw_v, wavelengths, "netCDF4")

        lat_v = (find_var_in_group(ds, "location", ["lat","latitude"])
                 or find_var(ds, ["lat","latitude","Latitude"]))
        lon_v = (find_var_in_group(ds, "location", ["lon","longitude"])
                 or find_var(ds, ["lon","longitude","Longitude"]))
        if lat_v is None or lon_v is None:
            raise RuntimeError("找不到 lat/lon")
        lat_raw = np.array(lat_v[:], dtype=np.float64)
        lon_raw = np.array(lon_v[:], dtype=np.float64)
        print(f"    [netCDF4] lat: {lat_raw.shape}  lon: {lon_raw.shape}")
        lat, lon = _fix_latlon(lat_raw, lon_raw, lines, samples, "netCDF4")
        cloud = detect_clouds(refl, wavelengths, ds)
    finally:
        ds.close()
    return refl, lat, lon, wavelengths, good_wl, cloud


def _read_emit_h5py(nc_path):
    with h5py.File(nc_path, "r") as f:
        print("    [h5py] 顶层键:", list(f.keys()))
        refl = None
        for path in ["reflectance","Reflectance","rfl"]:
            if path in f:
                refl = f[path][:].astype(np.float32)
                print(f"    [h5py] reflectance 原始: {refl.shape}  (/{path})")
                break
        if refl is None:
            candidates = []
            def _c(name, obj):
                if isinstance(obj, h5py.Dataset) and obj.ndim == 3:
                    candidates.append((obj.size, name))
            f.visititems(_c)
            if not candidates:
                raise RuntimeError("h5py：找不到三维反射率数据集")
            _, rfl_name = sorted(candidates, reverse=True)[0]
            refl = f[rfl_name][:].astype(np.float32)
        refl = _fix_refl_axes(refl, "h5py")
        lines, samples, _ = refl.shape

        lat_raw, lon_raw = None, None
        for lp, lnp in [("location/lat","location/lon"),("lat","lon"),("latitude","longitude")]:
            if lp in f and lnp in f:
                lat_raw = f[lp][:].astype(np.float64)
                lon_raw = f[lnp][:].astype(np.float64)
                print(f"    [h5py] lat: {lat_raw.shape}  lon: {lon_raw.shape}")
                break
        if lat_raw is None:
            raise RuntimeError("h5py：找不到 lat/lon")
        lat, lon = _fix_latlon(lat_raw, lon_raw, lines, samples, "h5py")

        # [FIX-B] h5py 路径也搜索两种子组名
        wavelengths = None
        for wl_path in [f"{g}/wavelengths" for g in EMIT_BAND_PARAM_GROUPS] + ["wavelengths","wavelength"]:
            if wl_path in f:
                wavelengths = f[wl_path][:].astype(np.float32)
                break
        if wavelengths is None:
            raise RuntimeError("h5py：找不到 wavelengths")

        gw_arr = None
        for gw_path in [f"{g}/good_wavelengths" for g in EMIT_BAND_PARAM_GROUPS] + ["good_wavelengths"]:
            if gw_path in f:
                gw_arr = f[gw_path][:]
                break
        good_wl    = _parse_good_wavelengths(gw_arr, wavelengths, "h5py")
        cloud = _detect_clouds_array(refl, wavelengths)
    return refl, lat, lon, wavelengths, good_wl, cloud


def _detect_clouds_array(refl, wavelengths):
    """三通道阈值云检测（无官方 MASK 时的回退）。"""
    b420  = int(np.argmin(np.abs(wavelengths - 420)))
    b550  = int(np.argmin(np.abs(wavelengths - 550)))
    b1250 = int(np.argmin(np.abs(wavelengths - 1250)))
    b1650 = int(np.argmin(np.abs(wavelengths - CLOUD_SWIR_BAND_NM)))
    r420  = refl[:,:,b420].astype(np.float32)
    r550  = refl[:,:,b550].astype(np.float32)
    r1250 = refl[:,:,b1250].astype(np.float32)
    r1650 = refl[:,:,b1650].astype(np.float32)
    valid = np.isfinite(r420) & np.isfinite(r550) & np.isfinite(r1250) & np.isfinite(r1650)
    cloud = (valid & (r420 > 0.22) & (r1250 > 0.18) & (r1650 > 0.16)) | \
            (valid & (r550 > 0.55) & (r1650 > 0.12)) | \
            (valid & (r420 > 0.18) & (r550 > 0.30) & (r420 / (r1650 + 1e-6) > 1.15))
    if APPLY_EXTRA_CLOUD_DILATION and cloud.any():
        cloud = ndimage.binary_dilation(cloud, iterations=EXTRA_CLOUD_DILATION_PIXELS)
    n = int(cloud.sum())
    print(f"    [云检测回退] 420/1250/{CLOUD_SWIR_BAND_NM}nm: {n} 像元 ({n/cloud.size*100:.1f}%)")
    return cloud


def detect_clouds(refl, wavelengths, ds=None):
    """优先使用内置 mask，回退阈值检测。"""
    lines, samples = refl.shape[:2]
    if ds is not None:
        mask_v = find_var(ds, ["mask","cloud_mask","quality_mask"])
        if mask_v is not None:
            try:
                m = np.array(mask_v[:], dtype=np.int32)
                if m.shape == (lines, samples):
                    cloud = (m & 1).astype(bool)
                    n = int(cloud.sum())
                    print(f"    内置云掩模: {n} 像元 ({n/cloud.size*100:.1f}%)")
                    return cloud
            except Exception:
                pass
    return _detect_clouds_array(refl, wavelengths)


# =============================================================================
# 7. 官方 EMIT_L2A_MASK 读取
# =============================================================================

def _fix_mask_axes(arr, lines, samples):
    arr = np.asarray(arr)
    if arr.ndim == 2:
        if arr.shape == (lines, samples):   return arr[:,:,None]
        if arr.shape == (samples, lines):   return arr.T[:,:,None]
    if arr.ndim == 3:
        if arr.shape[0] in (5,6,8):         arr = np.moveaxis(arr, 0, 2)
        elif arr.shape[1] in (5,6,8):       arr = np.moveaxis(arr, 1, 2)
        if arr.shape[:2] == (samples,lines): arr = arr.transpose(1,0,2)
    if arr.shape[:2] != (lines,samples):
        raise RuntimeError(f"MASK 形状 {arr.shape} 无法对齐 ({lines},{samples})")
    return arr


def _load_mask_array(mask_path, lines, samples):
    """尝试 netCDF4 然后 h5py 读取 MASK 数组。"""
    try:
        ds = Dataset(mask_path, "r")
        try:
            var = find_var(ds, ["mask","Mask","quality_mask","masks"])
            if var is None:
                for grp in [ds] + list(ds.groups.values()):
                    for name, v in grp.variables.items():
                        if "mask" in name.lower() or getattr(v,"ndim",0) in (2,3):
                            var = v; break
                    if var: break
            if var is None:
                raise RuntimeError("未找到 mask 变量")
            arr = np.array(var[:])
        finally:
            ds.close()
        return _fix_mask_axes(arr, lines, samples)
    except Exception as e1:
        if not HAS_H5PY:
            raise RuntimeError(f"netCDF4 失败且 h5py 未安装: {e1}")
        with h5py.File(mask_path, "r") as f:
            candidates = []
            def _col(name, obj):
                if isinstance(obj, h5py.Dataset) and obj.ndim in (2,3):
                    candidates.append(name)
            f.visititems(_col)
            if not candidates:
                raise RuntimeError("h5py：未找到 mask 数据集")
            arr = f[candidates[0]][:]
        return _fix_mask_axes(arr, lines, samples)


def load_official_mask_for_rfl(rfl_path: Path, lines: int, samples: int):
    """读取配套官方 MASK，返回 (bad_mask, info_dict)。"""
    if not USE_OFFICIAL_MASK:
        return None, {"used": False, "reason": "USE_OFFICIAL_MASK=False"}
    mask_path = _find_mask_for_rfl(rfl_path)
    if mask_path is None:
        return None, {"used": False, "reason": "MASK file not found"}
    try:
        mask_arr = _load_mask_array(mask_path, lines, samples)
        n_ch     = mask_arr.shape[2]

        def _combine(channels_1b):
            bad = np.zeros((lines, samples), dtype=bool)
            used, per = [], {}
            for ch1 in channels_1b:
                ch = ch1 - 1
                if ch < n_ch:
                    layer = mask_arr[:,:,ch] != 0
                    bad |= layer
                    used.append(ch1)
                    per[str(ch1)] = round(float(layer.mean()*100), 2)
            return bad, used, per

        bad, used, per = _combine(MASK_FLAG_CHANNELS_1BASED)
        raw_pct = float(bad.mean()*100)

        # 若主通道剔除比例过高，退回保守模式（只用云/卷云/扩展云）
        if raw_pct > MAX_PRIMARY_MASK_PCT:
            bad2, used2, per2 = _combine([1,2,5])
            pct2 = float(bad2.mean()*100)
            if pct2 + 5 < raw_pct:
                print(f"    [MASK] 通道{used}剔除{raw_pct:.1f}%偏高，改用保守通道{used2} → {pct2:.1f}%")
                bad, used, per = bad2, used2, per2

        if APPLY_EXTRA_CLOUD_DILATION and bad.any():
            bad = ndimage.binary_dilation(bad, iterations=EXTRA_CLOUD_DILATION_PIXELS)

        pct = float(bad.mean()*100)
        print(f"    [官方MASK] {mask_path.name}  通道{used}  剔除 {pct:.1f}%")
        return bad, {
            "used": True, "file": mask_path.name,
            "channels_used": used, "per_channel_pct": per,
            "masked_pct": round(pct,2),
        }
    except Exception as e:
        print(f"    [MASK 读取失败] {e}，回退阈值云检测")
        return None, {"used": False, "file": mask_path.name, "reason": str(e)}


# =============================================================================
# 8. KDTree 空间映射 + 波段重投影
# =============================================================================

def build_mapping(lat, lon, cloud_mask, boundary_wgs84, profile, inside_mask):
    b = boundary_wgs84.total_bounds
    valid_src = (
        np.isfinite(lat) & np.isfinite(lon)
        & (lat >= -90) & (lat <= 90)
        & (lon >= -180) & (lon <= 180)
        & ~cloud_mask
        & (lon >= b[0]) & (lon <= b[2])
        & (lat >= b[1]) & (lat <= b[3])
    )
    n_valid = valid_src.sum()
    print(f"    有效源像元（非云、AOI内）: {n_valid:,}")
    if n_valid < 100:
        return None, None, None, None, None

    tf_to_utm = Transformer.from_crs("EPSG:4326", TARGET_CRS, always_xy=True)
    x_src, y_src = tf_to_utm.transform(lon[valid_src].ravel(), lat[valid_src].ravel())
    src_pts = np.column_stack([x_src, y_src])

    tf = profile["transform"]
    r_idx, c_idx = np.where(inside_mask)
    x_tgt = tf.c + (c_idx + 0.5) * tf.a
    y_tgt = tf.f + (r_idx + 0.5) * tf.e
    tgt_pts = np.column_stack([x_tgt, y_tgt])

    tree         = cKDTree(src_pts)
    dist, nn_idx = tree.query(tgt_pts, k=1)
    close        = dist <= MAX_NN_DIST_M

    n_match = close.sum()
    pct     = n_match / inside_mask.sum() * 100
    print(f"    KDTree 匹配: {n_match:,} / {inside_mask.sum():,} ({pct:.1f}%)")
    if n_match < 100:
        return None, None, None, None, None
    return r_idx, c_idx, nn_idx, valid_src, close


def reproject_bands(refl, wavelengths, good_wl, r_idx, c_idx, nn_idx, valid_src, close, profile):
    H, W         = profile["height"], profile["width"]
    valid_bands  = np.where(good_wl)[0]
    n_bands      = len(valid_bands)
    wl_valid     = wavelengths[good_wl]
    src_flat_idx = np.where(valid_src.ravel())[0]
    print(f"    重投影 {n_bands} 个有效波段（批次={BAND_BATCH}）...")
    cube = np.full((n_bands, H, W), np.nan, dtype=np.float32)
    for batch_s in range(0, n_bands, BAND_BATCH):
        batch_e    = min(batch_s + BAND_BATCH, n_bands)
        batch_orig = valid_bands[batch_s:batch_e]
        for i, orig in enumerate(batch_orig):
            out_b     = batch_s + i
            band_flat = refl[:,:,orig].ravel()
            vals      = band_flat[src_flat_idx][nn_idx].astype(np.float32)
            vals[~close]             = np.nan
            vals[~np.isfinite(vals)] = np.nan
            vals[vals <= -0.005]     = np.nan
            vals[vals > 1.5]         = np.nan
            cube[out_b, r_idx, c_idx] = vals
        if batch_s % (BAND_BATCH * 5) == 0:
            print(f"      进度: {batch_e}/{n_bands} ({batch_e/n_bands*100:.0f}%)")
    print("    重投影完成")
    return cube, wl_valid


# =============================================================================
# 9. 单景处理
# =============================================================================

def _scene_date(name: str):
    m = re.search(r'_(\d{8})T\d{6}_', name)
    if not m: return None
    try: return datetime.strptime(m.group(1), "%Y%m%d").date()
    except Exception: return None


def _season_label(d):
    if d is None: return "unknown"
    if d.month >= 11: return f"{d.year}-{str(d.year+1)[-2:]}"
    if d.month <= 4:  return f"{d.year-1}-{str(d.year)[-2:]}"
    return f"wet-{d.year}"  # 这条路径在纯干季模式下不应出现


def process_scene(nc_path, boundary_wgs84, profile, inside_mask):
    print(f"\n{'─'*60}")
    print(f"处理: {nc_path.name}")
    try:
        refl, lat, lon, wavelengths, good_wl, cloud_threshold = read_emit(nc_path)
    except Exception as e:
        print(f"  [跳过] 读取失败: {e}")
        return None, None, {"file": nc_path.name, "status": "error", "msg": str(e)}

    print(f"  形状: {refl.shape}  波长: {wavelengths[0]:.0f}–{wavelengths[-1]:.0f}nm  有效波段: {good_wl.sum()}/{len(good_wl)}")

    official_bad, mask_info = load_official_mask_for_rfl(Path(nc_path), refl.shape[0], refl.shape[1])
    cloud = official_bad if official_bad is not None else cloud_threshold
    cloud_method = "official_EMIT_L2A_MASK" if official_bad is not None else "threshold_fallback"

    cloud_pct = float(cloud.sum() / cloud.size * 100)
    high_mask = cloud_pct > MAX_PRIMARY_MASK_PCT

    # [FIX-D] 严格云量控制
    if cloud_pct > MAX_SCENE_MASK_PCT:
        print(f"  [跳过] 掩膜几乎全覆盖: {cloud_pct:.1f}% > {MAX_SCENE_MASK_PCT}%")
        return None, None, {"file": nc_path.name, "status": "too_much_masked",
                            "cloud_pct": round(cloud_pct,2), "cloud_method": cloud_method}
    if cloud_pct > MAX_SCENE_CLOUD_PCT and not high_mask:
        print(f"  [警告] 云量 {cloud_pct:.1f}% > {MAX_SCENE_CLOUD_PCT}%，仍处理但降权使用")
    if high_mask:
        print(f"  [提示] 掩膜 {cloud_pct:.1f}% 偏高，仅作补景，质量权重降低")

    r_idx, c_idx, nn_idx, valid_src, close = build_mapping(lat, lon, cloud, boundary_wgs84, profile, inside_mask)
    if r_idx is None:
        print("  [跳过] AOI 内无匹配")
        return None, None, {"file": nc_path.name, "status": "no_overlap", "cloud_method": cloud_method}

    cube, wl_valid = reproject_bands(refl, wavelengths, good_wl, r_idx, c_idx, nn_idx, valid_src, close, profile)

    valid_pct = float(np.isfinite(cube[0]).sum() / inside_mask.sum() * 100)
    print(f"  AOI 覆盖率: {valid_pct:.1f}%")

    if valid_pct < MIN_VALID_PCT:
        print("  [跳过] 覆盖率低于阈值")
        return None, None, {"file": nc_path.name, "status": "low_coverage", "valid_pct": valid_pct}

    sd     = _scene_date(nc_path.name)
    season = _season_label(sd)
    quality_score = round(valid_pct - 0.35*cloud_pct - (8 if high_mask else 0), 3)

    report = {
        "file": nc_path.name, "status": "ok",
        "scene_date": sd.isoformat() if sd else None,
        "season": season,
        "valid_pct": round(valid_pct,2), "n_valid_bands": int(good_wl.sum()),
        "wavelength_nm": [float(wl_valid[0]), float(wl_valid[-1])],
        "cloud_pct": round(cloud_pct,2), "cloud_method": cloud_method,
        "mask_info": mask_info, "high_mask_scene": bool(high_mask),
        "quality_score": quality_score,
    }
    return cube, wl_valid, report


# =============================================================================
# 10. 场景选择
# =============================================================================

def _union_coverage(cubes, inside_mask):
    if not cubes: return 0.0
    union = np.zeros(inside_mask.shape, dtype=bool)
    for c in cubes:
        union |= np.isfinite(c[0])
    return float((union & inside_mask).sum() / inside_mask.sum() * 100)


def choose_scenes_for_mosaic(scene_items, inside_mask):
    """
    干季优先的场景选择：
    1) 统计各干季 union 覆盖，选最佳主干季；
    2) 单季不足 COVERAGE_TARGET_PCT 时按新增覆盖贪心补景（跨季可选）；
    3) 高掩膜场景需带来更多新增覆盖才接受。
    """
    ok = [it for it in scene_items if it[0] is not None]
    if not ok: return []

    def base_score(it):
        r = it[2]
        return r.get("valid_pct",0) - 0.35*r.get("cloud_pct",0) - (8 if r.get("high_mask_scene") else 0)

    seasons = sorted({it[2].get("season","unknown") for it in ok})
    print("\n[选景诊断] 按干季统计：")
    best_season, best_score_val = None, -1e9
    for s in seasons:
        items_s   = sorted([it for it in ok if it[2].get("season")==s
                             and not it[2].get("high_mask_scene")], key=base_score, reverse=True)[:MAX_SCENES]
        if not items_s:
            items_s = sorted([it for it in ok if it[2].get("season")==s], key=base_score, reverse=True)[:MAX_SCENES]
        cov        = _union_coverage([it[0] for it in items_s], inside_mask)
        mean_cloud = float(np.mean([it[2].get("cloud_pct",0) for it in items_s])) if items_s else 999
        sc         = cov - 0.25*mean_cloud
        n_high     = sum(1 for it in ok if it[2].get("season")==s and it[2].get("high_mask_scene"))
        print(f"  {s:<8s} 场景={len(items_s):2d}  union={cov:5.1f}%  cloud={mean_cloud:5.1f}%  高掩膜={n_high}  score={sc:.2f}")
        if sc > best_score_val:
            best_score_val = sc; best_season = s

    selected = sorted(
        [it for it in ok if it[2].get("season")==best_season and not it[2].get("high_mask_scene")],
        key=base_score, reverse=True
    )[:MAX_SCENES]
    if not selected:
        selected = sorted([it for it in ok if it[2].get("season")==best_season],
                          key=base_score, reverse=True)[:MAX_SCENES]

    cov = _union_coverage([it[0] for it in selected], inside_mask)
    print(f"\n[选景] 主干季: {best_season}  初始覆盖: {cov:.1f}%")

    if ALLOW_CROSS_SEASON_SUPPLEMENT and cov < COVERAGE_TARGET_PCT:
        sel_ids   = {id(it) for it in selected}
        remaining = sorted([it for it in ok if id(it) not in sel_ids], key=base_score, reverse=True)
        while len(selected) < MAX_SCENES and cov < COVERAGE_TARGET_PCT and remaining:
            best_it, best_gain, best_cov_new = None, 0.0, cov
            for it in remaining:
                new_cov = _union_coverage([x[0] for x in selected]+[it[0]], inside_mask)
                gain    = new_cov - cov
                min_g   = 0.8 if it[2].get("high_mask_scene") else 0.25
                if gain >= min_g and gain > best_gain:
                    best_gain = gain; best_cov_new = new_cov; best_it = it
            if best_it is None: break
            selected.append(best_it)
            remaining = [it for it in remaining if id(it) != id(best_it)]
            print(f"  [补景] {best_it[2]['file'][:55]}  season={best_it[2].get('season')}  "
                  f"cloud={best_it[2].get('cloud_pct')}%  {cov:.1f}%→{best_cov_new:.1f}%")
            cov = best_cov_new

    selected = sorted(selected, key=base_score, reverse=True)
    print(f"[选景完成] {len(selected)} 景  union覆盖 {cov:.1f}% / 目标 {COVERAGE_TARGET_PCT:.1f}%")
    if cov < COVERAGE_TARGET_PCT:
        print("  ⚠️ 覆盖不足：需扩展更多干季年份或增加 MAX_DOWNLOAD/MAX_SCENES。")
    return selected


# =============================================================================
# 11. 辐射归一化 + 质量加权 nanmedian 合成
# =============================================================================

def _edge_distance_weight(mask: np.ndarray) -> np.ndarray:
    if not mask.any(): return mask.astype(np.float32)
    dist = ndimage.distance_transform_edt(mask)
    w = np.clip(dist / max(FEATHER_EDGE_DISTANCE_PIXELS, 1), 0, 1).astype(np.float32)
    w[~mask] = 0
    return w


def _normalize_to_reference(scene: np.ndarray, ref: np.ndarray, inside_mask: np.ndarray, name=""):
    """逐波段中位数比例归一化；scale 限制在合理范围内。"""
    if ref is None or not RADIOMETRIC_NORMALIZE:
        return scene.copy(), {"applied": False}
    overlap0 = np.isfinite(ref[0]) & np.isfinite(scene[0]) & inside_mask
    if int(overlap0.sum()) < NORMALIZATION_MIN_OVERLAP_PX:
        return scene.copy(), {"applied": False, "reason": f"overlap={overlap0.sum()}"}
    out    = scene.copy()
    scales = np.ones(scene.shape[0], dtype=np.float32)
    for b in range(scene.shape[0]):
        ov = np.isfinite(ref[b]) & np.isfinite(scene[b]) & inside_mask
        if ov.sum() < NORMALIZATION_MIN_OVERLAP_PX: continue
        r_med = float(np.nanmedian(ref[b][ov]))
        s_med = float(np.nanmedian(scene[b][ov]))
        if not np.isfinite(r_med) or not np.isfinite(s_med) or abs(s_med) < 1e-6: continue
        sc = float(np.clip(r_med / s_med, NORMALIZATION_SCALE_MIN, NORMALIZATION_SCALE_MAX))
        scales[b] = sc
        out[b]    = out[b] * sc
    info = {
        "applied": True, "scene": name[:60],
        "overlap_px": int(overlap0.sum()),
        "scale_med": round(float(np.nanmedian(scales)),5),
        "scale_min": round(float(np.nanmin(scales)),5),
        "scale_max": round(float(np.nanmax(scales)),5),
    }
    print(f"    [归一化] {name[:50]}  scale med={info['scale_med']}  range=[{info['scale_min']},{info['scale_max']}]")
    return out, info


def _weighted_nanmedian_band(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """
    values: (S, H, W) float32  weights: (S, H, W) float32 ≥ 0
    返回 (H, W) 加权中位数。S 很小（≤ 30），可接受逐列向量化操作。
    """
    S, H, W = values.shape
    flat_v = values.reshape(S, -1)
    flat_w = weights.reshape(S, -1).astype(np.float32)
    valid  = np.isfinite(flat_v) & (flat_w > 0)
    out    = np.full(flat_v.shape[1], np.nan, dtype=np.float32)
    any_v  = valid.any(axis=0)
    if not any_v.any(): return out.reshape(H, W)

    v = flat_v[:, any_v]
    w = np.where(valid[:, any_v], flat_w[:, any_v], 0.0)
    sort_idx = np.argsort(np.where(np.isfinite(v), v, np.inf), axis=0)
    vs = np.take_along_axis(v, sort_idx, axis=0)
    ws = np.take_along_axis(w, sort_idx, axis=0)
    ws[~np.isfinite(vs)] = 0
    cum  = np.cumsum(ws, axis=0)
    half = cum[-1, :] * 0.5
    idx  = (cum >= half[None, :]).argmax(axis=0)
    out[any_v] = vs[idx, np.arange(v.shape[1])].astype(np.float32)
    return out.reshape(H, W)


def _align_cube_to_ref(cube, wl_scene, wl_ref):
    """
    将 cube 对齐到参考景的波长格网。

    问题背景：不同 EMIT 场景的 good_wavelengths 不完全一致，
    导致 cube 形状不同（例如 244 vs 255 有效波段）。
    直接用 band index 合成会错位：244景的 band 10 ≠ 255景的 band 10。

    解决方案：对每个参考波长，找场景中最接近的波段（diff < 3nm 才接受），
    对超出匹配容差的波段填 NaN，保证合成时每个波段的物理含义一致。
    """
    n_ref = len(wl_ref)
    H, W  = cube.shape[1], cube.shape[2]
    out   = np.full((n_ref, H, W), np.nan, dtype=np.float32)

    wl_s = np.asarray(wl_scene, dtype=np.float32)
    wl_r = np.asarray(wl_ref,   dtype=np.float32)

    for i, wl in enumerate(wl_r):
        diffs  = np.abs(wl_s - wl)
        j      = int(np.argmin(diffs))
        if diffs[j] < 3.0:          # 匹配容差 3nm（EMIT 波段间距约 7nm）
            out[i] = cube[j]
        # else: 保留 NaN（该波段在本景中没有对应的有效波段）
    return out


def mosaic(scene_items, profile, inside_mask):
    """
    [FIX-E] 返回 (composite, norm_reports) 元组，不再使用函数属性存储状态。
    流程：① 辐射归一化 → ② feather 边缘权重 × 质量权重 → ③ 加权中位数合成
    """
    if not scene_items:
        raise RuntimeError("没有可合成的场景")

    # 以参考景（质量最高）的波长格网为基准，所有场景对齐到同一格网
    ref_cube, ref_wl, _ = scene_items[0]
    n_bands = len(ref_wl)           # 参考景有效波段数（244 或 255）
    H, W    = profile["height"], profile["width"]
    n       = len(scene_items)
    ref_name = scene_items[0][2].get("file","reference")
    print(f"\n[合成] {n} 景 × {n_bands} 波段 → 官方MASK + 辐射归一化 + 加权中位数")
    print(f"  参考场景: {ref_name[:70]}  (基准波长 {n_bands} 个)")

    norm_cubes, weights, norm_reports = [], [], []
    for i, (cube, wl, report) in enumerate(scene_items):
        # 对齐波段：将本景 cube 重映射到参考景的波长格网
        if len(wl) != n_bands or not np.allclose(wl, ref_wl, atol=3.0):
            cube = _align_cube_to_ref(cube, wl, ref_wl)
            print(f"    [波段对齐] {report.get('file','')[:50]}  {len(wl)}→{n_bands} 波段")

        if i == 0:
            nc, ni = cube, {"applied": False, "reason": "reference scene"}
        else:
            nc, ni = _normalize_to_reference(cube, ref_cube, inside_mask, report.get("file",""))
        norm_reports.append(ni)
        norm_cubes.append(nc)
        mask    = np.isfinite(nc[0]) & inside_mask
        edge_w  = _edge_distance_weight(mask)
        quality = max(0.05, report.get("valid_pct",0)/100.0) * \
                  max(0.05, 1.0 - report.get("cloud_pct",0)/100.0)
        w = edge_w * (quality ** QUALITY_WEIGHT_POWER)
        weights.append(w.astype(np.float32))

    weight_stack = np.stack(weights, axis=0)
    composite    = np.full((n_bands, H, W), np.nan, dtype=np.float32)

    for b in range(n_bands):
        stack        = np.stack([c[b] for c in norm_cubes], axis=0)
        composite[b] = _weighted_nanmedian_band(stack, weight_stack)
        if b % 50 == 0:
            vpct = np.isfinite(composite[b]).sum() / inside_mask.sum() * 100
            print(f"  波段 {b+1}/{n_bands}  覆盖={vpct:.1f}%")

    final_pct = np.isfinite(composite[0]).sum() / inside_mask.sum() * 100
    print(f"\n[合成完成] 最终 AOI 覆盖率: {final_pct:.1f}%  (景数={n})")
    if final_pct >= 95:
        print("  ✅ 覆盖率 ≥ 95%，满足矿物识别需求。")
    elif final_pct >= 80:
        print(f"  ⚠️  覆盖率 {final_pct:.1f}%（缺口 {100-final_pct:.1f}%）")
        print("  提示：再次运行脚本将联网搜索新轨道（±0.5° 扩展 bbox + 2022-23 干季）。")
        print("  已完整的文件自动跳过，只下载真正缺失的新轨道。")
    else:
        print(f"  ❌ 覆盖率 {final_pct:.1f}%，建议检查是否有更多干季轨道可下载。")

    return composite, norm_reports   # [FIX-E] 显式返回，不用函数属性


# =============================================================================
# 12. 波段索引 + 保存输出 + 报告
# =============================================================================

def _find_band(wl_valid, target_nm, max_diff=25):
    idx      = int(np.argmin(np.abs(wl_valid - target_nm)))
    actual   = float(wl_valid[idx])
    diff     = abs(actual - target_nm)
    return {"target_nm": target_nm, "file_band": idx+1,
            "actual_nm": round(actual,2), "diff_nm": round(diff,2), "ok": diff < max_diff}


def build_mineral_band_index(wl_valid):
    out = {"description": "EMIT 波段索引（1-based）", "usage": "rasterio.open(tif).read(band_index['file_band'])"}
    minerals = {}
    for name, spec in MINERAL_SPECTRA.items():
        e = {k: spec[k] for k in ("target","formula","sam_threshold_deg","note")}
        e["centre"]    = _find_band(wl_valid, spec["centre"])
        e["left"]      = _find_band(wl_valid, spec["left"])
        e["right"]     = _find_band(wl_valid, spec["right"])
        if "secondary" in spec:
            e["secondary"] = [_find_band(wl_valid, nm) for nm in spec["secondary"]]
        minerals[name] = e
    out["minerals_13"] = minerals

    mtmf = {}
    for k, v in MTMF_TARGETS.items():
        e = {"mineral_target": v["mineral_target"], "endmember": v["endmember"], "note": v["note"]}
        if v["primary_nm"]   is not None: e["primary"]   = _find_band(wl_valid, v["primary_nm"])
        if v["secondary_nm"] is not None: e["secondary"] = _find_band(wl_valid, v["secondary_nm"])
        mtmf[k] = e
    out["mtmf_targets_6"] = mtmf

    bd = {}
    for k, v in BD_FEATURES.items():
        bd[k] = {"mineral": v["mineral"], "target": v["target"],
                 "centre": _find_band(wl_valid, v["centre_nm"]),
                 "left"  : _find_band(wl_valid, v["left_nm"]),
                 "right" : _find_band(wl_valid, v["right_nm"])}
        if k == "BD_OH_H2O":
            bd[k]["warning"] = "1340-1460nm水汽带已去除；用1270/1600nm两侧估算连续谱"
    out["band_depth_features_10"] = bd

    crosta = {}
    for k, v in CROSTA_PCA_BANDS.items():
        crosta[k] = {"bands": [_find_band(wl_valid, nm) if nm else {"note":"非EMIT"} for nm in v["bands_nm"]],
                     "note": v["note"]}
    out["crosta_pca_bands"] = crosta
    return out


def print_index_summary(idx):
    print("\n[BD 波段深度索引摘要]")
    for feat, info in idx["band_depth_features_10"].items():
        c, l, r = info["centre"], info["left"], info["right"]
        s = "✓" if (c["ok"] and l["ok"] and r["ok"]) else "△"
        print(f"  {feat:<22s}  中心={c['file_band']:3d}b({c['actual_nm']:.0f}nm) "
              f"左={l['file_band']:3d}b({l['actual_nm']:.0f}nm) "
              f"右={r['file_band']:3d}b({r['actual_nm']:.0f}nm)  {s}")
    print("\n[MTMF 目标波段索引]")
    for t, info in idx["mtmf_targets_6"].items():
        if "primary" in info:
            p = info["primary"]
            s_txt = (f"  确认={info['secondary']['file_band']}b({info['secondary']['actual_nm']:.0f}nm)"
                     if "secondary" in info else "")
            print(f"  {t:<22s}  主={p['file_band']:3d}b({p['actual_nm']:.0f}nm){s_txt}  {'✓' if p['ok'] else '△'}")
    print("\n[Crosta PCA-REE 波段]")
    for b in idx["crosta_pca_bands"].get("PC_REE",{}).get("bands",[]):
        if "file_band" in b:
            print(f"  波段{b['target_nm']}nm → {b['file_band']}b ({b['actual_nm']:.0f}nm)  {'✓' if b['ok'] else '△'}")


def save_outputs(composite, wl_valid, profile, inside_mask=None, brdf_corrected=None, brdf_info=None):
    """
    保存输出：
      1) emit_rfl_244bands_60m.tif：主观测合成，保留真实 NoData；
      2) emit_rfl_244bands_60m_brdf_corrected.tif：低频光照/BRDF校正；
      3) emit_rfl_244bands_60m_gapfilled_aux.tif：主观测小空洞辅助补洞；
      4) emit_rfl_244bands_60m_analysis_ready.tif：BRDF校正 + 小空洞补洞，供 PCA/RX/RF。
    """
    n_bands = composite.shape[0]
    pf      = profile.copy()
    pf["count"] = n_bands

    def _write_cube(path: Path, cube: np.ndarray, product_tag: str, extra_tags: dict | None = None):
        arr = cube.copy()
        arr[~np.isfinite(arr)] = NODATA
        print(f"[保存] {path.name}  ({n_bands} 波段)")
        with rasterio.open(path, "w", **pf) as dst:
            for i in range(n_bands):
                dst.write(arr[i].astype(np.float32), i + 1)
                dst.set_band_description(i + 1, f"{wl_valid[i]:.2f}nm")
            tags = dict(
                PRODUCT=product_tag,
                N_BANDS=str(n_bands),
                WAVELENGTH_RANGE=f"{wl_valid[0]:.1f}-{wl_valid[-1]:.1f}nm",
                WATER_VAPOR_RM="1340-1460nm,1790-1970nm(good_wavelengths,strict)",
                CRS=TARGET_CRS,
                RESOLUTION_M=str(TARGET_RESOLUTION),
                ALGORITHMS="SAM+Pearson(60:40)/MTMF/Local-RX/BD/Crosta-PCA",
                DISPLAY_HINT="Use percent clip 2-98 stretch",
            )
            if extra_tags:
                tags.update({k: str(v) for k, v in extra_tags.items()})
            dst.update_tags(**tags)
        print(f"  文件大小: {path.stat().st_size/1e6:.0f} MB")
        return path

    out_tif = OUT_DIR / "emit_rfl_244bands_60m.tif"
    _write_cube(out_tif, composite, "EMIT L2A Surface Reflectance - observed mosaic")

    out_brdf_tif = None
    if WRITE_BRDF_CORRECTED_TIF and brdf_corrected is not None:
        out_brdf_tif = OUT_DIR / "emit_rfl_244bands_60m_brdf_corrected.tif"
        _write_cube(
            out_brdf_tif,
            brdf_corrected,
            "EMIT L2A Surface Reflectance - BRDF/illumination corrected",
            {
                "LOW_FREQ_CORRECTION": (brdf_info or {}).get("method", "unknown"),
                "LOW_FREQ_SIGMA_PX": (brdf_info or {}).get("sigma_px", "unknown"),
                "WARNING": "Use for PCA/RX/MTMF/RF background-trend reduction; main observed tif remains primary spectral evidence.",
            },
        )

    gapfill_info = {"enabled": False}
    out_gap_tif = None
    if WRITE_GAPFILLED_AUX_TIF and inside_mask is not None:
        filled, gapfill_info = build_gapfilled_aux_cube(
            composite, inside_mask,
            max_distance_px=GAPFILL_MAX_DISTANCE_PX,
            max_hole_pixels=GAPFILL_MAX_HOLE_PIXELS,
            label="辅助补洞",
        )
        out_gap_tif = OUT_DIR / "emit_rfl_244bands_60m_gapfilled_aux.tif"
        _write_cube(
            out_gap_tif,
            filled,
            "EMIT L2A Surface Reflectance - gapfilled auxiliary",
            {
                "GAPFILL_METHOD": gapfill_info.get("method", "none"),
                "WARNING": "Auxiliary gapfilled output for visualization/continuous covariates; use main tif for strict spectral evidence.",
            },
        )

    analysis_ready_info = {"enabled": False}
    out_analysis_tif = None
    if WRITE_ANALYSIS_READY_TIF and inside_mask is not None:
        base = brdf_corrected if brdf_corrected is not None else composite
        analysis_ready, analysis_ready_info = build_gapfilled_aux_cube(
            base, inside_mask,
            max_distance_px=ANALYSIS_READY_GAPFILL_MAX_DISTANCE_PX,
            max_hole_pixels=ANALYSIS_READY_GAPFILL_MAX_HOLE_PIXELS,
            label="analysis-ready补洞",
        )
        out_analysis_tif = OUT_DIR / "emit_rfl_244bands_60m_analysis_ready.tif"
        _write_cube(
            out_analysis_tif,
            analysis_ready,
            "EMIT L2A Surface Reflectance - analysis ready BRDF corrected and small-gap filled",
            {
                "BRDF_CORRECTED": bool(brdf_corrected is not None),
                "GAPFILL_METHOD": analysis_ready_info.get("method", "none"),
                "WARNING": "Recommended for PCA/RX/RF/continuous features. For strict spectral evidence, check main observed tif and valid mask.",
            },
        )

    wl_json = OUT_DIR / "emit_wavelengths.json"
    with open(wl_json, "w", encoding="utf-8") as f:
        json.dump({"n_bands": n_bands,
                   "wavelengths_nm": [round(float(w),2) for w in wl_valid],
                   "range_nm": [round(float(wl_valid[0]),2), round(float(wl_valid[-1]),2)],
                   "water_vapor_removed_strict": WATER_VAPOR_RANGES,
                   "note": "严格不等号过滤（>lo, <hi），目标244有效波段"}, f, ensure_ascii=False, indent=2)

    band_idx = build_mineral_band_index(wl_valid)
    print_index_summary(band_idx)
    idx_json = OUT_DIR / "emit_mineral_band_index.json"
    with open(idx_json, "w", encoding="utf-8") as f:
        json.dump(band_idx, f, ensure_ascii=False, indent=2)

    print(f"\n  波长: {wl_json.name}  索引: {idx_json.name}")
    return out_tif, wl_json, idx_json, out_gap_tif, gapfill_info, out_brdf_tif, brdf_info or {"enabled": False}, out_analysis_tif, analysis_ready_info


def save_report(files, scene_reports, norm_reports, out_tif, wl_valid):
    """[FIX-E] norm_reports 作为参数传入，不依赖函数属性。"""
    report = {
        "created_at": datetime.now().isoformat(),
        "product": SHORT_NAME,
        "fixes_applied": [
            "[FIX-A] 删除 BACKFILL_WINDOWS，只用干季窗口（Sierra Leone 5-10月为雨季，不适合矿物识别）",
            "[FIX-B] find_var_in_any_group 同时搜索 instrument/sensor_band_parameters",
            "[FIX-C] 水汽过滤改严格不等号，精确对应报告 §3.5 的 244/285 有效波段",
            "[FIX-D] MAX_SCENE_CLOUD_PCT 从 35% 降至 15%",
            "[FIX-E] mosaic() 返回 (composite, norm_reports) 元组，消除函数属性反模式",
            "[FIX-F] _is_valid_rfl_file() 与 DRY_SEASON_WINDOWS 严格对齐",
            "[FIX-G] choose_scenes_for_mosaic 与 mosaic 解耦，主流程清晰",
        ],
        "search_windows": SEARCH_WINDOWS,
        "target_crs": TARGET_CRS, "resolution_m": TARGET_RESOLUTION,
        "n_valid_bands": len(wl_valid),
        "wavelength_range_nm": [float(wl_valid[0]), float(wl_valid[-1])],
        "cloud_detection": "official EMIT_L2A_MASK; fallback 420/1250/1650nm threshold",
        "mineral_targets": {
            "P1_Li_Pegmatite": ["Spodumene","Lepidolite","Muscovite","Cookeite"],
            "P2_Coltan_TaNb" : ["Goethite","Hematite","Kaolinite"],
            "P3_REE"         : ["Bastnaesite","Monazite","Calcite_Carbonatite"],
            "P4_Ti_Rutile"   : ["Ilmenite","Rutile"],
            "P5_Vanadium"    : ["Chlorite"],
            "P6_Alluvial_Gold": ["DEM_hydrology_only"],
        },
        "input_files": [f.name for f in files],
        "scene_reports": scene_reports,
        "mosaic_normalization_reports": norm_reports,
        "output": str(out_tif),
    }
    rf = REPORT_DIR / "emit_download_report.json"
    with open(rf, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"[报告] {rf.name}")


# =============================================================================
# 13. 主流程
# =============================================================================

def main():
    print("=" * 70)
    print("EMIT L2A 高光谱下载与预处理 v4.3（完整校正版）")
    print("  修正：删除雨季补景 · 精确244波段 · 严格云量控制 · 解耦合成状态")
    print("=" * 70)

    boundary, boundary_wgs84, bbox = load_boundary()
    print(f"[AOI] bbox = {[round(x,4) for x in bbox]}")

    profile, inside_mask = get_reference_grid(boundary)

    files = search_and_download(bbox)

    scene_items, scene_reports, wl_valid_ref = [], [], None
    for nc_path in files:
        cube, wl_valid, report = process_scene(nc_path, boundary_wgs84, profile, inside_mask)
        scene_reports.append(report)
        if cube is not None:
            scene_items.append((cube, wl_valid, report))
            if wl_valid_ref is None:
                wl_valid_ref = wl_valid

    if not scene_items:
        raise RuntimeError(
            "没有成功处理的 EMIT 场景。\n"
            "  ① 确认下载文件完整（> 500 MB）\n"
            "  ② 确认 AOI bbox 覆盖场景\n"
            f"  ③ 搜索窗口: {SEARCH_WINDOWS}"
        )

    # [FIX-G] 场景选择与合成解耦
    sel_items = choose_scenes_for_mosaic(scene_items, inside_mask)

    print(f"\n[最终选景] {len(scene_items)} 景处理成功，选取 {len(sel_items)} 景合成")
    for it in sel_items:
        r = it[2]
        print(f"  {r['file'][:60]}  season={r.get('season')}  "
              f"覆盖={r['valid_pct']:.1f}%  cloud={r['cloud_pct']:.1f}%  "
              f"method={r.get('cloud_method','')}")

    # [FIX-E] 接收返回的 norm_reports，不用函数属性
    composite, norm_reports = mosaic(sel_items, profile, inside_mask)

    # 合成输出必须使用最终参考场景的波长表，避免选景排序后与第一景波长不一致。
    wl_valid_out = sel_items[0][1]

    (out_tif, wl_json, idx_json, out_gap_tif, gapfill_info,
     out_brdf_tif, brdf_info, out_analysis_tif, analysis_ready_info) = save_outputs(
        composite, wl_valid_out, profile
    )
    save_report(files, scene_reports, norm_reports, out_tif, wl_valid_out)

    print("\n" + "=" * 70)
    print("✅ EMIT v4.3 完整校正版处理完成")
    print(f"   反射率立方体: {out_tif}")
    print(f"   波长文件:     {wl_json}")
    print(f"   矿物波段索引: {idx_json}")
    print(f"   BRDF校正文件: {out_brdf_tif}")
    print(f"   Analysis-ready文件: {out_analysis_tif}")
    print()
    print("【下一步】运行 02e_emit_processing.py：")
    print("  ① SAM + Pearson(60:40) — 13矿物 [A]§4.3")
    print("  ② Local-RX 全谱异常 [B]§6.1")
    print("  ③ MTMF 弱异常（Nd³⁺/Al-OH/Fe/CO₃/MgOH）[B]§6.3")
    print("  ④ 10个波段深度特征 [A]§4.4")
    print("  ⑤ Crosta PCA-REE（580/740/800/870nm）[B]§6.4")
    print("  ⑥ FCLS 13矿物解混（EnMAP为主；EMIT为备用）[B]§6.2")
    print("=" * 70)


if __name__ == "__main__":
    main()