# -*- coding: utf-8 -*-
"""
4.4Ta_targets.py  —  P2 Coltan/Ta-Nb 靶区提取、置信度分级、排序、导出

功能：
1. 读 4.3 产出 favorability，P95 候选阈值 → 连通域 → 最小面积过滤（0.1 km²）
2. 贴河剔除：靶区 buffer 内 <500m 河网 → outright 剔除（不是降权）
3. 置信度分级：组内相对百分位（within-target relative percentile），禁用全局 P95
4. 排序，导出 Shapefile + KMZ + CSV（含 GPS 边界、异常类型、矿种、面积、跟进建议）

注意：
- ⚠️ 置信度分级用【组内相对百分位】：全局 P95 所有靶都满足，无区分度（Li 教训）。
- ⚠️ CRS 硬校验必须在任何面积/几何计算前执行（dem_clip CRS bug：面积全返 ~0 km²）。
- 贴河剔除是 outright 排除，不降权（河谷红土假阳性是真实危害）。
- 输出几何在 EPSG:32629 算面积，导出 KMZ/SHP 再转 WGS84。
- ArcGIS 文件锁；成果 shp/kmz 不进 git。
"""

from pathlib import Path
import numpy as np
import rasterio
from rasterio import features
import geopandas as gpd
from shapely.geometry import shape
# from skimage.measure import label, regionprops   # 连通域


# =========================================================
# 1. 项目路径
# =========================================================

PROJECT_ROOT = Path(r"D:\mineral exploration")
PROC = PROJECT_ROOT / "03_processed_data"
GOLD_HYDRO = PROJECT_ROOT / "01_data" / "processed" / "gold" / "01_hydrology"
RESULTS = PROJECT_ROOT / "05_results"
OUT_VEC = RESULTS / "rasters"
OUT_TAB = RESULTS / "tables"
for d in (OUT_VEC, OUT_TAB):
    d.mkdir(parents=True, exist_ok=True)

FAVORABILITY = PROC / "model_outputs" / "ta_coltan_favorability.tif"
CONVERGENCE = PROC / "model_outputs" / "ta_coltan_convergence_count.tif"
STREAM_NET = GOLD_HYDRO / "hydro_stream_network.tif"     # 0/1，1=谷线

OUT_SHP = OUT_VEC / "ta_coltan_targets.shp"
OUT_KMZ = OUT_VEC / "ta_coltan_targets.kmz"
OUT_CSV = OUT_TAB / "ta_coltan_targets.csv"


# =========================================================
# 2. 可调参数
# =========================================================

CANDIDATE_PCTL = 95          # favorability ≥ P95 为候选像元。范围 90–97
MIN_AREA_KM2 = 0.1           # 最小靶区面积，过滤碎斑。范围 0.05–0.25
TARGET_RES_M = 10
PIXEL_AREA_KM2 = (TARGET_RES_M ** 2) / 1e6   # 10m → 0.0001 km²/px

# 贴河剔除
STREAM_BUFFER_M = 500        # 靶区距河网<此值 → 剔除。铁律：outright 剔除
STREAM_EXCLUDE_MODE = "outright"   # 仅此模式；不提供 downgrade

# 置信度分级（组内相对百分位；对【入选靶区】的得分分布做相对划分）
CONF_HIGH_PCTL = 66          # 组内 favorability 均值 ≥ 此百分位 → High
CONF_MED_PCTL = 33           # ≥此 → Medium，否则 Low
# 收敛组数加成：conv≥3 升一档，conv==2 维持（与 ≥2 门槛呼应）
CONF_USE_CONVERGENCE = True

CRS_EXPECTED = "EPSG:32629"
MINERAL = "Coltan / Ta-Nb"


# =========================================================
# 3. 工具函数
# =========================================================

def validate_crs(path: Path):
    """CRS 硬校验，必须在面积计算前（dem_clip CRS bug 教训）。"""
    with rasterio.open(path) as src:
        assert src.crs is not None and src.crs.to_string() == CRS_EXPECTED, \
            f"CRS 不符: {path.name}={src.crs}, 期望 {CRS_EXPECTED}"


def extract_candidates(fav_path: Path):
    """favorability ≥ P95 → 二值候选。返回 (binary, transform, crs, fav_arr)。"""
    # TODO: 读 fav；thr=nanpercentile(fav, CANDIDATE_PCTL)；binary = fav>=thr
    pass


def polygonize(binary, transform, crs):
    """连通域 → 多边形 GeoDataFrame（EPSG:32629）。"""
    # TODO: rasterio.features.shapes(binary, transform) → shapely → GeoDataFrame(crs=32629)
    pass


def filter_min_area(gdf):
    """按 MIN_AREA_KM2 过滤（在 32629 下算面积）。"""
    # TODO: gdf["area_km2"] = gdf.area / 1e6；return gdf[gdf.area_km2 >= MIN_AREA_KM2]
    pass


def exclude_near_stream(gdf, stream_path: Path):
    """贴河剔除：与河网<STREAM_BUFFER_M 的靶区 outright 剔除。"""
    # TODO: 读 stream_net → 矢量化为河网线/点（1 的像元）→ 在 32629 下 buffer 不需要，
    #   直接计算每个靶 polygon 到河网的最近距离；< STREAM_BUFFER_M → 剔除
    # TODO: 或：对 stream 做 STREAM_BUFFER_M 缓冲掩膜，与靶相交即剔除
    pass


def zonal_stats(gdf, fav_path: Path, conv_path: Path):
    """每个靶统计 favorability 均值/最大、收敛组数众数等，写入属性。"""
    # TODO: rasterstats 或手动 mask；写 fav_mean, fav_max, conv_mode
    pass


def classify_confidence(gdf):
    """置信度分级 —— 组内相对百分位（禁用全局 P95）。
    对【已入选靶区】的 fav_mean 分布取 P33/P66 划 Low/Med/High；
    若 CONF_USE_CONVERGENCE：conv≥3 升一档。
    """
    # TODO: p33,p66 = percentile(gdf.fav_mean, [33,66])
    # TODO: 基础分级 → 再按 conv 调整 → gdf["confidence"]
    pass


def rank_and_label(gdf):
    """排序 + 生成交付属性（Zone ID / 矿种 / 异常类型 / 跟进建议）。"""
    # TODO: 按 (confidence, fav_mean) 降序；Zone ID = T-Ta-01...
    # TODO: anomaly_type = "Local-RX Fe 异常 + Al-OH 共生 + 构造控制"（按实际激活道动态生成）
    # TODO: mineral = MINERAL；follow_up = "沟谷外围 stream sediment 采样 + Ta-Nb 重砂"
    pass


def export(gdf):
    """导出 SHP（WGS84）+ KMZ + CSV。"""
    # TODO: gdf_wgs = gdf.to_crs(4326)
    # TODO: gdf_wgs.to_file(OUT_SHP)；simplekml 导出 KMZ；属性表 → OUT_CSV
    # TODO: 写前提醒 ArcGIS 移除图层（铁律4）
    pass


# =========================================================
# 4. 主流程
# =========================================================

def main():
    # CRS 硬校验（面积计算前）
    for p in (FAVORABILITY, STREAM_NET):
        validate_crs(p)

    # 1) 候选 → 多边形 → 面积过滤
    # TODO: binary, transform, crs, fav = extract_candidates(FAVORABILITY)
    # TODO: gdf = polygonize(binary, transform, crs)
    # TODO: gdf = filter_min_area(gdf)

    # 2) 贴河剔除（outright）
    # TODO: gdf = exclude_near_stream(gdf, STREAM_NET)
    assert STREAM_EXCLUDE_MODE == "outright", "贴河必须 outright 剔除，不降权"

    # 3) 分区统计 → 置信度（组内相对百分位）→ 排序
    # TODO: gdf = zonal_stats(gdf, FAVORABILITY, CONVERGENCE)
    # TODO: gdf = classify_confidence(gdf)
    # TODO: gdf = rank_and_label(gdf)

    # 4) 导出
    # TODO: export(gdf)
    print(f"[4.4Ta] Coltan 靶区 → {OUT_SHP} / {OUT_KMZ} / {OUT_CSV}")


if __name__ == "__main__":
    main()
