# -*- coding: utf-8 -*-
"""
3.5Li_dem_lineaments.py —— DEM 地形线性构造（Li 主力间接证据，方案B·汇流法校正版）

校正要点（相比 TPI 版）
  河谷线 = 复用金矿流程现成河网 hydro_stream_network.tif（0/1，连续谷网）
  山脊线 = hydro_filled_dem.tif 平滑后取局部高点带 → 骨架化（纯 scipy，无 pysheds）
  → 各自 Hough 提直线段（平直=构造控制）→ 并集 → 密度 + 距离
  所有输入统一重采样对齐到 S2 10m 基准（与 3.4 一致）

为何这样：谷线/脊线是“汇流/分水”定义的连续线网，比 TPI 面状斑块正确得多。

输入
  01_data/processed/gold/01_hydrology/hydro_stream_network.tif   0/1 河网（谷线）
  01_data/processed/gold/01_hydrology/hydro_filled_dem.tif       填洼DEM（算脊线）
  01_data/processed/sentinel2/mosaic/s2_dry_median_10m*.tif      网格基准
输出  03_processed_data/dem/
  dem_lineament_density.tif · dem_dist_to_lineament.tif
  dem_lineaments_binary.tif (QC) · dem_lineaments.gpkg (type=valley/ridge)
  dem_lineament_manifest.json

运行
  conda run -n sierraleone python "D:/mineral exploration/02_scripts/3.5Li_dem_lineaments.py"
"""

from pathlib import Path
import json
import warnings
import numpy as np
import rasterio
from rasterio.transform import xy as rio_xy
from rasterio.features import rasterize
from rasterio.warp import reproject
from rasterio.enums import Resampling
from scipy.ndimage import (uniform_filter, distance_transform_edt,
                           gaussian_filter, minimum_filter)
from skimage.transform import probabilistic_hough_line
from skimage.morphology import skeletonize, remove_small_objects
import geopandas as gpd
from shapely.geometry import LineString

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ═══════════════════════════════════════════════════════════════════════════
# 0. 路径
# ═══════════════════════════════════════════════════════════════════════════
ROOT       = Path("D:/mineral exploration")
HYDRO_DIR  = ROOT / "01_data/processed/gold/01_hydrology"
STREAM_TIF = HYDRO_DIR / "hydro_stream_network.tif"      # 0/1 河网（谷线）
FILLED_TIF = HYDRO_DIR / "hydro_filled_dem.tif"          # 填洼DEM（算脊线）
S2_MOSAIC  = ROOT / "01_data/processed/sentinel2/mosaic"
OUT_DIR    = ROOT / "03_processed_data/dem"
QC_DIR     = ROOT / "04_reports/li"
NODATA     = -9999.0

# ═══════════════════════════════════════════════════════════════════════════
# 可调参数（默认 | 建议范围 | 作用）
# ═══════════════════════════════════════════════════════════════════════════
RIDGE_SMOOTH_SIGMA = 3      # 2–6     脊线提取前 DEM 平滑；大=更主干的脊
RIDGE_WIN_M        = 600    # 300–1200 局部高点判定邻域(米)；大=更稀疏的主脊
RIDGE_MIN_PX       = 50     # 20–200  去除小于此像元数的脊碎块
HOUGH_MIN_LEN_M    = 800    # 500–2000 最小线段长(米)；大=只留长构造线性体
HOUGH_LINE_GAP_PX  = 5      # 2–10    桥接最大间隙(像元)
HOUGH_THRESHOLD    = 12     # 5–30    Hough 累加阈值；高=更少更显著
DENSITY_RADIUS_M   = 1000   # 500–2000 线密度统计半径(米)


# ═══════════════════════════════════════════════════════════════════════════
# 1. 基准网格 + 对齐读取
# ═══════════════════════════════════════════════════════════════════════════
def ref_grid():
    hits = sorted(S2_MOSAIC.glob("s2_dry_median_10m*.tif"))
    if not hits:
        raise FileNotFoundError("未找到 S2 10m mosaic 作基准网格")
    with rasterio.open(hits[0]) as ds:
        return ds.profile.copy(), ds.transform, ds.crs, ds.width, ds.height


def read_aligned(path, tr, crs, W, H, resampling):
    """把任意栅格重采样对齐到基准网格。"""
    dst = np.full((H, W), np.nan, np.float32)
    with rasterio.open(path) as ds:
        reproject(source=rasterio.band(ds, 1), destination=dst,
                  src_transform=ds.transform, src_crs=ds.crs,
                  dst_transform=tr, dst_crs=crs,
                  src_nodata=ds.nodata, dst_nodata=np.nan, resampling=resampling)
    return dst


# ═══════════════════════════════════════════════════════════════════════════
# 2. 山脊线：纯 scipy（平滑 DEM 的局部高点带 → 骨架），无 pysheds 依赖
# ═══════════════════════════════════════════════════════════════════════════
def ridge_network(tr, crs, W, H):
    """脊线 = 分水线 = 平滑地形的局部高点带。
    做法：DEM 平滑 → 邻域最大值(用 -DEM 的 minimum_filter)→ 取“接近局部最高”的像元
    → 去碎块 → 骨架化成单像元脊线。纯 scipy/skimage，避开 pysheds/numba 冲突。"""
    dem = read_aligned(FILLED_TIF, tr, crs, W, H, Resampling.bilinear)
    m = np.isfinite(dem)
    fill = dem.copy(); fill[~m] = np.nanmin(dem)
    sm = gaussian_filter(fill, RIDGE_SMOOTH_SIGMA)
    win = max(3, int(round(RIDGE_WIN_M / abs(tr.a))))
    local_max = -minimum_filter(-sm, size=win)              # 邻域最大值
    # 脊：像元高程“接近”其邻域最大值（在容差内即视为分水脊带）
    tol = 0.05 * (np.nanpercentile(sm[m], 98) - np.nanpercentile(sm[m], 2))
    ridge = m & (sm >= local_max - tol)
    ridge = remove_small_objects(ridge, RIDGE_MIN_PX)
    ridge = skeletonize(ridge)                              # 细化成单像元线
    print(f"[脊线] 局部高点法(win={win}px, tol={tol:.2f}m)  脊像元={int(ridge.sum()):,}")
    return ridge


# ═══════════════════════════════════════════════════════════════════════════
# 3. Hough 提直线段
# ═══════════════════════════════════════════════════════════════════════════
def lines_from_binary(binary, tr, min_len_px, tag):
    segs = probabilistic_hough_line(binary.astype(bool), threshold=HOUGH_THRESHOLD,
                                    line_length=min_len_px, line_gap=HOUGH_LINE_GAP_PX)
    out = []
    for (c0, r0), (c1, r1) in segs:
        x0, y0 = rio_xy(tr, r0, c0); x1, y1 = rio_xy(tr, r1, c1)
        out.append((LineString([(x0, y0), (x1, y1)]), tag))
    return out


# ═══════════════════════════════════════════════════════════════════════════
# 主流程
# ═══════════════════════════════════════════════════════════════════════════
def main():
    print("="*72); print("3.5  DEM 地形线性构造（河谷+山脊·汇流法）"); print("="*72)
    OUT_DIR.mkdir(parents=True, exist_ok=True); QC_DIR.mkdir(parents=True, exist_ok=True)

    profile, tr, crs, W, H = ref_grid()
    px = abs(tr.a)
    print(f"[grid] 基准 10m  {W}x{H}  CRS={crs}")
    min_len_px = max(5, int(round(HOUGH_MIN_LEN_M/px)))
    print(f"[Hough] 最小线段 {min_len_px} 像元 ({HOUGH_MIN_LEN_M}m)")

    # ── 河谷线：复用现成 0/1 河网 ────────────────────────────────────────
    valley = read_aligned(STREAM_TIF, tr, crs, W, H, Resampling.nearest)
    valley_bin = np.isfinite(valley) & (valley > 0.5)
    print(f"[谷线] 复用河网 hydro_stream_network  谷像元={int(valley_bin.sum()):,}")

    # ── 山脊线：反转地形汇流 ─────────────────────────────────────────────
    ridge_bin = ridge_network(tr, crs, W, H)

    # ── Hough 各自提直线段 ───────────────────────────────────────────────
    print("\n[提取线性构造]")
    valley_lines = lines_from_binary(valley_bin, tr, min_len_px, "valley")
    print(f"  河谷线段 = {len(valley_lines):,}")
    ridge_lines  = lines_from_binary(ridge_bin,  tr, min_len_px, "ridge")
    print(f"  山脊线段 = {len(ridge_lines):,}")
    all_lines = valley_lines + ridge_lines
    if not all_lines:
        raise RuntimeError("未提取到线性构造，请放宽参数。")

    # ── 矢量（含 type）─────────────────────────────────────────────────
    gdf = gpd.GeoDataFrame({"type": [t for _, t in all_lines]},
                           geometry=[g for g, _ in all_lines], crs=crs)
    gpkg = OUT_DIR / "dem_lineaments.gpkg"
    gdf.to_file(gpkg, driver="GPKG")
    print(f"\n[矢量] -> {gpkg.name}  (总 {len(all_lines):,} 段)")

    # ── 栅格化 → 密度 + 距离 ─────────────────────────────────────────────
    binary = rasterize([(g, 1) for g, _ in all_lines], out_shape=(H, W),
                       transform=tr, fill=0, dtype="uint8", all_touched=True).astype(np.float32)
    win = max(3, int(round(2*DENSITY_RADIUS_M/px)))
    density = (uniform_filter(binary, size=win) * (1000.0/px)).astype(np.float32)
    dist = (distance_transform_edt(binary < 0.5) * px).astype(np.float32)

    manifest = {"valley_segments": len(valley_lines), "ridge_segments": len(ridge_lines),
                "params": {"RIDGE_WIN_M": RIDGE_WIN_M, "HOUGH_MIN_LEN_M": HOUGH_MIN_LEN_M,
                           "HOUGH_THRESHOLD": HOUGH_THRESHOLD}}

    def w(name, arr, note):
        p = profile.copy(); p.update(count=1, dtype="float32", nodata=NODATA,
                                     compress="deflate", predictor=2, tiled=True,
                                     blockxsize=256, blockysize=256)
        with rasterio.open(OUT_DIR/f"{name}.tif", "w", **p) as ds:
            ds.write(np.where(np.isfinite(arr), arr, NODATA).astype("float32"), 1)
        manifest[name] = {"note": note, "vmin": round(float(np.nanmin(arr)),3),
                          "vmax": round(float(np.nanmax(arr)),3)}
    w("dem_lineament_density", density, f"km/km², {DENSITY_RADIUS_M}m核")
    w("dem_dist_to_lineament", dist, "到最近线性构造距离(米),规则⑤")
    pb = profile.copy(); pb.update(count=1, dtype="uint8", nodata=0, compress="deflate")
    with rasterio.open(OUT_DIR/"dem_lineaments_binary.tif", "w", **pb) as ds:
        ds.write(binary.astype("uint8"), 1)

    QC_DIR.joinpath("dem_lineament_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n[输出]")
    print(f"  dem_lineament_density  [{np.nanmin(density):.2f}, {np.nanmax(density):.2f}] km/km²")
    print(f"  dem_dist_to_lineament  [{np.nanmin(dist):.0f}, {np.nanmax(dist):.0f}] m  "
          f"(<1500m 占比 {np.mean(dist<1500)*100:.1f}%)")
    print("\n" + "="*72)
    print(f"OK  产出 -> {OUT_DIR}")
    print("    核查: ArcGIS 叠 dem_lineaments.gpkg(type 分色)，谷线应沿河网、脊线勾山体")
    print("    下一步 3.6: 多证据 Fuzzy-gamma 叠加 + NDVI 连续降权")
    print("="*72)


if __name__ == "__main__":
    main()