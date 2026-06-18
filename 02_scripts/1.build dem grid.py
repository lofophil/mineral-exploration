# -*- coding: utf-8 -*-
"""
build_reference_grid.py  ——  构建全项目 UTM 10m 主参考格网

════════════════════════════════════════════════════════════════════════
目的:生成统一的米制主格网,今后所有矿物的指数/异常/靶区/feature_stack
      都对齐到它。解决 dem_clip.tif 为地理坐标(度)导致的面积/距离错误,
      并把分辨率统一到 10m(对齐 Sentinel-2 等光学源)。

做法:dem_mosaic.tif(完整范围)→ 重投影 UTM 29N → 重采样 10m → 裁剪 AOI
产出(01_data/processed/dem/):
  dem_utm10.tif            10m UTM 高程(=主参考格网;既是参考也是可用 DEM)
  reference_grid.json      格网元数据(CRS/分辨率/范围/尺寸,供其他脚本读取)
QC(gold/05_qc/):  qc_dem_utm10.png

★ 内存:10m 下 AOI 约 1.1 亿像元;768G 内存无压力,输出文件约 0.4–0.5 GB。

运行:
    conda activate sierraleone
    python "D:/mineral exploration/02_scripts/build_reference_grid.py"
"""

from pathlib import Path
import json
import warnings

import numpy as np
import rasterio
from rasterio.warp import calculate_default_transform, reproject, Resampling
from rasterio.features import geometry_mask
import geopandas as gpd
from shapely.geometry import mapping

warnings.filterwarnings("ignore")

# =============================================================================
# 配置
# =============================================================================
ROOT       = Path(r"D:/mineral exploration")
PROC       = ROOT / "01_data" / "processed"

DEM_MOSAIC = PROC / "dem" / "dem_mosaic.tif"        # 完整范围
BOUNDARY   = PROC / "dem" / "dem_boundary.shp"      # AOI 边界

OUT_TIF    = PROC / "dem" / "dem_utm10.tif"         # ★ 主参考格网
OUT_JSON   = PROC / "dem" / "reference_grid.json"
OUT_QC     = PROC / "gold" / "05_qc" / "qc_dem_utm10.png"
OUT_QC.parent.mkdir(parents=True, exist_ok=True)

TARGET_EPSG = 32629     # UTM Zone 29N
TARGET_RES  = 10.0      # 主格网分辨率(m)


def log(tag, msg):
    print(f"[{tag}] {msg}", flush=True)


def main():
    print("=" * 72)
    print("构建 UTM 10m 主参考格网 → dem_utm10.tif")
    print("=" * 72)

    dst_crs = rasterio.crs.CRS.from_epsg(TARGET_EPSG)

    # ── 0. 先读 AOI 边界,在 UTM 下算出其范围(用它定义格网,而非整个 mosaic)──
    gdf = gpd.read_file(BOUNDARY).to_crs(dst_crs)
    minx, miny, maxx, maxy = gdf.total_bounds
    # 对齐到 TARGET_RES 整数倍 + 留一圈缓冲
    pad = TARGET_RES * 5
    minx = np.floor((minx - pad) / TARGET_RES) * TARGET_RES
    miny = np.floor((miny - pad) / TARGET_RES) * TARGET_RES
    maxx = np.ceil((maxx + pad) / TARGET_RES) * TARGET_RES
    maxy = np.ceil((maxy + pad) / TARGET_RES) * TARGET_RES
    width  = int(round((maxx - minx) / TARGET_RES))
    height = int(round((maxy - miny) / TARGET_RES))
    transform = rasterio.transform.from_origin(minx, maxy, TARGET_RES, TARGET_RES)
    log("GRID", f"按 AOI 范围定义格网 EPSG:{TARGET_EPSG} @ {TARGET_RES}m → "
                f"{width}×{height} ({width*height/1e6:.1f} 百万像元)")

    # ── 1. 把 mosaic 重投影/重采样到该格网 ──
    with rasterio.open(DEM_MOSAIC) as src:
        log("SRC", f"mosaic CRS={src.crs.to_string()}  尺寸 {src.width}×{src.height}")
        dem = np.full((height, width), np.nan, dtype="float32")
        reproject(
            source=rasterio.band(src, 1), destination=dem,
            src_transform=src.transform, src_crs=src.crs,
            dst_transform=transform, dst_crs=dst_crs,
            src_nodata=src.nodata, dst_nodata=np.nan,
            resampling=Resampling.bilinear)

    # ── 2. 裁剪到 AOI 边界(边界外置 nan)──
    aoi_geom = [mapping(g) for g in gdf.geometry]
    inside = geometry_mask(aoi_geom, out_shape=(height, width), transform=transform,
                           invert=True)  # True=AOI 内
    dem[~inside] = np.nan
    log("AOI", f"边界内像元 {inside.sum():,} / {inside.size:,} "
               f"({inside.mean()*100:.1f}%)")

    # ── 3. 写主参考格网 ──
    profile = {
        "driver": "GTiff", "height": height, "width": width, "count": 1,
        "dtype": "float32", "crs": dst_crs, "transform": transform,
        "nodata": np.nan, "compress": "deflate", "tiled": True,
        "blockxsize": 512, "blockysize": 512,
    }
    with rasterio.open(OUT_TIF, "w", **profile) as dst:
        dst.write(dem, 1)
    log("SAVE", f"{OUT_TIF.name}  ({OUT_TIF.stat().st_size/1e6:.0f} MB)")

    # ── 4. 元数据 JSON(供其他脚本读取参考格网)──
    b = rasterio.transform.array_bounds(height, width, transform)  # (left,bottom,right,top)
    ref = {
        "path": str(OUT_TIF),
        "epsg": TARGET_EPSG, "res_m": TARGET_RES,
        "width": width, "height": height,
        "transform": [transform.a, transform.b, transform.c,
                      transform.d, transform.e, transform.f],
        "bounds": {"left": b[0], "bottom": b[1], "right": b[2], "top": b[3]},
        "aoi_px": int(inside.sum()),
        "note": "Master reference grid. All layers must align to this CRS/res/extent.",
    }
    OUT_JSON.write_text(json.dumps(ref, indent=2, ensure_ascii=False), encoding="utf-8")
    log("SAVE", OUT_JSON.name)

    # ── 5. QC 预览 ──
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    v = dem[np.isfinite(dem)]
    lo, hi = np.percentile(v, [2, 98])
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(dem, cmap="terrain", vmin=lo, vmax=hi)
    ax.set_title("dem_utm10 — master reference grid (UTM 29N, 10 m)")
    ax.axis("off")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Elevation (m)")
    fig.tight_layout(); fig.savefig(OUT_QC, dpi=150); plt.close(fig)
    log("QC", OUT_QC.name)

    print("\n" + "=" * 72)
    print("✅ 主参考格网构建完成")
    print(f"   参考格网:{OUT_TIF}")
    print(f"   元数据  :{OUT_JSON}")
    print(f"   规格:EPSG:{TARGET_EPSG}  {TARGET_RES}m  {width}×{height}")
    print("\n后续所有脚本:把 REF_PATH 指向 dem_utm10.tif,即可统一对齐到米制 10m 格网。")
    print("下一步:砂金 DEM 四层重采样到新格网 → 接 SAR + MNDWI → 6 规则重跑。")
    print("=" * 72)


if __name__ == "__main__":
    main()