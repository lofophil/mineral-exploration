# -*- coding: utf-8 -*-
"""
step1_hydrology.py  ——  砂金识别 · 第一步:DEM 水文引擎

════════════════════════════════════════════════════════════════════════
本步骤只做一件事:把完整 DEM mosaic 加工成砂金所需的全部水文衍生层。
产出全部写入  01_data/processed/gold/01_hydrology/ ,可被其他矿物/构造分析复用。

★ 关键工程点:流量累积在完整 mosaic 上计算(不裁 AOI),否则边界外流入河流的
  上游汇水被截断为 0 → TWI 与主干河网判定全错。本步先重投影 mosaic 到 UTM 29N,
  全图算水文,不在此处裁剪;裁剪/对齐留到第二步(证据层)。

★ 硬件说明:pysheds 的填洼/流向/累积是单线程 CPU 串行算法,既不吃多核也不用 GPU。
  9654 的 96 核与 3090 在本步基本闲置(它们留给后面 K-Means/RX/纹理/深度学习)。
  768G 内存是优势:完整 mosaic 全进内存,无 IO 瓶颈。30m 下 ~3700×3000 像元,
  分钟级即可完成,不是小时级。

产出(01_hydrology/):
  hydro_dem_utm.tif        重投影后的原始高程(UTM 29N, 30m)
  hydro_filled_dem.tif     填洼/解平后的高程(供检查)
  hydro_flowdir.tif        D8 流向编码
  hydro_flowacc.tif        流量累积(cells)
  hydro_slope_deg.tif      坡度(度)
  hydro_twi.tif            地形湿度指数 = ln(比汇水面积 / tanβ)
  hydro_spi.tif            水流强度指数 = 比汇水面积 × tanβ
  hydro_palaeo.tif         古河道多尺度响应(0–1)
  hydro_stream_network.tif 河网掩膜(acc>阈值, 0/1)
  hydro_dist_stream.tif    到河网的欧氏距离(m)
  hydro_report.json        参数/格网/各层数值范围/各步耗时
QC 预览(05_qc/):  qc_*.png(英文标题,避免中文字体渲染问题)

运行:
    conda activate sierraleone
    python "D:/mineral exploration/02_scripts/step1_hydrology.py"
"""

from pathlib import Path
import json
import time
import warnings

import numpy as np
import rasterio
from rasterio.warp import calculate_default_transform, reproject, Resampling
from scipy import ndimage

warnings.filterwarnings("ignore")

# =============================================================================
# 1. 配置
# =============================================================================
ROOT       = Path(r"D:/mineral exploration")
PROC       = ROOT / "01_data" / "processed"

DEM_MOSAIC = PROC / "dem" / "dem_mosaic.tif"        # 完整范围,用于水文

OUT_HYDRO  = PROC / "gold" / "01_hydrology"
OUT_QC     = PROC / "gold" / "05_qc"
OUT_HYDRO.mkdir(parents=True, exist_ok=True)
OUT_QC.mkdir(parents=True, exist_ok=True)

WORK_EPSG       = 32629                # UTM Zone 29N
HYDRO_RES       = 30.0                 # 水文计算分辨率(m),DEM 原生
STREAM_THRESH   = 5000                 # 河网阈值(cells)
PALAEO_SCALES_M = [300, 1000, 3000]    # 古河道多尺度(m)

DIRMAP = (64, 128, 1, 2, 4, 8, 16, 32) # pysheds D8 方向编码


def log(tag, msg):
    print(f"[{tag}] {msg}", flush=True)


# =============================================================================
# 2. 重投影完整 mosaic → UTM 29N(保证度量单位 + 干净格网)
# =============================================================================
def reproject_mosaic_to_utm():
    out = OUT_HYDRO / "hydro_dem_utm.tif"
    with rasterio.open(DEM_MOSAIC) as src:
        dst_crs = rasterio.crs.CRS.from_epsg(WORK_EPSG)
        transform, width, height = calculate_default_transform(
            src.crs, dst_crs, src.width, src.height, *src.bounds, resolution=HYDRO_RES
        )
        prof = src.profile.copy()
        prof.update(crs=dst_crs, transform=transform, width=width, height=height,
                    dtype="float32", compress="deflate",
                    nodata=src.nodata if src.nodata is not None else -9999.0)
        with rasterio.open(out, "w", **prof) as dst:
            reproject(
                source=rasterio.band(src, 1), destination=rasterio.band(dst, 1),
                src_transform=src.transform, src_crs=src.crs,
                dst_transform=transform, dst_crs=dst_crs, resampling=Resampling.bilinear,
            )
    log("REPROJ", f"mosaic → EPSG:{WORK_EPSG} @ {HYDRO_RES}m  ({width}×{height})  {out.name}")
    return out


# =============================================================================
# 3. pysheds 水文 + 衍生指数
# =============================================================================
def run_hydrology(dem_utm_path, timings):
    try:
        from pysheds.grid import Grid
    except ImportError:
        raise ImportError("缺少 pysheds:conda install -c conda-forge pysheds")

    grid = Grid.from_raster(str(dem_utm_path))
    dem  = grid.read_raster(str(dem_utm_path))
    dem_arr = np.asarray(dem, dtype="float32")

    nodata = dem.nodata if dem.nodata is not None else -9999.0
    valid  = np.isfinite(dem_arr) & (dem_arr != nodata)

    aff = grid.affine
    cellsize = float(abs(aff.a))
    transform = rasterio.transform.Affine(aff.a, aff.b, aff.c, aff.d, aff.e, aff.f)
    try:
        crs = rasterio.crs.CRS.from_wkt(grid.crs.to_wkt())
    except Exception:
        crs = rasterio.crs.CRS.from_epsg(WORK_EPSG)

    # ── 地形调整(供流向/累积)──
    t = time.time(); log("HYDRO", "填充凹坑 fill_pits ...")
    dem_f = grid.fill_pits(dem)
    t = time.time(); log("HYDRO", "填充洼地 fill_depressions ...")
    dem_f = grid.fill_depressions(dem_f)
    log("HYDRO", "解算平地 resolve_flats ...")
    dem_inf = grid.resolve_flats(dem_f)
    timings["condition"] = round(time.time() - t, 1)
    filled_arr = np.asarray(dem_inf, dtype="float32")

    # ── 流向 + 流量累积 ──
    t = time.time(); log("HYDRO", "D8 流向 flowdir ...")
    fdir = grid.flowdir(dem_inf, dirmap=DIRMAP)
    log("HYDRO", "流量累积 accumulation ...")
    acc = np.asarray(grid.accumulation(fdir, dirmap=DIRMAP), dtype="float32")
    fdir_arr = np.asarray(fdir, dtype="float32")
    timings["flow"] = round(time.time() - t, 1)

    # ── 坡度(度)—— 在原始 DEM 上算,避免填洼平面化伪影 ──
    t = time.time(); log("HYDRO", "坡度 / TWI / SPI ...")
    dem_for_slope = np.where(valid, dem_arr, np.nan)
    dzdy, dzdx = np.gradient(np.nan_to_num(dem_for_slope, nan=np.nanmean(dem_arr[valid])),
                             cellsize, cellsize)
    slope_rad = np.arctan(np.sqrt(dzdx ** 2 + dzdy ** 2))
    slope_deg = np.degrees(slope_rad).astype("float32")

    # TWI = ln( 比汇水面积 / tanβ ),比汇水面积 ≈ (acc+1)*cellsize
    sca   = (acc + 1.0) * cellsize
    tan_b = np.maximum(np.tan(slope_rad), 0.001)
    twi   = np.log(sca / tan_b).astype("float32")
    spi   = (sca * tan_b).astype("float32")
    timings["slope_twi"] = round(time.time() - t, 1)

    # ── 古河道:多尺度"相对地形低洼"(高斯平滑 − 原 DEM,正值=低于周边=河道候选)──
    t = time.time(); log("HYDRO", f"古河道多尺度响应 {PALAEO_SCALES_M} m ...")
    base = np.where(valid, dem_arr, np.nanmedian(dem_arr[valid]))
    palaeo = np.zeros_like(dem_arr, dtype="float32")
    for s_m in PALAEO_SCALES_M:
        sig = max(s_m / cellsize, 1.0)
        smoothed = ndimage.gaussian_filter(base, sigma=sig)
        rel = np.clip(smoothed - base, 0, None)
        finite = rel[np.isfinite(rel)]
        rng = np.percentile(finite, 99) if finite.size else 1.0
        rng = rng if rng > 0 else 1.0
        palaeo = np.maximum(palaeo, np.clip(rel / rng, 0, 1))
    palaeo = palaeo.astype("float32")
    timings["palaeo"] = round(time.time() - t, 1)

    # ── 河网 & 到河网距离 ──
    stream_mask = (acc > STREAM_THRESH)
    dist_stream = (ndimage.distance_transform_edt(~stream_mask) * cellsize).astype("float32")

    # ── 无效区置 nan ──
    for a in (slope_deg, twi, spi, palaeo, dist_stream, acc, filled_arr):
        a[~valid] = np.nan

    layers = {
        "filled_dem":     filled_arr,
        "flowdir":        fdir_arr,
        "flowacc":        acc,
        "slope_deg":      slope_deg,
        "twi":            twi,
        "spi":            spi,
        "palaeo":         palaeo,
        "stream_network": stream_mask.astype("uint8"),
        "dist_stream":    dist_stream,
    }
    meta = {"transform": transform, "crs": crs, "cellsize": cellsize,
            "shape": list(dem_arr.shape), "valid_px": int(valid.sum())}
    return layers, meta


# =============================================================================
# 4. 保存 + QC 预览
# =============================================================================
def save_layer(arr, meta, path, dtype="float32", nodata=np.nan):
    prof = {"driver": "GTiff", "height": meta["shape"][0], "width": meta["shape"][1],
            "count": 1, "dtype": dtype, "crs": meta["crs"],
            "transform": meta["transform"], "nodata": nodata, "compress": "deflate"}
    with rasterio.open(path, "w", **prof) as dst:
        dst.write(arr.astype(dtype), 1)
    log("SAVE", path.name)


def qc_png(arr, title, path, cmap="viridis", pct=(2, 98)):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    v = arr[np.isfinite(arr)]
    if v.size == 0:
        return
    lo, hi = np.percentile(v, pct)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(arr, cmap=cmap, vmin=lo, vmax=hi)
    ax.set_title(title)            # 英文标题,避免中文字体问题
    ax.axis("off")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    log("QC", path.name)


# =============================================================================
# 5. 主流程
# =============================================================================
def main():
    print("=" * 72)
    print("砂金识别 · 第一步:DEM 水文引擎")
    print("=" * 72)
    t0 = time.time()
    timings = {}

    dem_utm = reproject_mosaic_to_utm()
    layers, meta = run_hydrology(dem_utm, timings)

    # 保存栅格
    for name, arr in layers.items():
        dt = "uint8" if name == "stream_network" else "float32"
        nd = 0 if name == "stream_network" else np.nan
        save_layer(arr, meta, OUT_HYDRO / f"hydro_{name}.tif", dtype=dt, nodata=nd)

    # QC 预览
    qc_png(layers["twi"],         "TWI (Topographic Wetness Index)", OUT_QC / "qc_twi.png", "viridis")
    qc_png(np.log1p(layers["flowacc"]), "Flow Accumulation (log)",   OUT_QC / "qc_flowacc.png", "cubehelix")
    qc_png(layers["slope_deg"],   "Slope (degrees)",                 OUT_QC / "qc_slope.png", "magma", (2, 95))
    qc_png(layers["palaeo"],      "Palaeochannel multi-scale (0-1)", OUT_QC / "qc_palaeo.png", "viridis")
    qc_png(layers["spi"],         "SPI (Stream Power Index)",        OUT_QC / "qc_spi.png", "inferno")
    qc_png(layers["dist_stream"], "Distance to stream (m)",          OUT_QC / "qc_dist_stream.png", "viridis_r")

    # 数值范围报告
    ranges = {}
    for name, arr in layers.items():
        v = arr[np.isfinite(arr)]
        if v.size:
            ranges[name] = {"min": float(np.min(v)), "p50": float(np.median(v)),
                            "max": float(np.max(v))}
    report = {
        "work_epsg": WORK_EPSG, "hydro_res_m": HYDRO_RES,
        "stream_threshold_cells": STREAM_THRESH, "palaeo_scales_m": PALAEO_SCALES_M,
        "grid_shape": meta["shape"], "cellsize_m": meta["cellsize"],
        "valid_px": meta["valid_px"], "timings_sec": timings,
        "total_sec": round(time.time() - t0, 1), "value_ranges": ranges,
    }
    (OUT_HYDRO / "hydro_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    log("REPORT", "hydro_report.json")

    print("\n" + "=" * 72)
    print(f"✅ 第一步完成,用时 {report['total_sec']}s")
    print(f"   栅格 → {OUT_HYDRO}")
    print(f"   预览 → {OUT_QC}")
    print("\n请目检验证(重点看这几张):")
    print("  · qc_flowacc:主干河网是否连续、是否从 AOI 边界外贯通进来(验证未被截断)")
    print("  · qc_twi:河谷/低地是否高值,山脊是否低值")
    print("  · qc_palaeo:是否勾出宽缓的古河道/阶地形态")
    print("  确认无误后进入第二步(证据层对齐 + 归一化)。")
    print("=" * 72)


if __name__ == "__main__":
    main()