# -*- coding: utf-8 -*-
"""
3.4Li_s2_indices.py —— Sentinel-2 红土/Al-OH 蚀变指数（Li 线，取法B：全 AOI 计算）

指数（全部输出到 10m 网格；植被降权留到 3.6 统一处理）
  s2_Fe_oxide_index    B04/B02            红土排除（Li 规则③ <0.85）
  s2_AlOH_clay_index   B11/B12 (20m→10m)  Al-OH 蚀变晕（EMIT BD 的中分辨率交叉验证）
  s2_Laterite_Intensity 0.6*norm(Fe)+0.4*norm(B11亮度)  红土覆盖强度（规则⑥+校正）
  s2_NDVI              (B08-B04)/(B08+B04) 10m 植被上下文

输入（自动 glob，按 band description 取波段，不靠固定序号）
  01_data/processed/sentinel2/mosaic/s2_dry_median_10m*.tif   B02,B03,B04,B08
  01_data/processed/sentinel2/mosaic/s2_dry_median_20m*.tif   ...,B11,B12
输出  03_processed_data/indices/   s2_*.tif + s2_indices_manifest.json

处理细节
  · -9999→NaN；比值前防零除  · 20m→bilinear 上采样到 10m（同原点嵌套，无降采样）
  · norm() 用 P2–P98 分位拉伸到 0-1（抗异常值）  · 输出与 10m mosaic 同 transform/CRS

运行
  conda run -n sierraleone python "D:/mineral exploration/02_scripts/3.4Li_s2_indices.py"
"""

from pathlib import Path
import json
import warnings
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ═══════════════════════════════════════════════════════════════════════════
# 0. 路径与参数
# ═══════════════════════════════════════════════════════════════════════════
ROOT      = Path("D:/mineral exploration")
S2_MOSAIC = ROOT / "01_data/processed/sentinel2/mosaic"
OUT_DIR   = ROOT / "03_processed_data/indices"
QC_DIR    = ROOT / "04_reports/li"

NODATA = -9999.0
EPS    = 1e-6
LATERITE_W_FE, LATERITE_W_SWIR = 0.6, 0.4      # Laterite_Intensity 权重


# ═══════════════════════════════════════════════════════════════════════════
# 1. 读取工具（按 band 名取，自动 glob mosaic）
# ═══════════════════════════════════════════════════════════════════════════
def find_mosaic(res):
    hits = sorted(S2_MOSAIC.glob(f"s2_dry_median_{res}*.tif"))
    if not hits:
        raise FileNotFoundError(f"未找到 {res} mosaic: {S2_MOSAIC}/s2_dry_median_{res}*.tif")
    return hits[0]


def ref_grid():
    """以 10m mosaic 为基准网格。"""
    with rasterio.open(find_mosaic("10m")) as ds:
        return ds.profile.copy(), ds.transform, ds.crs, ds.width, ds.height


def read_band(res, band, ref=None):
    """读指定 mosaic 的指定波段名 -> float32, -9999→NaN。
    若给 ref（10m 基准），把该波段对齐重采样到 ref 网格（20m→10m bilinear）。"""
    path = find_mosaic(res)
    with rasterio.open(path) as ds:
        descs = list(ds.descriptions)
        if band not in descs:
            raise RuntimeError(f"{path.name} 无波段 {band}；现有: {descs}")
        idx = descs.index(band) + 1
        if ref is None:
            arr = ds.read(idx).astype("float32")
            arr[arr == ds.nodata] = np.nan
            return arr
        _, tr, crs, w, h = ref
        dst = np.full((h, w), np.nan, "float32")
        reproject(source=rasterio.band(ds, idx), destination=dst,
                  src_transform=ds.transform, src_crs=ds.crs,
                  dst_transform=tr, dst_crs=crs,
                  src_nodata=ds.nodata, dst_nodata=np.nan,
                  resampling=Resampling.bilinear)
        return dst


def norm_p2p98(a):
    """P2–P98 分位拉伸到 0-1（抗异常值）。"""
    v = a[np.isfinite(a)]
    if v.size == 0:
        return a
    lo, hi = np.nanpercentile(v, [2, 98])
    if hi <= lo:
        return np.clip(a*0, 0, 1)
    return np.clip((a - lo) / (hi - lo), 0, 1)


def write_tif(name, arr, profile, manifest, target, note):
    p = profile.copy()
    p.update(count=1, dtype="float32", nodata=NODATA, compress="deflate",
             predictor=2, tiled=True, blockxsize=256, blockysize=256)
    out = np.where(np.isfinite(arr), arr, NODATA).astype("float32")
    with rasterio.open(OUT_DIR / f"{name}.tif", "w", **p) as ds:
        ds.write(out, 1)
    f = np.isfinite(arr)
    manifest[name] = {"target": target, "note": note,
                      "valid_pct": round(float(f.mean()*100), 2),
                      "vmin": round(float(np.nanmin(arr)), 5) if f.any() else None,
                      "vmax": round(float(np.nanmax(arr)), 5) if f.any() else None}
    print(f"  {name:22s} valid={f.mean()*100:5.1f}%  "
          f"[{np.nanmin(arr):.3f}, {np.nanmax(arr):.3f}]")


# ═══════════════════════════════════════════════════════════════════════════
# 主流程
# ═══════════════════════════════════════════════════════════════════════════
def main():
    print("=" * 72); print("3.4  Sentinel-2 红土/Al-OH 指数（全 AOI）"); print("=" * 72)
    OUT_DIR.mkdir(parents=True, exist_ok=True); QC_DIR.mkdir(parents=True, exist_ok=True)

    profile, tr, crs, w, h = ref_grid()
    ref = (profile, tr, crs, w, h)
    print(f"[grid] 基准=10m mosaic  {w}x{h}  CRS={crs}")
    print(f"[10m] {find_mosaic('10m').name}")
    print(f"[20m] {find_mosaic('20m').name}  -> bilinear 上采样到 10m")

    # ── 读波段（10m 原生；20m 对齐到 10m）────────────────────────────────
    B02 = read_band("10m", "B02")
    B04 = read_band("10m", "B04")
    B08 = read_band("10m", "B08")
    B11 = read_band("20m", "B11", ref=ref)
    B12 = read_band("20m", "B12", ref=ref)

    manifest = {}
    print("\n[指数]")

    # ── Fe_oxide_index = B04/B02 ─────────────────────────────────────────
    fe = B04 / (B02 + EPS)
    fe[~np.isfinite(B02) | ~np.isfinite(B04)] = np.nan
    write_tif("s2_Fe_oxide_index", fe, profile, manifest, "Li_Pegmatite",
              "B04/B02 红土排除(规则③<0.85)")

    # ── AlOH_clay_index = B11/B12 ────────────────────────────────────────
    aloh = B11 / (B12 + EPS)
    aloh[~np.isfinite(B11) | ~np.isfinite(B12)] = np.nan
    write_tif("s2_AlOH_clay_index", aloh, profile, manifest, "Li_Pegmatite",
              "B11/B12 Al-OH 蚀变晕(EMIT BD 中分辨率交叉验证)")

    # ── Laterite_Intensity = 0.6*norm(Fe)+0.4*norm(B11亮度)──────────────
    lat = LATERITE_W_FE * norm_p2p98(fe) + LATERITE_W_SWIR * norm_p2p98(B11)
    lat[~np.isfinite(fe) | ~np.isfinite(B11)] = np.nan
    write_tif("s2_Laterite_Intensity", lat, profile, manifest, "Li_Pegmatite",
              f"{LATERITE_W_FE}*norm(Fe)+{LATERITE_W_SWIR}*norm(B11) 红土强度(规则⑥+校正)")

    # ── NDVI = (B08-B04)/(B08+B04) ───────────────────────────────────────
    ndvi = (B08 - B04) / (B08 + B04 + EPS)
    ndvi[~np.isfinite(B08) | ~np.isfinite(B04)] = np.nan
    write_tif("s2_NDVI", ndvi, profile, manifest, "All", "10m 植被上下文")

    QC_DIR.joinpath("s2_indices_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "=" * 72)
    print(f"OK  产出 {len(manifest)} 层 -> {OUT_DIR}")
    print("    核对: Fe_oxide 红土区应偏高; AlOH_clay 蚀变区应偏高; NDVI 植被区→1")
    print("    下一步 3.5: SAR/ALOS-2 线性构造（Li 主力间接证据）")
    print("=" * 72)


if __name__ == "__main__":
    main()
