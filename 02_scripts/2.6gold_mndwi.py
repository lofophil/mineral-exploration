# -*- coding: utf-8 -*-
"""
mndwi_evidence.py  ——  砂金规则⑥:MNDWI 水体邻近(Sentinel-2)

════════════════════════════════════════════════════════════════════════
规则⑥:靶区是否靠近枯季现存水体/活动河道(距水体 < 200m)。
  MNDWI =(绿 − SWIR1)/(绿 + SWIR1);水体 > 0(SWIR 强吸收→低,绿反射→高)。

输入(均为地理坐标、分属不同分辨率,各自重采样到 dem_utm10 后再算):
  绿 B03  ← sentinel2/mosaic/s2_dry_median_10m_demcrs_clip.tif  band 2
  SWIR1 B11 ← sentinel2/mosaic/s2_dry_median_20m_demcrs_clip.tif band 5
★ 脚本先打印两文件的波段描述自检 band2=B03 / band5=B11,避免波段错位。

产出(sentinel2/mndwi/):
  mndwi.tif                MNDWI 指数(对齐 dem_utm10, 10m)
  water_mask.tif           枯季水体掩膜(MNDWI>阈值, 0/1)
  dist_to_water.tif        到水体的距离(m)
  gold_ev_mndwi.tif        证据层(0–1,距水体越近越有利)
  rule6_mndwi.tif          规则⑥布尔层(距水体 <200m, 0/1)
  mndwi_config.json
QC(gold/05_qc/):  qc_mndwi.png / qc_rule6_mndwi.png

运行:
    conda activate sierraleone
    python "D:/mineral exploration/02_scripts/mndwi_evidence.py"
"""

from pathlib import Path
import json
import warnings

import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling
from scipy import ndimage

warnings.filterwarnings("ignore")

# =============================================================================
# 配置
# =============================================================================
ROOT      = Path(r"D:/mineral exploration")
PROC      = ROOT / "01_data" / "processed"

S2_10M    = PROC / "sentinel2" / "mosaic" / "s2_dry_median_10m_demcrs_clip.tif"
S2_20M    = PROC / "sentinel2" / "mosaic" / "s2_dry_median_20m_demcrs_clip.tif"
REF_TIF   = PROC / "dem" / "dem_utm10.tif"        # 主参考格网

OUT_DIR   = PROC / "sentinel2" / "mndwi"
OUT_QC    = PROC / "gold" / "05_qc"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_QC.mkdir(parents=True, exist_ok=True)

GREEN_BAND = 2          # B03 在 10m 文件的波段号(脚本会自检)
SWIR1_BAND = 5          # B11 在 20m 文件的波段号(脚本会自检)
WATER_THR  = 0.0        # MNDWI > 此值 = 水体(经典阈值 0)
RULE_DIST_M = 200.0     # 规则⑥:距水体 < 200m
EV_MAX_DIST = 500.0     # 证据层归一化:0m→1,≥该距离→0


def log(tag, msg):
    print(f"[{tag}] {msg}", flush=True)


def ref_profile():
    with rasterio.open(REF_TIF) as s:
        p = s.profile.copy()
        p.update(count=1, dtype="float32", nodata=np.nan, compress="deflate",
                 tiled=True, blockxsize=512, blockysize=512)
    return p


def read_band_aligned(path, band, prof, label):
    """读指定波段,重采样/重投影到主参考格网。先打印波段描述自检。"""
    with rasterio.open(path) as s:
        descs = s.descriptions
        nb = s.count
        log("BAND", f"{path.name}: {nb} 波段, 描述={descs}")
        if band > nb:
            raise ValueError(f"{path.name} 只有 {nb} 波段,取不到 band {band}")
        got = descs[band - 1] if descs and len(descs) >= band else "(无描述)"
        log("BAND", f"  → 取 band {band} 作 {label};该波段描述='{got}'(核对是否为预期)")
        arr = s.read(band).astype("float32")
        nod = s.nodata
        if nod is not None and not np.isnan(nod):
            arr[arr == nod] = np.nan
        src_t, src_c = s.transform, s.crs
    dst = np.full((prof["height"], prof["width"]), np.nan, dtype="float32")
    reproject(source=arr, destination=dst, src_transform=src_t, src_crs=src_c,
              dst_transform=prof["transform"], dst_crs=prof["crs"],
              resampling=Resampling.bilinear, src_nodata=np.nan, dst_nodata=np.nan)
    return dst


def save(arr, prof, path, dtype="float32", nodata=np.nan):
    p = prof.copy(); p.update(dtype=dtype, nodata=nodata)
    with rasterio.open(path, "w", **p) as d:
        d.write(arr.astype(dtype), 1)
    log("SAVE", path.name)


def qc_png(arr, title, path, cmap, vmin=None, vmax=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    v = arr[np.isfinite(arr)]
    if v.size == 0:
        return
    if vmin is None:
        vmin, vmax = np.percentile(v, [2, 98])
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(arr, cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_title(title); ax.axis("off")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
    log("QC", path.name)


# =============================================================================
# 主流程
# =============================================================================
def main():
    print("=" * 72)
    print("砂金规则⑥:MNDWI 水体邻近")
    print("=" * 72)

    prof = ref_profile()
    with rasterio.open(REF_TIF) as s:
        aoi = np.isfinite(s.read(1).astype("float32"))
    cell = abs(prof["transform"].a)

    # 读绿 / SWIR1,各自对齐到主格网
    green = read_band_aligned(S2_10M, GREEN_BAND, prof, "Green B03")
    swir1 = read_band_aligned(S2_20M, SWIR1_BAND, prof, "SWIR1 B11")

    # MNDWI
    denom = green + swir1
    mndwi = np.where(np.abs(denom) > 1e-6, (green - swir1) / denom, np.nan).astype("float32")
    mndwi[~aoi] = np.nan
    save(mndwi, prof, OUT_DIR / "mndwi.tif")
    qc_png(mndwi, "MNDWI (water > 0)", OUT_QC / "qc_mndwi.png", "BrBG", -0.5, 0.5)

    # 水体掩膜
    water = (mndwi > WATER_THR) & aoi
    save(water.astype("uint8"), prof, OUT_DIR / "water_mask.tif", dtype="uint8", nodata=0)
    wpct = water.sum() / aoi.sum() * 100
    log("WATER", f"枯季水体像元 {int(water.sum()):,} ({wpct:.2f}% of AOI)  [MNDWI>{WATER_THR}]")

    # 到水体距离(在 AOI 内计算,外部置 nan)
    dist = ndimage.distance_transform_edt(~water) * cell
    dist = dist.astype("float32")
    dist[~aoi] = np.nan
    save(dist, prof, OUT_DIR / "dist_to_water.tif")

    # 证据层(0–1,越近越有利)+ 规则⑥布尔层
    ev = np.clip(1.0 - dist / EV_MAX_DIST, 0, 1).astype("float32")
    ev[~aoi] = np.nan
    save(ev, prof, OUT_DIR / "gold_ev_mndwi.tif")
    qc_png(ev, "Rule6 evidence: water proximity (0-1)", OUT_QC / "qc_mndwi_evidence.png", "viridis", 0, 1)

    rule6 = (dist < RULE_DIST_M) & aoi
    save(rule6.astype("uint8"), prof, OUT_DIR / "rule6_mndwi.tif", dtype="uint8", nodata=0)
    rpct = rule6.sum() / aoi.sum() * 100
    log("RULE6", f"距水体<{RULE_DIST_M:.0f}m 命中 {int(rule6.sum()):,} ({rpct:.1f}% of AOI)")
    qc_png(rule6.astype("float32"), f"Rule6: within {RULE_DIST_M:.0f}m of water",
           OUT_QC / "qc_rule6_mndwi.png", "Blues", 0, 1)

    (OUT_DIR / "mndwi_config.json").write_text(json.dumps({
        "green_src": str(S2_10M), "green_band": GREEN_BAND,
        "swir1_src": str(S2_20M), "swir1_band": SWIR1_BAND,
        "water_threshold": WATER_THR, "water_pct": round(wpct, 2),
        "rule_dist_m": RULE_DIST_M, "rule6_hit_pct": round(rpct, 2),
        "ev_max_dist_m": EV_MAX_DIST,
        "note": "MNDWI=(B03-B11)/(B03+B11); water>0. Dry-season water proximity. "
                "Resampled to dem_utm10 (10m UTM 32629).",
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    log("SAVE", "mndwi_config.json")

    print("\n" + "=" * 72)
    print(f"✅ MNDWI(规则⑥)完成 → {OUT_DIR}")
    print("   证据:gold_ev_mndwi.tif   规则:rule6_mndwi.tif")
    print("\n★ 先核对上面的 [BAND] 行:band2 是否为 B03、band5 是否为 B11。")
    print("  若描述对不上(波段顺序不同),改 GREEN_BAND/SWIR1_BAND 重跑。")
    print("\n目检:")
    print("  · qc_mndwi:河流/水体应是连续亮带(高值),与河道走向一致")
    print(f"  · 水体占比 {wpct:.2f}%、规则⑥命中 {rpct:.1f}%:水体过多(>5%)说明阈值偏低或含湿地")
    print("\n下一步:DEM 四层(TWI/坡度/流量/古河道)重采样到 dem_utm10 →")
    print("        六规则(DEM四 + SAR + MNDWI)在 10m 格网汇总重跑 → 解封高置信。")
    print("=" * 72)


if __name__ == "__main__":
    main()