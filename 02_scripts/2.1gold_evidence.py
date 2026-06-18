# -*- coding: utf-8 -*-
"""
step2_evidence.py  ——  砂金识别 · 第二步:证据层对齐 + 归一化

════════════════════════════════════════════════════════════════════════
把第一步产出的水文层,加工成可直接进入加权叠加的"证据层":
  ① 对齐到 AOI 参考格网(裁剪 + 格网配准,CRS/分辨率/范围统一)
  ② AOI 内百分位拉伸归一化到 0–1(方向统一为"值大=对砂金有利")

本步只处理 4 个 DEM 证据层(SAR/MNDWI 按你的安排延后):
  gold_ev_twi      ← hydro_twi        (直接归一化)
  gold_ev_palaeo   ← hydro_palaeo     (直接归一化)
  gold_ev_slope    ← hydro_slope_deg  (★反向:坡度越小越有利)
  gold_ev_flowacc  ← hydro_flowacc    (★先 log1p 压缩长尾,再归一化)

参考格网默认 dem_clip.tif(30m, AOI)。改 10m 只需替换 REF_PATH。

产出(02_evidence/):
  gold_ev_twi.tif / gold_ev_palaeo.tif / gold_ev_slope.tif / gold_ev_flowacc.tif
  evidence_report.json  (归一化前后数值范围、反向标记、参考格网信息)
QC 预览(05_qc/):  qc_ev_*.png

运行:
    conda activate sierraleone
    python "D:/mineral exploration/02_scripts/step2_evidence.py"
"""

from pathlib import Path
import json
import warnings

import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling
from rasterio.features import rasterize
import geopandas as gpd
from shapely.geometry import mapping

warnings.filterwarnings("ignore")

# =============================================================================
# 1. 配置
# =============================================================================
ROOT     = Path(r"D:/mineral exploration")
PROC     = ROOT / "01_data" / "processed"

IN_HYDRO = PROC / "gold" / "01_hydrology"
REF_PATH = PROC / "dem" / "dem_clip.tif"          # ★ 参考格网(改 10m 时替换这里)
BOUNDARY = PROC / "dem" / "dem_boundary.shp"

OUT_EV   = PROC / "gold" / "02_evidence"
OUT_QC   = PROC / "gold" / "05_qc"
OUT_EV.mkdir(parents=True, exist_ok=True)
OUT_QC.mkdir(parents=True, exist_ok=True)

PCT_LOW, PCT_HIGH = 2, 98     # 归一化百分位裁剪(抗极值)

# 证据层定义:源文件、是否反向、是否先取 log1p
EVIDENCE = {
    "twi":     {"src": "hydro_twi.tif",       "invert": False, "log": False},
    "palaeo":  {"src": "hydro_palaeo.tif",    "invert": False, "log": False},
    "slope":   {"src": "hydro_slope_deg.tif", "invert": True,  "log": False},  # 坡度越小越有利
    "flowacc": {"src": "hydro_flowacc.tif",   "invert": False, "log": True},   # 长尾,先压缩
}


def log(tag, msg):
    print(f"[{tag}] {msg}", flush=True)


# =============================================================================
# 2. 参考格网 & AOI 掩膜
# =============================================================================
def read_ref_profile(ref_path):
    with rasterio.open(ref_path) as src:
        prof = src.profile.copy()
        prof.update(count=1, dtype="float32", nodata=np.nan, compress="deflate")
    log("REF", f"参考格网 {prof['width']}×{prof['height']}  "
               f"CRS={prof['crs'].to_string()}  res={abs(prof['transform'].a):.1f}m")
    return prof


def aoi_inside_mask(boundary_path, ref_profile):
    gdf = gpd.read_file(boundary_path).to_crs(ref_profile["crs"])
    geoms = [(mapping(g), 1) for g in gdf.geometry]
    mask = rasterize(
        geoms, out_shape=(ref_profile["height"], ref_profile["width"]),
        transform=ref_profile["transform"], fill=0, dtype="uint8",
    ).astype(bool)
    log("AOI", f"边界内像元 {mask.sum():,} / {mask.size:,} ({mask.mean()*100:.1f}%)")
    return mask


# =============================================================================
# 3. 对齐 + 归一化
# =============================================================================
def align_file_to_ref(src_path, ref_profile, resampling=Resampling.bilinear):
    """把源栅格重采样/裁剪到参考格网。"""
    dst = np.full((ref_profile["height"], ref_profile["width"]), np.nan, dtype="float32")
    with rasterio.open(src_path) as src:
        src_arr = src.read(1).astype("float32")
        src_nodata = src.nodata
        if src_nodata is not None and not np.isnan(src_nodata):
            src_arr[src_arr == src_nodata] = np.nan
        reproject(
            source=src_arr, destination=dst,
            src_transform=src.transform, src_crs=src.crs,
            dst_transform=ref_profile["transform"], dst_crs=ref_profile["crs"],
            resampling=resampling, src_nodata=np.nan, dst_nodata=np.nan,
        )
    return dst


def normalize01(arr, mask, p_low, p_high, invert=False, take_log=False):
    """AOI 内百分位拉伸到 0–1;invert=值小者更有利;AOI 外与无效区置 nan。"""
    work = arr.copy()
    if take_log:
        work = np.log1p(np.clip(work, 0, None))
    valid = mask & np.isfinite(work)
    v = work[valid]
    if v.size == 0:
        return np.full_like(arr, np.nan, dtype="float32"), (np.nan, np.nan)
    lo, hi = np.percentile(v, [p_low, p_high])
    if hi <= lo:
        hi = lo + 1e-6
    out = np.clip((work - lo) / (hi - lo), 0, 1).astype("float32")
    if invert:
        out = 1.0 - out
    out[~valid] = np.nan
    return out, (float(lo), float(hi))


def qc_png(arr, title, path, cmap="viridis"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    v = arr[np.isfinite(arr)]
    if v.size == 0:
        return
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(arr, cmap=cmap, vmin=0, vmax=1)
    ax.set_title(title)        # 英文标题
    ax.axis("off")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    log("QC", path.name)


# =============================================================================
# 4. 主流程
# =============================================================================
def main():
    print("=" * 72)
    print("砂金识别 · 第二步:证据层对齐 + 归一化")
    print("=" * 72)

    ref = read_ref_profile(REF_PATH)
    inside = aoi_inside_mask(BOUNDARY, ref)

    report = {"ref_grid": {"width": ref["width"], "height": ref["height"],
                           "crs": ref["crs"].to_string(),
                           "res_m": abs(ref["transform"].a)},
              "aoi_px": int(inside.sum()),
              "percentiles": [PCT_LOW, PCT_HIGH], "layers": {}}

    for name, cfg in EVIDENCE.items():
        src = IN_HYDRO / cfg["src"]
        if not src.exists():
            log("WARN", f"缺少 {src.name},跳过 {name}")
            continue
        aligned = align_file_to_ref(src, ref)
        norm, (lo, hi) = normalize01(aligned, inside, PCT_LOW, PCT_HIGH,
                                     invert=cfg["invert"], take_log=cfg["log"])

        out_tif = OUT_EV / f"gold_ev_{name}.tif"
        prof = ref.copy()
        with rasterio.open(out_tif, "w", **prof) as dst:
            dst.write(norm, 1)
        log("SAVE", out_tif.name)

        tag = []
        if cfg["log"]:
            tag.append("log1p")
        if cfg["invert"]:
            tag.append("inverted")
        qc_png(norm, f"Evidence: {name}  (0-1{', ' + '+'.join(tag) if tag else ''})",
               OUT_QC / f"qc_ev_{name}.png")

        report["layers"][name] = {"source": cfg["src"], "invert": cfg["invert"],
                                  "log1p": cfg["log"], "stretch_lo": lo, "stretch_hi": hi}

    (OUT_EV / "evidence_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    log("REPORT", "evidence_report.json")

    print("\n" + "=" * 72)
    print(f"✅ 第二步完成。证据层 → {OUT_EV}")
    print("\n请目检验证(QC 图全部应是 0–1,方向统一为'亮=对砂金有利'):")
    print("  · qc_ev_twi / qc_ev_palaeo:河谷、低地、古河道应偏亮")
    print("  · qc_ev_slope:平地应偏亮(已反向),陡坡应偏暗")
    print("  · qc_ev_flowacc:主干河道应偏亮(已对数压缩,支流不会被主干完全压没)")
    print("  四层都合理后进入第三步(加权/模糊叠加 + 地质规则,产出 03_overlay)。")
    print("=" * 72)


if __name__ == "__main__":
    main()