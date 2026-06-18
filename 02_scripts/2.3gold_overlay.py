# -*- coding: utf-8 -*-
"""
step3_overlay.py  ——  砂金识别 · 第三步:证据叠加 + 地质规则

════════════════════════════════════════════════════════════════════════
两条并行产出,职责分明:
  A. 远景分图(prospectivity, 0–1)—— 仅用于"候选区内排序",非概率。
     默认用模糊γ叠加(MPM 标准无样本融合),等权、避免线性权重的冗余计数问题。
  B. 地质规则计数(rules_met)—— 真正定义靶区的依据。每条规则 = 一个可追溯的
     物理/地貌判据(V3 §6.6),"满足几条"决定置信度。

★ 开采红线:当前仅 4/6 规则可用(SAR/MNDWI 延后)。V3 §8 的"高置信"要求多源
  (细+中+粗)证据收敛,纯 DEM 达不到。故本步只产栅格,且在 config 标注
  n_active_rules=4 与 confidence_cap="Medium",第四步据此把置信度封顶在中等,
  绝不输出高置信。接上 SAR+MNDWI 后解封。

输入:
  02_evidence/gold_ev_{twi,palaeo,slope,flowacc}.tif   (归一化隶属度,叠加用)
  01_hydrology/hydro_{twi,slope_deg,flowacc,palaeo}.tif (原始物理值,规则阈值用)
产出(03_overlay/):
  gold_prospectivity.tif      远景分图(0–1)
  gold_rules_met.tif          满足规则数(0–4,uint8)
  rules/rule_r{1..4}_*.tif     单条规则布尔层(可追溯)
  gold_overlay_config.json     方法/γ/阈值/可用规则数/置信封顶
QC(05_qc/):  qc_prospectivity.png / qc_rules_met.png

运行:
    conda activate sierraleone
    python "D:/mineral exploration/02_scripts/step3_overlay.py"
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

IN_EV    = PROC / "gold" / "02_evidence"
IN_HYDRO = PROC / "gold" / "01_hydrology"
REF_PATH = PROC / "dem" / "dem_clip.tif"
BOUNDARY = PROC / "dem" / "dem_boundary.shp"

OUT_OV   = PROC / "gold" / "03_overlay"
OUT_RULE = OUT_OV / "rules"
OUT_QC   = PROC / "gold" / "05_qc"
for d in (OUT_OV, OUT_RULE, OUT_QC):
    d.mkdir(parents=True, exist_ok=True)

# ── 叠加方法 ──
METHOD = "fuzzy_gamma"     # "fuzzy_gamma"(默认,推荐) | "weighted"(线性,需在报告注明未校准)
GAMMA  = 0.90              # 模糊γ;0.8–0.95 之间,越大越偏向"多证据增强"
# 仅当 METHOD="weighted" 时使用(专家经验权重,未经样本校准):
WEIGHTS = {"twi": 0.22, "palaeo": 0.20, "slope": 0.16, "flowacc": 0.12}

# 参与叠加/规则的 4 个 DEM 证据(SAR/MNDWI 延后)
EV_LAYERS = ["twi", "palaeo", "slope", "flowacc"]

# ── 地质规则阈值(V3 §6.6,作用于原始物理值)──
RULE_TWI_MIN     = 8.0      # ① TWI > 8
RULE_SLOPE_MAX   = 3.0      # ② 坡度 < 3°
RULE_FLOWACC_MIN = 5000     # ③ 流量累积 > 5000 cells
RULE_PALAEO_PCT  = 80       # ④ 古河道响应 > AOI 内第 80 百分位
N_TOTAL_RULES    = 6        # 设计总规则数(含延后的 SAR/MNDWI)
CONFIDENCE_CAP   = "Medium" # 当前阶段置信封顶(纯 DEM)


def log(tag, msg):
    print(f"[{tag}] {msg}", flush=True)


# =============================================================================
# 2. 参考格网 / AOI / 对齐
# =============================================================================
def read_ref_profile(ref_path):
    with rasterio.open(ref_path) as src:
        prof = src.profile.copy()
        prof.update(count=1, dtype="float32", nodata=np.nan, compress="deflate")
    return prof


def aoi_inside_mask(boundary_path, ref_profile):
    gdf = gpd.read_file(boundary_path).to_crs(ref_profile["crs"])
    geoms = [(mapping(g), 1) for g in gdf.geometry]
    mask = rasterize(geoms, out_shape=(ref_profile["height"], ref_profile["width"]),
                     transform=ref_profile["transform"], fill=0, dtype="uint8").astype(bool)
    log("AOI", f"边界内像元 {mask.sum():,} ({mask.mean()*100:.1f}%)")
    return mask


def read_aligned(path, ref_profile, resampling=Resampling.bilinear):
    dst = np.full((ref_profile["height"], ref_profile["width"]), np.nan, dtype="float32")
    with rasterio.open(path) as src:
        arr = src.read(1).astype("float32")
        if src.nodata is not None and not np.isnan(src.nodata):
            arr[arr == src.nodata] = np.nan
        reproject(source=arr, destination=dst,
                  src_transform=src.transform, src_crs=src.crs,
                  dst_transform=ref_profile["transform"], dst_crs=ref_profile["crs"],
                  resampling=resampling, src_nodata=np.nan, dst_nodata=np.nan)
    return dst


def save(arr, ref_profile, path, dtype="float32", nodata=np.nan):
    prof = ref_profile.copy()
    prof.update(dtype=dtype, nodata=nodata)
    with rasterio.open(path, "w", **prof) as dst:
        dst.write(arr.astype(dtype), 1)
    log("SAVE", path.relative_to(OUT_OV.parent) if OUT_OV.parent in path.parents else path.name)


# =============================================================================
# 3. 叠加
# =============================================================================
def fuzzy_gamma(members, inside, gamma):
    """模糊γ叠加:(代数和^γ) × (代数积^(1-γ))。members: list of 0–1 数组。"""
    mu = np.stack([np.where(inside & np.isfinite(m), np.clip(m, 0, 1), 0.0) for m in members], 0)
    prod = np.prod(mu, axis=0)
    asum = 1.0 - np.prod(1.0 - mu, axis=0)
    out = (asum ** gamma) * (prod ** (1.0 - gamma))
    out = out.astype("float32")
    out[~inside] = np.nan
    return out


def weighted_sum(members_dict, inside):
    """线性加权(权重归一化);仅在 METHOD='weighted' 时用。"""
    used = {k: WEIGHTS[k] for k in members_dict if k in WEIGHTS}
    s = sum(used.values()); used = {k: v / s for k, v in used.items()}
    shape = next(iter(members_dict.values())).shape
    out = np.zeros(shape, dtype="float32")
    for k, w in used.items():
        m = members_dict[k]
        out += np.where(inside & np.isfinite(m), np.clip(m, 0, 1), 0.0) * w
    out[~inside] = np.nan
    return out, used


# =============================================================================
# 4. 地质规则(原始物理值)
# =============================================================================
def build_rules(ref_profile, inside):
    twi   = read_aligned(IN_HYDRO / "hydro_twi.tif",       ref_profile)
    slope = read_aligned(IN_HYDRO / "hydro_slope_deg.tif", ref_profile)
    facc  = read_aligned(IN_HYDRO / "hydro_flowacc.tif",   ref_profile)
    pal   = read_aligned(IN_HYDRO / "hydro_palaeo.tif",    ref_profile)

    pal_thr = float(np.percentile(pal[inside & np.isfinite(pal)], RULE_PALAEO_PCT))

    rules = {
        "r1_twi":     (twi   > RULE_TWI_MIN),
        "r2_slope":   (slope < RULE_SLOPE_MAX),
        "r3_flowacc": (facc  > RULE_FLOWACC_MIN),
        "r4_palaeo":  (pal   > pal_thr),
        # r5_sar / r6_mndwi 延后,当前不计入
    }
    for k in rules:
        rules[k] = (rules[k] & inside).astype("uint8")

    rules_met = np.zeros(twi.shape, dtype="uint8")
    for k in rules:
        rules_met += rules[k]
    rules_met[~inside] = 0

    n_active = len(rules)
    log("RULES", f"可用规则 {n_active}/{N_TOTAL_RULES};AOI 内最高满足 "
                 f"{int(rules_met[inside].max())} 条;古河道阈值 P{RULE_PALAEO_PCT}={pal_thr:.3f}")
    for k in rules:
        cnt = int(rules[k][inside].sum())
        print(f"         {k:12s} 命中 {cnt:,} 像元 ({cnt/inside.sum()*100:.1f}%)")
    return rules, rules_met, n_active, pal_thr


def qc_png(arr, title, path, cmap="viridis", vmin=None, vmax=None, discrete=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    v = arr[np.isfinite(arr)]
    if v.size == 0:
        return
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(arr, cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_title(title); ax.axis("off")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    if discrete:
        cb.set_ticks(range(int(np.nanmax(arr)) + 1))
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
    log("QC", path.name)


# =============================================================================
# 5. 主流程
# =============================================================================
def main():
    print("=" * 72)
    print(f"砂金识别 · 第三步:叠加({METHOD}) + 地质规则")
    print("=" * 72)

    ref = read_ref_profile(REF_PATH)
    inside = aoi_inside_mask(BOUNDARY, ref)

    # ── A. 远景分图 ──
    ev = {}
    for name in EV_LAYERS:
        p = IN_EV / f"gold_ev_{name}.tif"
        if not p.exists():
            log("WARN", f"缺少 {p.name}");  continue
        with rasterio.open(p) as s:
            ev[name] = s.read(1).astype("float32")

    if METHOD == "fuzzy_gamma":
        prospect = fuzzy_gamma([ev[k] for k in EV_LAYERS if k in ev], inside, GAMMA)
        method_info = {"method": "fuzzy_gamma", "gamma": GAMMA, "layers": list(ev.keys())}
    else:
        prospect, used = weighted_sum(ev, inside)
        method_info = {"method": "weighted", "weights_normalized": used,
                       "note": "expert weights, NOT sample-calibrated"}
    save(prospect, ref, OUT_OV / "gold_prospectivity.tif")

    # ── B. 地质规则 ──
    rules, rules_met, n_active, pal_thr = build_rules(ref, inside)
    save(rules_met, ref, OUT_OV / "gold_rules_met.tif", dtype="uint8", nodata=0)
    for k, m in rules.items():
        save(m, ref, OUT_RULE / f"rule_{k}.tif", dtype="uint8", nodata=0)

    # ── 配置/报告(供第四步读取)──
    config = {
        "overlay": method_info,
        "rules": {
            "active": list(rules.keys()), "n_active": n_active,
            "n_total_design": N_TOTAL_RULES,
            "thresholds": {"twi_min": RULE_TWI_MIN, "slope_max_deg": RULE_SLOPE_MAX,
                           "flowacc_min_cells": RULE_FLOWACC_MIN,
                           "palaeo_pct": RULE_PALAEO_PCT, "palaeo_thr_value": pal_thr},
            "deferred": ["r5_sar", "r6_mndwi"],
        },
        "confidence_cap": CONFIDENCE_CAP,
        "stage_note": ("DEM-only preliminary. High confidence requires multi-source "
                       "convergence (V3 §8); SAR + MNDWI pending. Step 4 must cap at Medium."),
    }
    (OUT_OV / "gold_overlay_config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    log("REPORT", "gold_overlay_config.json")

    # ── QC ──
    qc_png(prospect, f"Gold prospectivity ({METHOD}, 0-1)", OUT_QC / "qc_prospectivity.png", "viridis")
    rm = rules_met.astype("float32"); rm[~inside] = np.nan
    qc_png(rm, f"Rules met (0-{n_active}, {n_active}/{N_TOTAL_RULES} active)",
           OUT_QC / "qc_rules_met.png", "YlOrRd", vmin=0, vmax=n_active, discrete=True)

    print("\n" + "=" * 72)
    print(f"✅ 第三步完成。叠加+规则 → {OUT_OV}")
    print(f"   远景分图:gold_prospectivity.tif(仅排序用,非概率)")
    print(f"   规则计数:gold_rules_met.tif(0–{n_active};当前 {n_active}/{N_TOTAL_RULES} 规则可用)")
    print("\n请目检验证:")
    print("  · qc_prospectivity:高值是否集中在主干河道/低地汇水带,而非山脊")
    print("  · qc_rules_met:满足 3–4 条的像元是否沿河道呈带状(这些将成为候选靶区)")
    print(f"\n⚠ 当前为纯 DEM 阶段,置信度将在第四步封顶为 '{CONFIDENCE_CAP}';")
    print("   接上 SAR+MNDWI(共 6 条规则)后方可解封高置信。")
    print("   确认无误后进入第四步(矢量化 + 置信度 + 排序 + 导出 SHP/KMZ → 04_targets)。")
    print("=" * 72)


if __name__ == "__main__":
    main()