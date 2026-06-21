# -*- coding: utf-8 -*-
"""
3.6Li_overlay.py —— Li 多证据 Fuzzy-gamma 叠加（重分配权重 + NDVI降权 + Gibbsite排除）

输入证据层（全部对齐到 S2 10m 基准；EMIT 60m 上采样）
  03_processed_data/dem/      dem_lineament_density / dem_dist_to_lineament
  03_processed_data/indices/  s2_AlOH_clay_index / s2_Fe_oxide_index / s2_Laterite_Intensity / s2_NDVI
  03_processed_data/emit/     emit_BD_AlOH_2200 / emit_PC_Li / emit_MTMF_AlOH_LiPeg /
                              emit_FCLS_Li_ore / emit_FCLS_Gibbsite
输出  03_processed_data/model_outputs/
  favourability_Li.tif        最终 Li 有利度 (0-1)
  favourability_Li_raw.tif    NDVI/Gibbsite 处理前的 fuzzy 结果（对比）
  li_overlay_manifest.json

方法
  各层 P2–P98 归一化 → 反向层取 1-x → Fuzzy-gamma(γ=0.90) 加权组合
  → ×(1-k·NDVI) 植被降权 → ×(1-k·Gibbsite) 红土 Al-OH 排除

运行
  conda run -n sierraleone python "D:/mineral exploration/02_scripts/3.6Li_overlay.py"
"""

from pathlib import Path
import json
import warnings
import numpy as np
import rasterio
from rasterio.warp import reproject
from rasterio.enums import Resampling
from scipy.ndimage import binary_opening, label

warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT      = Path("D:/mineral exploration")
DEM_DIR   = ROOT / "03_processed_data/dem"
IDX_DIR   = ROOT / "03_processed_data/indices"
EMIT_DIR  = ROOT / "03_processed_data/emit"
HYDRO_DIR = ROOT / "01_data/processed/gold/01_hydrology"
S2_MOSAIC = ROOT / "01_data/processed/sentinel2/mosaic"
OUT_DIR   = ROOT / "03_processed_data/model_outputs"
QC_DIR    = ROOT / "04_reports/li"
NODATA    = -9999.0

GAMMA          = 0.60       # Fuzzy-gamma（0.9→0.6，减弱“任一层高就上位”的椒盐）
NDVI_WEIGHT    = 0.7        # 植被降权 k：final*=(1-k*NDVI_norm)
GIBBSITE_WEIGHT= 0.5        # 红土 Al-OH 排除 k
TWI_WEIGHT     = 0.6        # 低地降权 k：final*=(1-k*TWI_norm) 压河漫滩/河谷伪影

# 多源收敛门槛（V3 §8）：构造类 + 光谱类 至少各达标，单层高的不算
CONV_PCT        = 75        # 各证据“达标”分位阈值
CONV_MIN_GROUPS = 2         # 至少满足的证据组数
MORPH_OPEN_ITER = 1         # 形态学开运算迭代（去 1-2 像元碎斑）
MIN_BLOB_PX     = 100       # 最小连通域像元数（<此=碎噪，剔除）= 0.01 km²

# 证据层：(目录, 文件名, 权重, 是否反向, 收敛组)
EVIDENCE = [
    (DEM_DIR,  "dem_lineament_density",   0.30, False, "structure"),
    (DEM_DIR,  "dem_dist_to_lineament",   0.10, True , "structure"),
    (IDX_DIR,  "s2_AlOH_clay_index",      0.15, False, "spectral"),
    (EMIT_DIR, "emit_BD_AlOH_2200",       0.10, False, "spectral"),
    (EMIT_DIR, "emit_PC_Li",              0.08, False, "spectral"),
    (EMIT_DIR, "emit_MTMF_AlOH_LiPeg",    0.05, False, "spectral"),
    (EMIT_DIR, "emit_FCLS_Li_ore",        0.05, False, "spectral"),
    (IDX_DIR,  "s2_Fe_oxide_index",       0.04, True , "laterite"),
    (IDX_DIR,  "s2_Laterite_Intensity",   0.03, True , "laterite"),
]


# ═══════════════════════════════════════════════════════════════════════════
def ref_grid():
    hits = sorted(S2_MOSAIC.glob("s2_dry_median_10m*.tif"))
    with rasterio.open(hits[0]) as ds:
        return ds.profile.copy(), ds.transform, ds.crs, ds.width, ds.height


def read_aligned(path, tr, crs, W, H):
    dst = np.full((H, W), np.nan, np.float32)
    with rasterio.open(path) as ds:
        reproject(source=rasterio.band(ds, 1), destination=dst,
                  src_transform=ds.transform, src_crs=ds.crs,
                  dst_transform=tr, dst_crs=crs,
                  src_nodata=ds.nodata, dst_nodata=np.nan, resampling=Resampling.bilinear)
    return dst


def norm_p2p98(a, invert=False):
    v = a[np.isfinite(a)]
    if v.size == 0:
        return a
    lo, hi = np.nanpercentile(v, [2, 98])
    if hi <= lo:
        out = np.zeros_like(a)
    else:
        out = np.clip((a - lo) / (hi - lo), 0, 1)
    out = (1.0 - out) if invert else out
    out[~np.isfinite(a)] = np.nan
    return out.astype(np.float32)


def main():
    print("="*72); print("3.6  Li 多证据 Fuzzy-gamma 叠加"); print("="*72)
    OUT_DIR.mkdir(parents=True, exist_ok=True); QC_DIR.mkdir(parents=True, exist_ok=True)

    profile, tr, crs, W, H = ref_grid()
    print(f"[grid] 基准 10m  {W}x{H}\n[读取+归一化证据层]")

    layers, weights, groups, manifest = [], [], {}, {"gamma": GAMMA, "evidence": {}}
    wsum = 0.0
    for d, name, w, inv, grp in EVIDENCE:
        path = d / f"{name}.tif"
        if not path.exists():
            print(f"  [跳过] {name} 不存在"); continue
        arr = norm_p2p98(read_aligned(path, tr, crs, W, H), invert=inv)
        layers.append(arr); weights.append(w)
        groups.setdefault(grp, []).append(arr)
        manifest["evidence"][name] = {"weight": w, "invert": inv, "group": grp}
        print(f"  {name:24s} w={w:.2f} [{grp}]{' 反向' if inv else ''}")
    weights = np.array(weights) / wsum if (wsum := sum(weights)) else np.array(weights)

    # ── Fuzzy-gamma：γ-加权几何 ───────────────────────────────────────
    # fuzzy_and = ∏ xi^wi ; fuzzy_or = 1-∏(1-xi)^wi ; gamma = or^γ * and^(1-γ)
    valid = np.all([np.isfinite(l) for l in layers], axis=0)
    stack = np.stack([np.where(np.isfinite(l), l, 0) for l in layers])  # (n,H,W)
    wcol = weights[:, None, None]
    fuzzy_and = np.prod(np.power(np.clip(stack, 1e-6, 1), wcol), axis=0)
    fuzzy_or  = 1.0 - np.prod(np.power(np.clip(1-stack, 1e-6, 1), wcol), axis=0)
    fuzzy = (np.power(fuzzy_or, GAMMA) * np.power(fuzzy_and, 1-GAMMA)).astype(np.float32)
    fuzzy[~valid] = np.nan
    print(f"\n[Fuzzy-gamma γ={GAMMA}] P95={np.nanpercentile(fuzzy,95):.3f}")

    # ── 后处理1：连续降权（NDVI 植被 / Gibbsite 红土 / TWI 低地）──────────
    final = fuzzy.copy()
    ndvi_n = norm_p2p98(read_aligned(IDX_DIR/"s2_NDVI.tif", tr, crs, W, H))
    final *= (1.0 - NDVI_WEIGHT * np.where(np.isfinite(ndvi_n), ndvi_n, 0))
    print(f"[NDVI 降权 k={NDVI_WEIGHT}]")
    gib_path = EMIT_DIR/"emit_FCLS_Gibbsite.tif"
    if gib_path.exists():
        gib_n = norm_p2p98(read_aligned(gib_path, tr, crs, W, H))
        final *= (1.0 - GIBBSITE_WEIGHT * np.where(np.isfinite(gib_n), gib_n, 0))
        print(f"[Gibbsite 排除 k={GIBBSITE_WEIGHT}]")
    twi_path = HYDRO_DIR/"hydro_twi.tif"
    if twi_path.exists():
        twi_n = norm_p2p98(read_aligned(twi_path, tr, crs, W, H))
        final *= (1.0 - TWI_WEIGHT * np.where(np.isfinite(twi_n), twi_n, 0))
        print(f"[TWI 低地降权 k={TWI_WEIGHT}] 压河漫滩/河谷伪影")
    final = final.astype(np.float32); final[~valid] = np.nan

    # ── 后处理2：多源收敛门槛（V3 §8）──────────────────────────────────
    # 每组取组内最大归一化值；该组>CONV_PCT 分位 视为该组“达标”；要求≥CONV_MIN_GROUPS 组
    print(f"[收敛门槛] ≥{CONV_MIN_GROUPS} 类证据达标(>P{CONV_PCT})")
    group_hit = np.zeros((H, W), np.int16)
    for grp, arrs in groups.items():
        gmax = np.nanmax(np.stack(arrs), axis=0)
        thr = np.nanpercentile(gmax[valid], CONV_PCT)
        group_hit += (np.where(np.isfinite(gmax), gmax, 0) >= thr).astype(np.int16)
    converge = group_hit >= CONV_MIN_GROUPS
    final = np.where(converge, final, 0).astype(np.float32)
    final[~valid] = np.nan

    # ── 后处理3：形态学去碎噪（开运算 + 最小连通域）────────────────────
    cand = np.isfinite(final) & (final > np.nanpercentile(final[valid], 90))
    cand = binary_opening(cand, iterations=MORPH_OPEN_ITER)
    lab, n = label(cand)
    sizes = np.bincount(lab.ravel())
    small = np.isin(lab, np.where(sizes < MIN_BLOB_PX)[0]) & (lab > 0)
    # 仅在“候选高值且属于小碎斑”处清零，保留成团大斑
    final = np.where(small, final*0.3, final).astype(np.float32)  # 碎斑降权而非硬删
    print(f"[去碎噪] 连通域 {n} 个，<{MIN_BLOB_PX}px 碎斑降权")
    final[~valid] = np.nan

    # ── 写出 ───────────────────────────────────────────────────────────
    def w(name, arr):
        p = profile.copy(); p.update(count=1, dtype="float32", nodata=NODATA,
                                     compress="deflate", predictor=2, tiled=True,
                                     blockxsize=256, blockysize=256)
        with rasterio.open(OUT_DIR/f"{name}.tif", "w", **p) as ds:
            ds.write(np.where(np.isfinite(arr), arr, NODATA).astype("float32"), 1)
    w("favourability_Li_raw", fuzzy)
    w("favourability_Li", final)
    manifest["ndvi_weight"] = NDVI_WEIGHT
    manifest["gibbsite_weight"] = GIBBSITE_WEIGHT
    manifest["twi_weight"] = TWI_WEIGHT
    manifest["convergence"] = {"pct": CONV_PCT, "min_groups": CONV_MIN_GROUPS}
    manifest["min_blob_px"] = MIN_BLOB_PX
    manifest["final_P50"] = round(float(np.nanpercentile(final,50)),4)
    manifest["final_P90"] = round(float(np.nanpercentile(final,90)),4)
    manifest["final_P95"] = round(float(np.nanpercentile(final,95)),4)
    manifest["final_P99"] = round(float(np.nanpercentile(final,99)),4)
    QC_DIR.joinpath("li_overlay_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n[最终有利度 favourability_Li 分位]")
    for p in (50, 75, 90, 95, 99):
        print(f"  P{p} = {np.nanpercentile(final,p):.4f}")
    print("\n" + "="*72)
    print(f"OK  -> {OUT_DIR}/favourability_Li.tif")
    print("    下一步 3.7: 地质规则(§6.6)+ 靶区提取(§7.2)+ 置信度分级")
    print("="*72)


if __name__ == "__main__":
    main()