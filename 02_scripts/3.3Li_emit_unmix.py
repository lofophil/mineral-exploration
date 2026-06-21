# -*- coding: utf-8 -*-
"""
3.3Li_emit_unmix.py —— EMIT 重模块光谱证据（Li 线，方案②第二段）

模块（沿用 3.2 的 NDVI<0.6 掩膜，保持空间一致）
  A) MNF 变换    噪声白化+降维（噪声协方差从全场相邻像元差分估计，与地表覆盖无关）
  B) MTMF        Muscovite (Al-OH 弱信号)：MF score + infeasibility 双输出
  C) FCLS        8 端元全约束解混（ANC a>=0 + ASC Σa=1），取 4 个 Li 矿物丰度

输入
  01_data/processed/emit/emit_rfl_244bands_60m.tif   (244,H,W) float32 0-1, nodata=-9999
  01_data/processed/emit/emit_wavelengths.json
  03_processed_data/emit/endmembers_emit244.npz      E(8,244)/names/roles
  01_data/processed/dem/dem_boundary.geojson
输出  03_processed_data/emit/
  emit_MTMF_AlOH_LiPeg.tif / _infeas.tif
  emit_FCLS_<mineral>.tif (×8) · emit_FCLS_Li_ore.tif (Spodumene+Lepidolite) · emit_FCLS_RMSE.tif
  emit_unmix_manifest.json

运行
  conda run -n sierraleone python "D:/mineral exploration/02_scripts/3.3Li_emit_unmix.py"
"""

from pathlib import Path
import json
import warnings
import numpy as np
import rasterio
from rasterio.features import geometry_mask
import geopandas as gpd
from scipy.optimize import nnls
from joblib import Parallel, delayed

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ═══════════════════════════════════════════════════════════════════════════
# 0. 路径与参数
# ═══════════════════════════════════════════════════════════════════════════
ROOT      = Path("D:/mineral exploration")
CUBE_TIF  = ROOT / "01_data/processed/emit/emit_rfl_244bands_60m.tif"
WL_JSON   = ROOT / "01_data/processed/emit/emit_wavelengths.json"
ENDMEMBER = ROOT / "03_processed_data/emit/endmembers_emit244.npz"
BOUNDARY  = ROOT / "01_data/processed/dem/dem_boundary.geojson"
OUT_DIR   = ROOT / "03_processed_data/emit"
QC_DIR    = ROOT / "04_reports/li"

NODATA          = -9999.0
CLOUD_REFL_MAX  = 0.60
NDVI_THRESHOLD  = 0.60          # 与 3.2 一致
EPS             = 1e-9

MNF_K           = 25            # MNF 保留分量数（MTMF 在此空间运算）
NOISE_SAMPLE    = 200_000       # 估噪声协方差的相邻像元对采样数
COV_REG         = 1e-6          # 协方差对角正则
FCLS_ASC_DELTA  = 30.0          # 和为一约束权重（越大越强制 Σa=1）
N_JOBS          = 32            # NNLS 并行核数

MTMF_TARGET     = "Muscovite"   # Al-OH 2200 弱信号目标端元
LI_MINERALS     = ["Muscovite", "Spodumene", "Lepidolite", "Cookeite"]


# ═══════════════════════════════════════════════════════════════════════════
# 1. I/O 与掩膜（与 3.2 完全一致）
# ═══════════════════════════════════════════════════════════════════════════
def load_cube():
    with rasterio.open(CUBE_TIF) as ds:
        cube = ds.read().astype(np.float32)
        cube[cube == ds.nodata] = np.nan
        profile, transform, crs = ds.profile, ds.transform, ds.crs
    wl = np.array(json.loads(WL_JSON.read_text(encoding="utf-8"))["wavelengths_nm"],
                  dtype=np.float64)
    assert cube.shape[0] == len(wl)
    print(f"[load] cube={cube.shape}  CRS={crs}")
    return cube, wl, profile, transform, crs


def load_endmembers():
    z = np.load(ENDMEMBER, allow_pickle=True)
    return z["E"].astype(np.float32), [str(n) for n in z["names"]], [str(r) for r in z["roles"]]


def snap(wl, t): return int(np.argmin(np.abs(wl - t)))


def build_valid(cube, wl, profile, transform, crs):
    gdf = gpd.read_file(BOUNDARY).to_crs(crs)
    inside = geometry_mask([g.__geo_interface__ for g in gdf.geometry],
                           (profile["height"], profile["width"]), transform=transform, invert=True)
    finite = np.all(np.isfinite(cube), axis=0)
    bright = np.nanmedian(cube[[snap(wl,450),snap(wl,550),snap(wl,650)]], axis=0) > CLOUD_REFL_MAX
    i660, i850 = snap(wl, 660), snap(wl, 850)
    ndvi = (cube[i850]-cube[i660])/(cube[i850]+cube[i660]+EPS)
    valid = finite & inside & (~bright) & (ndvi < NDVI_THRESHOLD)
    print(f"[mask] AOI={inside.sum():,}  NDVI<{NDVI_THRESHOLD} 可分析={int(valid.sum()):,} "
          f"({valid.sum()/max(inside.sum(),1)*100:.1f}% of AOI)")
    return valid, finite


def write_tif(name, arr, profile, manifest, role=None, target=None):
    p = profile.copy(); p.update(count=1, dtype="float32", nodata=NODATA, compress="deflate")
    out = np.where(np.isfinite(arr), arr, NODATA).astype(np.float32)
    with rasterio.open(OUT_DIR / f"{name}.tif", "w", **p) as ds:
        ds.write(out, 1)
    f = np.isfinite(arr)
    manifest[name] = {"role": role, "target": target,
                      "valid_pct": round(float(f.mean()*100), 2),
                      "vmin": round(float(np.nanmin(arr)),5) if f.any() else None,
                      "vmax": round(float(np.nanmax(arr)),5) if f.any() else None}


# ═══════════════════════════════════════════════════════════════════════════
# 2. MNF（噪声从全场估计 → 白化 → 信号 PCA → 单位方差缩放）
# ═══════════════════════════════════════════════════════════════════════════
def estimate_noise_cov(cube, finite, n_sample):
    rr, cc = np.where(finite[:, :-1] & finite[:, 1:])      # 水平相邻且都有效
    if len(rr) > n_sample:
        sel = np.random.default_rng(0).choice(len(rr), n_sample, replace=False)
        rr, cc = rr[sel], cc[sel]
    d = (cube[:, rr, cc] - cube[:, rr, cc+1]).T            # (n,244) 相邻差
    return np.cov(d, rowvar=False) / 2.0                   # Var(a-b)=2σ²


def mnf_fit(cube, wl, valid, finite, k):
    B = cube.shape[0]
    Sn = estimate_noise_cov(cube, finite, NOISE_SAMPLE) + COV_REG*np.eye(B)
    wN, UN = np.linalg.eigh(Sn)
    W = UN @ np.diag(1.0/np.sqrt(np.maximum(wN, EPS))) @ UN.T   # 噪声白化矩阵
    Xv = cube[:, valid].T
    mu = Xv.mean(0)
    Xw = (Xv - mu) @ W
    ws, Vs = np.linalg.eigh(np.cov(Xw, rowvar=False))
    order = np.argsort(ws)[::-1][:k]                            # SNR 降序取前 k
    # 单位方差缩放：使 MNF 分量方差=1，infeasibility 即 sigma 单位
    T = (W @ Vs[:, order]) / np.sqrt(np.maximum(ws[order], EPS))
    Y = (Xv - mu) @ T
    print(f"[MNF] 保留 {k} 分量（SNR 降序，单位方差）")
    return Y, T, mu


# ═══════════════════════════════════════════════════════════════════════════
# 3. MTMF（MF score + infeasibility）
# ═══════════════════════════════════════════════════════════════════════════
def mtmf(Y, T, mu, e):
    t = (e - mu) @ T                                        # 端元投到 MNF 空间
    muY = Y.mean(0)
    dt = t - muY
    denom = float(dt @ dt) + EPS
    d = Y - muY
    mf = (d @ dt) / denom
    resid = d - np.outer(mf, dt)
    infeas = np.sqrt((resid*resid).sum(1))                 # sigma 单位
    return mf.astype(np.float32), infeas.astype(np.float32)


# ═══════════════════════════════════════════════════════════════════════════
# 4. FCLS（NNLS + ASC 增广，并行）
# ═══════════════════════════════════════════════════════════════════════════
def _chunk(Xa, Ea):
    return np.array([nnls(Ea, x)[0] for x in Xa], np.float32)


def fcls(Xv, E, delta, n_jobs):
    Ea = np.vstack([E.T, np.full((1, E.shape[0]), delta)]).astype(np.float64)   # (245,8)
    Xa = np.hstack([Xv, np.full((len(Xv), 1), delta)]).astype(np.float64)       # (n,245)
    chunks = np.array_split(np.arange(len(Xa)), n_jobs*4)
    res = Parallel(n_jobs=n_jobs)(delayed(_chunk)(Xa[c], Ea) for c in chunks)
    A = np.vstack(res)                                                          # (n,8) 丰度
    rmse = np.sqrt(((Xv - A @ E)**2).mean(1))
    return A, rmse.astype(np.float32)


# ═══════════════════════════════════════════════════════════════════════════
# 主流程
# ═══════════════════════════════════════════════════════════════════════════
def main():
    print("=" * 72); print("3.3  EMIT 重模块（MNF / MTMF / FCLS）"); print("=" * 72)
    OUT_DIR.mkdir(parents=True, exist_ok=True); QC_DIR.mkdir(parents=True, exist_ok=True)

    cube, wl, profile, transform, crs = load_cube()
    E, names, roles = load_endmembers()
    valid, finite = build_valid(cube, wl, profile, transform, crs)
    if valid.sum() < 500:
        raise RuntimeError("可分析像元过少，无法稳健估计协方差。")
    manifest = {}

    # ── A) MNF ───────────────────────────────────────────────────────────
    Y, T, mu = mnf_fit(cube, wl, valid, finite, MNF_K)

    # ── B) MTMF (Muscovite) ──────────────────────────────────────────────
    print("\n[MTMF] target =", MTMF_TARGET)
    e = E[names.index(MTMF_TARGET)]
    mf, infeas = mtmf(Y, T, mu, e)
    mf_full = np.full(valid.shape, np.nan, np.float32); mf_full[valid] = mf
    if_full = np.full(valid.shape, np.nan, np.float32); if_full[valid] = infeas
    print(f"  MF  P95={np.percentile(mf,95):+.3f}  (>0 偏向目标)")
    print(f"  infeas median={np.median(infeas):.2f} sigma (越低越可信)")
    write_tif("emit_MTMF_AlOH_LiPeg", mf_full, profile, manifest, "li", "Li_Pegmatite")
    write_tif("emit_MTMF_AlOH_LiPeg_infeas", if_full, profile, manifest, "li", "Li_Pegmatite")

    # ── C) FCLS ──────────────────────────────────────────────────────────
    print(f"\n[FCLS] {int(valid.sum()):,} 像元 × {len(names)} 端元（{N_JOBS} 核）...")
    Xv = cube[:, valid].T
    A, rmse = fcls(Xv, E, FCLS_ASC_DELTA, N_JOBS)
    asc = A.sum(1)
    print(f"  ASC 闭合 Σa: mean={asc.mean():.3f} std={asc.std():.3f} (应≈1.0)")
    print(f"  重建 RMSE median={np.median(rmse):.4f}")
    for i, nm in enumerate(names):
        out = np.full(valid.shape, np.nan, np.float32); out[valid] = A[:, i]
        write_tif(f"emit_FCLS_{nm}", out, profile, manifest, roles[i], nm)
        tag = " [Li]" if nm in LI_MINERALS else ""
        print(f"  FCLS_{nm:11s} P95={np.percentile(A[:,i],95):.3f}{tag}")
    # Li 直接矿石丰度（Spodumene+Lepidolite，对应 §6.6 规则①）
    ore = A[:, names.index("Spodumene")] + A[:, names.index("Lepidolite")]
    ore_full = np.full(valid.shape, np.nan, np.float32); ore_full[valid] = ore
    write_tif("emit_FCLS_Li_ore", ore_full, profile, manifest, "li", "Li_Pegmatite")
    rmse_full = np.full(valid.shape, np.nan, np.float32); rmse_full[valid] = rmse
    write_tif("emit_FCLS_RMSE", rmse_full, profile, manifest, "qc", "All")

    QC_DIR.joinpath("emit_unmix_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "=" * 72)
    print(f"OK  产出 {len(manifest)} 层 -> {OUT_DIR}")
    print("    核对: ASC≈1.0 / RMSE 合理 / MTMF infeas 不过大；通过后 Li 的 EMIT 证据齐全")
    print("    下一步 3.4: S2 指数(Silica/Fe_oxide/Laterite)")
    print("=" * 72)


if __name__ == "__main__":
    main()
