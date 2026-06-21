# -*- coding: utf-8 -*-
"""
3.2Li_emit_spectral.py —— EMIT 轻模块光谱证据（Li 线，方案②第一段）
                          【v2：加 NDVI<0.4 植被掩膜，修正波长闸门】

模块
  0) NDVI 植被掩膜  矿物证据只在裸露/稀疏植被像元(NDVI<0.4)上计算，密植被置 NoData
  1) BD_AlOH_2200   三点连续统去除（确定性）
  2) Crosta PC-Li   诊断波段定向 PCA；自动选与 BD 相关性最高的 PC 并定向为正
  3) SAM+Pearson    对 8 端元算 60:40 加权相似度

波长有效性判定：红边自检 R(850)>R(660) + 三点 snap 容差（不再用 BD 正负判定）

输入
  01_data/processed/emit/emit_rfl_244bands_60m.tif   (244,H,W) float32 0-1, nodata=-9999
  01_data/processed/emit/emit_wavelengths.json       键 wavelengths_nm
  03_processed_data/emit/endmembers_emit244.npz      E(8,244)/names/roles
  01_data/processed/dem/dem_boundary.geojson         AOI 边界
输出  03_processed_data/emit/
  emit_NDVI.tif · emit_BD_AlOH_2200.tif · emit_PC_Li.tif · emit_SAM_<mineral>.tif(×8)
  emit_spectral_manifest.json
  （60m 原生格网，与立方体同 transform/CRS，NoData=-9999；上采样到 10m 留到 3.5）

运行
  conda run -n sierraleone python "D:/mineral exploration/02_scripts/3.2Li_emit_spectral.py"
"""

from pathlib import Path
import json
import warnings
import numpy as np
import rasterio
from rasterio.features import geometry_mask
import geopandas as gpd

warnings.filterwarnings("ignore", category=RuntimeWarning)   # 屏蔽 All-NaN slice 等无害告警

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
CLOUD_REFL_MAX  = 0.60          # 反射率>0.6 视为残云/亮目标
NDVI_THRESHOLD  = 0.60          # NDVI<阈值 视为裸露/稀疏植被基质，纳入分析
SNAP_TOL_NM     = 15.0          # 波段 snap 容差（超出视为落入水汽缺口）
EPS             = 1e-9

CROSTA_BANDS_NM = [1650, 2150, 2200, 2250]      # 避开水汽缺口 1340-1460 / 1790-1970
BD_CENTER, BD_LEFT, BD_RIGHT = 2200, 2120, 2280


# ═══════════════════════════════════════════════════════════════════════════
# 1. I/O
# ═══════════════════════════════════════════════════════════════════════════
def load_cube():
    with rasterio.open(CUBE_TIF) as ds:
        cube = ds.read().astype(np.float32)
        cube[cube == ds.nodata] = np.nan
        profile, transform, crs = ds.profile, ds.transform, ds.crs
    wl = np.array(json.loads(WL_JSON.read_text(encoding="utf-8"))["wavelengths_nm"],
                  dtype=np.float64)
    assert cube.shape[0] == len(wl), f"波段数{cube.shape[0]} != 波长数{len(wl)}"
    print(f"[load] cube={cube.shape}  波长 {wl.min():.0f}-{wl.max():.0f}nm  CRS={crs}")
    return cube, wl, profile, transform, crs


def load_endmembers():
    z = np.load(ENDMEMBER, allow_pickle=True)
    E = z["E"].astype(np.float32)
    names = [str(n) for n in z["names"]]
    roles = [str(r) for r in z["roles"]]
    print(f"[endmember] {len(names)}: {names}")
    return E, names, roles


def aoi_mask(profile, transform, crs):
    gdf = gpd.read_file(BOUNDARY).to_crs(crs)
    geom = [g.__geo_interface__ for g in gdf.geometry]
    return geometry_mask(geom, (profile["height"], profile["width"]),
                         transform=transform, invert=True)


def snap(wl, target):
    i = int(np.argmin(np.abs(wl - target)))
    return i if abs(wl[i] - target) <= SNAP_TOL_NM else None


def write_tif(name, arr, profile, manifest, role=None, target=None):
    p = profile.copy()
    p.update(count=1, dtype="float32", nodata=NODATA, compress="deflate")
    out = np.where(np.isfinite(arr), arr, NODATA).astype(np.float32)
    with rasterio.open(OUT_DIR / f"{name}.tif", "w", **p) as ds:
        ds.write(out, 1)
    finite = np.isfinite(arr)
    manifest[name] = {"role": role, "target": target,
                      "valid_pct": round(float(finite.mean()*100), 2),
                      "vmin": round(float(np.nanmin(arr)), 5) if finite.any() else None,
                      "vmax": round(float(np.nanmax(arr)), 5) if finite.any() else None}


# ═══════════════════════════════════════════════════════════════════════════
# 2. 算法
# ═══════════════════════════════════════════════════════════════════════════
def band_depth(cube, wl, c_nm, l_nm, r_nm):
    ci, li, ri = snap(wl, c_nm), snap(wl, l_nm), snap(wl, r_nm)
    if None in (ci, li, ri):
        raise RuntimeError(f"BD 波段 snap 失败: {c_nm}/{l_nm}/{r_nm}")
    Rc, Rl, Rr = cube[ci], cube[li], cube[ri]
    frac = (wl[ci]-wl[li])/(wl[ri]-wl[li]+EPS)
    cont = Rl + (Rr-Rl)*frac
    return (1.0 - Rc/np.where(cont > EPS, cont, np.nan)).astype(np.float32), (ci, li, ri)


def crosta_pc_li(cube, wl, valid, bands_nm, bd_layer):
    idx = [snap(wl, b) for b in bands_nm]
    if None in idx:
        raise RuntimeError(f"Crosta 波段 snap 失败: {bands_nm}")
    X = np.stack([cube[i][valid] for i in idx], axis=1)
    Xz = (X - X.mean(0)) / (X.std(0) + EPS)
    eva, eve = np.linalg.eigh(np.cov(Xz.T))
    pcs = Xz @ eve
    bd = bd_layer[valid]
    cors = [abs(np.corrcoef(pcs[:, k], bd)[0, 1]) for k in range(pcs.shape[1])]
    k = int(np.nanargmax(cors))
    pc = pcs[:, k]
    if np.corrcoef(pc, bd)[0, 1] < 0:
        pc = -pc
    out = np.full(valid.shape, np.nan, np.float32); out[valid] = pc
    return out, k, float(cors[k])


def sam_pearson(X, e):
    cos = (X @ e) / (np.linalg.norm(X, axis=1) * np.linalg.norm(e) + EPS)
    sam_sim = 1.0 - np.arccos(np.clip(cos, -1, 1)) / (np.pi/2)
    Xc = X - X.mean(1, keepdims=True); ec = e - e.mean()
    pear = (Xc @ ec) / (np.linalg.norm(Xc, axis=1) * np.linalg.norm(ec) + EPS)
    return (0.6*sam_sim + 0.4*np.clip(pear, 0, 1)).astype(np.float32)


# ═══════════════════════════════════════════════════════════════════════════
# 主流程
# ═══════════════════════════════════════════════════════════════════════════
def main():
    print("=" * 72); print("3.2  EMIT 轻模块光谱证据（v2: +NDVI 掩膜）"); print("=" * 72)
    OUT_DIR.mkdir(parents=True, exist_ok=True); QC_DIR.mkdir(parents=True, exist_ok=True)

    cube, wl, profile, transform, crs = load_cube()
    E, names, roles = load_endmembers()
    inside = aoi_mask(profile, transform, crs)

    # ── 基础有效掩膜：全波段有限 ∩ AOI ∩ 非残云 ──────────────────────────
    finite = np.all(np.isfinite(cube), axis=0)
    vis = [i for i in (snap(wl, 450), snap(wl, 550), snap(wl, 650)) if i is not None]
    bright = np.nanmedian(cube[vis], axis=0) > CLOUD_REFL_MAX
    base_valid = finite & inside & (~bright)

    # ── 波长顺序自检（在含植被的基础有效区上做）─────────────────────────
    i660, i850 = snap(wl, 660), snap(wl, 850)
    r660, r850 = np.nanmean(cube[i660][base_valid]), np.nanmean(cube[i850][base_valid])
    redge = "PASS(波段顺序正确)" if r850 > r660 else "CHECK(疑波段顺序错乱)"
    print(f"[红边自检] R660={r660:.4f} R850={r850:.4f} -> {redge}")

    # ── NDVI + 植被掩膜 ──────────────────────────────────────────────────
    ndvi = (cube[i850] - cube[i660]) / (cube[i850] + cube[i660] + EPS)
    ndvi[~base_valid] = np.nan
    print("[NDVI 阈值面积对照]")
    for t in (0.3, 0.4, 0.5):
        cnt = int((base_valid & (ndvi < t)).sum())
        print(f"  NDVI<{t}: 保留 {cnt:,} 像元 ({cnt/max(inside.sum(),1)*100:.1f}% of AOI)")
    valid = base_valid & (ndvi < NDVI_THRESHOLD)
    print(f"[采用 NDVI<{NDVI_THRESHOLD}] 可分析基质 = {int(valid.sum()):,} 像元 "
          f"({valid.sum()/max(inside.sum(),1)*100:.1f}% of AOI)")
    if valid.sum() < 1000:
        print("  [warn] 可分析像元过少，Li 光谱证据将非常稀疏（密植被主导，需依赖 SAR 构造线）")

    manifest = {}
    write_tif("emit_NDVI", ndvi, profile, manifest, "context", "All")

    # ── 1) BD_AlOH_2200 ──────────────────────────────────────────────────
    print("\n[1] BD_AlOH_2200")
    bd, (ci, li, ri) = band_depth(cube, wl, BD_CENTER, BD_LEFT, BD_RIGHT)
    bd[~valid] = np.nan
    bdv = bd[valid]
    snap_ok = all(abs(wl[x]-t) <= SNAP_TOL_NM for x, t in [(ci,2200),(li,2120),(ri,2280)])
    print(f"  snap: 2200->{wl[ci]:.1f} 2120->{wl[li]:.1f} 2280->{wl[ri]:.1f}nm  "
          f"({'容差内OK' if snap_ok else '超容差!'})")
    print(f"  分布(裸露基质): median={np.nanmedian(bdv):+.4f} "
          f"P95={np.nanpercentile(bdv,95):+.4f} 正吸收占比={np.mean(bdv>0)*100:.0f}%")
    wl_gate = "PASS" if (r850 > r660 and snap_ok) else "CHECK"
    print(f"  波长闸门(红边+snap): {wl_gate}")
    write_tif("emit_BD_AlOH_2200", bd, profile, manifest, "li", "Li_Pegmatite")

    # ── 2) Crosta PC-Li ──────────────────────────────────────────────────
    print("\n[2] Crosta PC-Li")
    pc_li, k, cor = crosta_pc_li(cube, wl, valid, CROSTA_BANDS_NM, bd)
    print(f"  选用 PC{k}（与 BD_AlOH_2200 |r|={cor:.3f}，已定向为正相关）")
    write_tif("emit_PC_Li", pc_li, profile, manifest, "li", "Li_Pegmatite")

    # ── 3) SAM + Pearson（8 端元）────────────────────────────────────────
    print("\n[3] SAM + Pearson（8 端元）")
    X = cube[:, valid].T
    for i, nm in enumerate(names):
        sim = sam_pearson(X, E[i])
        out = np.full(valid.shape, np.nan, np.float32); out[valid] = sim
        write_tif(f"emit_SAM_{nm}", out, profile, manifest, roles[i], nm)
        print(f"  SAM_{nm:11s} P95={np.nanpercentile(sim,95):.3f}")

    QC_DIR.joinpath("emit_spectral_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "=" * 72)
    print(f"OK  产出 {len(manifest)} 层 -> {OUT_DIR}")
    print(f"    波长闸门={wl_gate}（红边{redge[:4]} + snap）；通过后进入 3.3（MNF/MTMF/FCLS）")
    print("=" * 72)


if __name__ == "__main__":
    main()