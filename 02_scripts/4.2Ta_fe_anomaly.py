# -*- coding: utf-8 -*-
"""
4.2Ta_fe_anomaly.py  —  P2 Coltan/Ta-Nb 方案 A：真·环形窗口 Local-RX 局部 Fe 异常

功能：
1. 读 6 层 Fe 证据，全部上采样对齐到 S2 10m 基准网格：
   [0] emit_FCLS_Goethite   (EMIT 60m, 红土背景丰度 → 仅作原料)
   [1] emit_FCLS_Hematite    (EMIT 60m, 同上)
   [2] emit_SAM_Goethite     (EMIT 60m, 角度相似度)
   [3] ta_s2_fe_oxide        (S2 10m, B4/B2)         ← 4.1 产出
   [4] ta_s2_gossan          (S2 10m, B4²/(B3·B2))   ← 4.1 产出
   [5] ta_s2_br_swir1_blue   (S2 10m, B11/B2)        ← 4.1 产出
2. NDVI<0.6 裸露基质掩膜（铁律5）
3. 真·环形窗口 Local-RX：逐像元在 inner/outer 环内现算局部 μ、Σ，
   RX(x)=(x−μ_local)ᵀ Σ_local⁻¹ (x−μ_local)（环统计经环形卷积高效实现，数学等价真窗口）
4. 方向门控：仅保留 Fe 正异常（Fe 波段高于局部均值），剔除 Fe 亏损异常（石英/水/阴影）
5. 输出 Fe 异常度（0–1，10m）作为方案 A 证据层 → ta_fe_anomaly_localrx.tif

⚠️ 第一铁律（红土 Fe 假阳性）：
   FCLS_Goethite/Hematite 在 Li 线里 role='background'（红土背景图）。本脚本【绝不】直接用其原值，
   只把它们当 Local-RX 输入原料；区域红土背景经局部异常化被压低，pegmatite 局部铁染被提出。

注意：
- 基准网格 = S2 10m mosaic（11082×8910）；EMIT 60m 层【上采样】对齐（coarse→fine，允许）。
- 环统计用全图邻域；Mahalanobis 仅在裸露基质有效像元（~8.4% AOI）上求解，大幅降算量。
- ArcGIS 文件锁：重跑前先移除同名图层。成果 tif 不进 git。
"""

from pathlib import Path
from glob import glob
import itertools
import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling
from scipy.ndimage import uniform_filter
from scipy.signal import fftconvolve
from scipy import fft as sfft


# =========================================================
# 1. 项目路径
# =========================================================

PROJECT_ROOT = Path(r"D:\mineral exploration")
PROC = PROJECT_ROOT / "03_processed_data"
EMIT_DIR = PROC / "emit"
IDX_DIR = PROC / "indices"
S2_MOSAIC_DIR = PROJECT_ROOT / "01_data" / "processed" / "sentinel2" / "mosaic"
QC_DIR = PROJECT_ROOT / "04_reports" / "ta"
OUT_DIR = EMIT_DIR
QC_DIR.mkdir(parents=True, exist_ok=True)

S2_10M_GLOB = "s2_dry_median_10m*.tif"   # 基准网格 + NDVI 用 B04/B08

# 6 层输入（顺序固定，FE_POS_BAND_IDX 依赖此顺序）
LAYER_PATHS = [
    ("FCLS_Goethite",  EMIT_DIR / "emit_FCLS_Goethite.tif"),     # [0] 60m
    ("FCLS_Hematite",  EMIT_DIR / "emit_FCLS_Hematite.tif"),     # [1] 60m
    ("SAM_Goethite",   EMIT_DIR / "emit_SAM_Goethite.tif"),      # [2] 60m
    ("S2_FeOxide",     IDX_DIR / "ta_s2_fe_oxide.tif"),          # [3] 10m
    ("S2_Gossan",      IDX_DIR / "ta_s2_gossan.tif"),            # [4] 10m
    ("S2_BR_SWIR1Bl",  IDX_DIR / "ta_s2_br_swir1_blue.tif"),     # [5] 10m
]
N_BANDS = len(LAYER_PATHS)

OUT_FE_ANOMALY = OUT_DIR / "ta_fe_anomaly_localrx.tif"


# =========================================================
# 2. 可调参数（顶部暴露 + 范围 + 理由）
# =========================================================

# --- 环形窗口（核心可调）---
WINDOW_SHAPE = "ring"        # "ring"=真圆环(FFT)  |  "square"=方环(uniform_filter, 更快)
RX_INNER_RADIUS_M = 90       # 内环半径(m)，guard 排除目标自身污染背景。范围 60–150
RX_OUTER_RADIUS_M = 450      # 外环半径(m)，局部背景统计范围。范围 300–900
                             #   过大→退化全图阈值，红土压不住；过小→样本不足、统计不稳
TARGET_RES_M = 10

# --- 背景样本充足性 ---
N_MIN = 60                   # 环内有效背景像元数下限（须 > N_BANDS 才能求 Σ⁻¹）。范围 40–120
                             #   裸露基质仅 8.4%，森林边缘环内样本少→低于此值的像元判为"无法评估"

# --- 协方差正则（数值稳定，防奇异/共线）---
SHRINKAGE_LAMBDA = 0.05      # 向对角收缩：Σ_reg = Σ + λ·mean(diag(Σ))·I。范围 0.02–0.15

# --- 方向门控（仅保留 Fe 正异常）---
DIRECTIONAL_GATE = True      # True=剔除 Fe 亏损异常（石英/水/阴影）；False=标准双向 RX
FE_POS_BAND_IDX = [0, 1, 3]  # 高值=更富 Fe 的波段：Goethite/Hematite/S2_FeOxide
                             #   （SAM 是角度，低=匹配，符号相反，故不纳入门控）
FE_POS_MIN = 1               # 这些波段中至少几个高于局部均值才算"Fe 正异常"。范围 1–3

# --- 掩膜 ---
NDVI_VEG_THRESH = 0.6        # NDVI≥此值=密林，剔除。铁律5

# --- 归一化 ---
RX_CLIP_PCTL = (1, 99)       # RX(门控后)做 P1–P99 截断再 min-max → 0–1

# --- I/O ---
NODATA_OUT = np.float32(np.nan)
CRS_EXPECTED = "EPSG:32629"
SAVE_QC = True
FFT_WORKERS = -1             # FFT 并行核数，-1=全用（EPYC 9654 96核）


# =========================================================
# 3. 工具函数
# =========================================================

def _find_one(pat: str, base: Path) -> Path:
    hits = sorted(glob(str(base / pat)))
    if not hits:
        raise FileNotFoundError(f"未找到: {pat} @ {base}")
    if len(hits) > 1:
        raise RuntimeError(f"{pat} 命中多个，请收紧:\n  " + "\n  ".join(hits))
    return Path(hits[0])


def load_reference_grid(s2_10m: Path):
    """基准网格 (crs, transform, width, height, profile)。铁律1。"""
    with rasterio.open(s2_10m) as src:
        assert src.crs and src.crs.to_string() == CRS_EXPECTED, \
            f"CRS 不符: {s2_10m.name}={src.crs}"
        return dict(crs=src.crs, transform=src.transform,
                    width=src.width, height=src.height, profile=src.profile.copy())


def read_band_by_desc(path: Path, desc: str):
    """按 band description 读 1 个波段为 float32(NaN)。返回 (arr, src)。"""
    with rasterio.open(path) as src:
        descs = [(d or "").strip() for d in (src.descriptions or [])]
        bidx = None
        for i, d in enumerate(descs):
            if d == desc or d.lower() == desc.lower():
                bidx = i + 1
                break
        if bidx is None:
            raise KeyError(f"{path.name} 无波段 '{desc}'，可用 {src.descriptions}")
        arr = src.read(bidx).astype("float32")
        if src.nodata is not None:
            arr[arr == np.float32(src.nodata)] = np.nan
        meta = dict(crs=src.crs, transform=src.transform,
                    width=src.width, height=src.height)
    return arr, meta


def load_align(path: Path, ref, resampling=Resampling.bilinear):
    """读单波段栅格并上采样/重投影对齐到基准网格。EMIT: -9999→NaN。"""
    with rasterio.open(path) as src:
        assert src.crs and src.crs.to_string() == CRS_EXPECTED, \
            f"CRS 不符: {path.name}={src.crs}"
        arr = src.read(1).astype("float32")
        nod = src.nodata
        if nod is not None:
            arr[arr == np.float32(nod)] = np.nan
        arr[arr == -9999] = np.nan           # EMIT 约定（铁律2），双保险
        src_t, src_c = src.transform, src.crs
    same = (src.width == ref["width"] and src.height == ref["height"]
            and src_t == ref["transform"])
    if same:
        return arr
    dst = np.full((ref["height"], ref["width"]), np.nan, dtype="float32")
    reproject(arr, dst, src_transform=src_t, src_crs=src_c,
              dst_transform=ref["transform"], dst_crs=ref["crs"],
              src_nodata=np.nan, dst_nodata=np.nan, resampling=resampling)
    return dst


def compute_s2_ndvi(s2_10m: Path):
    """从 S2 10m 反射率算 NDVI=(B08−B04)/(B08+B04)。mosaic 已校正反射率。"""
    b8, _ = read_band_by_desc(s2_10m, "B08")
    b4, _ = read_band_by_desc(s2_10m, "B04")
    denom = (b8 + b4)
    ndvi = (b8 - b4) / np.where(np.abs(denom) < 1e-6, np.nan, denom)
    return ndvi.astype("float32")


# ----- 局部环形求和器（真窗口的高效实现） -----

def make_local_summer(ref, inner_px, outer_px, shape):
    """返回 ring_sum(arr): 对每像元在 [inner,outer] 环内求和（环外/界外计 0）。
    - shape='ring' : 真圆环 mask + FFT 卷积（数学等价逐像元环内统计）
    - shape='square': 方环 = box(outer) − box(inner)，用 uniform_filter（更快）
    所有均值/二阶矩都用同一 ring_sum 归一化 → 边界偏差在 μ=Σx/ΣN 中自动抵消。
    """
    if shape == "ring":
        R = outer_px
        yy, xx = np.ogrid[-R:R + 1, -R:R + 1]
        d2 = xx * xx + yy * yy
        kernel = ((d2 <= outer_px * outer_px) & (d2 > inner_px * inner_px)).astype("float32")

        def ring_sum(arr):
            with sfft.set_workers(FFT_WORKERS):
                return fftconvolve(arr, kernel, mode="same").astype("float32")
        return ring_sum

    elif shape == "square":
        def box_sum(arr, r):
            size = 2 * r + 1
            # uniform_filter(mode='constant',cval=0) 返回 窗口和/size² → ×size² 得零填充窗口和
            return (uniform_filter(arr, size=size, mode="constant", cval=0.0)
                    * (size * size)).astype("float32")

        def ring_sum(arr):
            return box_sum(arr, outer_px) - box_sum(arr, inner_px)
        return ring_sum
    else:
        raise ValueError(f"未知 WINDOW_SHAPE: {shape}")


def normalize01(arr, clip_pctl):
    v = arr[np.isfinite(arr)]
    if v.size == 0:
        raise ValueError("归一化输入全无效")
    lo, hi = np.nanpercentile(v, clip_pctl)
    if hi - lo < 1e-12:
        hi = lo + 1e-12
    out = np.clip((arr - lo) / (hi - lo), 0, 1).astype("float32")
    return out, (lo, hi)


def save_like(arr, ref, out_path: Path, name: str):
    profile = ref["profile"]
    profile.update(count=1, dtype="float32", nodata=float(NODATA_OUT),
                   compress="DEFLATE", predictor=3, tiled=True)
    with rasterio.open(out_path, "w", **profile) as dst:   # ⚠️ ArcGIS 先移除图层（铁律4）
        dst.write(arr, 1)
        dst.set_band_description(1, name)


# =========================================================
# 4. 主流程
# =========================================================

def main():
    s2_10m = _find_one(S2_10M_GLOB, S2_MOSAIC_DIR)
    ref = load_reference_grid(s2_10m)
    H, W = ref["height"], ref["width"]
    print(f"[4.2Ta] 基准网格 {W}×{H} @ {TARGET_RES_M}m, CRS={CRS_EXPECTED}")

    # --- 1) 读 6 层并对齐 10m ---
    stack = np.empty((N_BANDS, H, W), dtype="float32")
    for i, (name, p) in enumerate(LAYER_PATHS):
        stack[i] = load_align(p, ref)
        print(f"    层[{i}] {name:14s} ← {p.name}")

    # --- 2) 掩膜：裸露基质(NDVI<0.6) + 6 层均有效 ---
    ndvi = compute_s2_ndvi(s2_10m)
    bare = ndvi < NDVI_VEG_THRESH
    finite_all = np.all(np.isfinite(stack), axis=0)
    mask = (bare & finite_all).astype("float32")     # 1=可用背景/可评估像元
    n_mask = int(mask.sum())
    print(f"    裸露基质且 6 层有效像元: {n_mask:,} ({100*n_mask/(H*W):.2f}% AOI)")

    # --- 3) 全局标准化（仅用于数值条件，不改变 Mahalanobis 值）---
    means = np.array([np.nanmean(stack[i][mask > 0]) for i in range(N_BANDS)], "float32")
    stds = np.array([np.nanstd(stack[i][mask > 0]) + 1e-6 for i in range(N_BANDS)], "float32")
    Xz = (stack - means[:, None, None]) / stds[:, None, None]    # 标准化
    Xz_m = np.where(mask[None] > 0, Xz, 0.0).astype("float32")   # 无效处置 0，配合 mask 计数

    # --- 4) 环形局部统计：N、一阶 μ、二阶 M ---
    inner_px = max(1, int(round(RX_INNER_RADIUS_M / TARGET_RES_M)))
    outer_px = int(round(RX_OUTER_RADIUS_M / TARGET_RES_M))
    ring_sum = make_local_summer(ref, inner_px, outer_px, WINDOW_SHAPE)
    print(f"    环窗口 [{WINDOW_SHAPE}] inner={inner_px}px outer={outer_px}px")

    N = ring_sum(mask)                                   # 环内有效背景数
    N_safe = np.where(N < 1, np.nan, N)

    mu = np.empty((N_BANDS, H, W), "float32")            # 局部均值
    for i in range(N_BANDS):
        mu[i] = ring_sum(Xz_m[i]) / N_safe

    # 二阶矩 M_ij = ring_sum(xi·xj·m)/N  （21 个唯一对）
    pairs = list(itertools.combinations_with_replacement(range(N_BANDS), 2))
    Mmom = {}
    for (i, j) in pairs:
        Mmom[(i, j)] = ring_sum(Xz_m[i] * Xz_m[j]) / N_safe

    # --- 5) 只在可评估像元上解 Mahalanobis ---
    evalable = (mask > 0) & (N >= N_MIN)                 # 像元自身有效 + 背景样本充足
    idx = np.where(evalable.ravel())[0]
    nv = idx.size
    print(f"    可评估像元（背景≥{N_MIN}）: {nv:,}")

    # 取出该子集的 x、μ、Σ
    xz_flat = Xz.reshape(N_BANDS, -1)[:, idx].T          # (nv, B)
    mu_flat = mu.reshape(N_BANDS, -1)[:, idx].T          # (nv, B)
    d = (xz_flat - mu_flat).astype("float64")            # 偏差向量 (nv, B)

    Sig = np.empty((nv, N_BANDS, N_BANDS), dtype="float64")
    for (i, j) in pairs:
        sij = (Mmom[(i, j)].ravel()[idx]
               - mu.reshape(N_BANDS, -1)[i, idx] * mu.reshape(N_BANDS, -1)[j, idx])
        Sig[:, i, j] = sij
        Sig[:, j, i] = sij

    # 协方差收缩正则（防奇异/共线）
    diag_mean = np.einsum("nii->n", Sig) / N_BANDS
    eye = np.eye(N_BANDS)[None]
    Sig += (SHRINKAGE_LAMBDA * diag_mean)[:, None, None] * eye

    # RX = dᵀ Σ⁻¹ d （用 solve，避免显式求逆）
    sol = np.linalg.solve(Sig, d[..., None])[..., 0]     # (nv, B)
    rx = np.einsum("ni,ni->n", d, sol)                   # (nv,)
    rx[~np.isfinite(rx)] = 0.0
    rx[rx < 0] = 0.0                                      # 数值噪声

    # --- 6) 方向门控：仅保留 Fe 正异常 ---
    if DIRECTIONAL_GATE:
        fe_pos_cnt = (d[:, FE_POS_BAND_IDX] > 0).sum(axis=1)
        keep = fe_pos_cnt >= FE_POS_MIN
        rx = rx * keep
        print(f"    方向门控保留 Fe 正异常: {int(keep.sum()):,} / {nv:,}")

    # --- 7) 回填全图 + 归一化 + 写出 ---
    rx_full = np.full(H * W, np.nan, dtype="float32")
    rx_full[idx] = rx.astype("float32")
    rx_full = rx_full.reshape(H, W)
    fe_anom, (lo, hi) = normalize01(rx_full, RX_CLIP_PCTL)
    fe_anom[~evalable] = NODATA_OUT                      # 不可评估区 → NaN

    save_like(fe_anom, ref, OUT_FE_ANOMALY, "TA_Fe_Anomaly_LocalRX")
    print(f"[4.2Ta] Fe 异常证据层 → {OUT_FE_ANOMALY}  (RX clip {lo:.3f}/{hi:.3f})")

    # --- 8) QC ---
    if SAVE_QC:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(1, 2, figsize=(12, 4))
            ax[0].hist(rx[rx > 0], bins=80, color="#7a3b12")
            ax[0].set_title("Local-RX (gated, >0)"); ax[0].set_xlabel("RX")
            im = ax[1].imshow(fe_anom, cmap="inferno", vmin=0, vmax=1)
            ax[1].set_title("Fe anomaly 0-1"); ax[1].axis("off")
            fig.colorbar(im, ax=ax[1], shrink=0.8)
            fig.tight_layout()
            fig.savefig(QC_DIR / "qc_4.2Ta_fe_anomaly.png", dpi=110)
            plt.close(fig)
            print(f"        QC → {QC_DIR / 'qc_4.2Ta_fe_anomaly.png'}")
        except Exception as e:
            print(f"        (QC 跳过: {e})")

    print("        下一步：4.3Ta_overlay.py（A×B×C 叠加）。")


if __name__ == "__main__":
    main()