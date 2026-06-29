# -*- coding: utf-8 -*-
"""
4.1Ta_s2_gossan.py  —  P2 Coltan/Ta-Nb 方案 A 辅料：Sentinel-2 gossan / Fe 指数

功能：
1. 从 S2 dry-season median mosaic 按 band description 读取波段（B02/B03/B04 @10m, B11 @20m）
2. 计算 Coltan 铁染/gossan 相关 S2 指数：
   - Gossan Index   = B4² / (B3·B2)        Fe-rich 风化露头
   - Fe Oxide       = B4 / B2               铁氧化物富集
   - BR_SWIR1_Blue  = B11 / B2              铁染岩石（B11 @20m，上采样到 10m）
3. 输出至 indices 目录，供 4.2Ta_fe_anomaly.py（Local-RX 输入）与 4.3Ta_overlay.py 使用

注意：
- ⚠️ 这些 S2 Fe 指数同样受红土背景污染，【不可】直接当靶；它们只作 4.2 Local-RX 的输入变量。
- 基准网格 = S2 10m mosaic；B11(20m) 上采样到 10m（coarse→fine，允许）。
- S2 mosaic 已是 0–1 反射率（已做 BOA offset 校正）→ APPLY_BOA_OFFSET = False。
  ⚠️ 切勿再次校正，否则暗铁染目标二次偏移。
- ArcGIS 文件锁：重跑前先在 ArcGIS 移除同名图层，否则 .tif.ovr 报 Permission denied。
- 成果 tif 不进 git。
"""

from pathlib import Path
from glob import glob
import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling


# =========================================================
# 1. 项目路径
# =========================================================

PROJECT_ROOT = Path(r"D:\mineral exploration")
S2_MOSAIC_DIR = PROJECT_ROOT / "01_data" / "processed" / "sentinel2" / "mosaic"
OUT_DIR = PROJECT_ROOT / "03_processed_data" / "indices"
QC_DIR = PROJECT_ROOT / "04_reports" / "ta"
OUT_DIR.mkdir(parents=True, exist_ok=True)
QC_DIR.mkdir(parents=True, exist_ok=True)

# 按 band description 读，不靠 index（铁律）
S2_10M_GLOB = "s2_dry_median_10m*.tif"   # → s2_dry_median_10m_demcrs_clip.tif (B02/B03/B04/B08)
S2_20M_GLOB = "s2_dry_median_20m*.tif"   # → 预计 ...20m...，含 B11/B12（名字待确认）

OUT_GOSSAN = OUT_DIR / "ta_s2_gossan.tif"
OUT_FE_OXIDE = OUT_DIR / "ta_s2_fe_oxide.tif"
OUT_BR_SWIR1_BLUE = OUT_DIR / "ta_s2_br_swir1_blue.tif"


# =========================================================
# 2. 可调参数
# =========================================================

# S2 BOA offset 校正
# mosaic 已是 0–1 反射率（实测 min/median/max ≈ 0.016/0.040/0.427）→ 不再校正！
APPLY_BOA_OFFSET = False      # ⚠️ 已校正反射率，设 False。若哪天换成 raw DN 才设 True
BOA_OFFSET = 1000             # 仅 APPLY_BOA_OFFSET=True 时生效
BOA_SCALE = 10000

# 波段描述名（实测：10m = 'B02'/'B03'/'B04'/'B08'）
DESC_B02 = "B02"
DESC_B03 = "B03"
DESC_B04 = "B04"
DESC_B11 = "B11"             # ⚠️ 20m mosaic 的 SWIR1 描述名，待确认（脚本会容错并打印实际名）

EPS = 1e-6                   # 比值分母保护
NODATA_OUT = np.float32(np.nan)   # 输出 nodata = NaN（float32）
TARGET_RES_M = 10
CRS_EXPECTED = "EPSG:32629"

# 指数值域裁剪：P1–P99 截断抑制极值（不归一，保留物理比值供 4.2 统一处理）
CLIP_PCTL = (1, 99)

SAVE_QC = True              # 存简单直方图 QC（需要 matplotlib；缺库自动跳过）


# =========================================================
# 3. 工具函数
# =========================================================

def _find_one(glob_pat: str) -> Path:
    """在 mosaic 目录唯一匹配 glob，多命中报错提示收紧。"""
    hits = sorted(glob(str(S2_MOSAIC_DIR / glob_pat)))
    if not hits:
        raise FileNotFoundError(f"未找到 mosaic: {glob_pat} @ {S2_MOSAIC_DIR}")
    if len(hits) > 1:
        raise RuntimeError(f"{glob_pat} 命中多个，请收紧:\n  " + "\n  ".join(hits))
    return Path(hits[0])


def validate_crs(path: Path):
    """CRS 硬校验：必须 EPSG:32629（铁律8，几何/距离前置条件）。"""
    with rasterio.open(path) as src:
        crs = src.crs.to_string() if src.crs else None
        assert crs == CRS_EXPECTED, f"CRS 不符: {path.name} = {crs}, 期望 {CRS_EXPECTED}"


def _band_index_by_desc(src, desc: str):
    """在打开的数据集里按 description 找 1-based band 序号；找不到返回 None。"""
    descs = [(d or "").strip() for d in (src.descriptions or [])]
    # 精确匹配 → 大小写不敏感兜底
    for i, d in enumerate(descs):
        if d == desc:
            return i + 1
    for i, d in enumerate(descs):
        if d.lower() == desc.lower():
            return i + 1
    return None


def read_band_by_desc(path: Path, desc: str):
    """按 band description 读取波段。返回 (arr_float32_with_NaN, meta)。
    meta = dict(crs, transform, width, height, profile)。找不到波段抛错并列出可用名。
    """
    with rasterio.open(path) as src:
        bidx = _band_index_by_desc(src, desc)
        if bidx is None:
            raise KeyError(
                f"{path.name} 中找不到波段 '{desc}'，可用: {src.descriptions}")
        arr = src.read(bidx).astype("float32")
        # nodata → NaN
        if src.nodata is not None:
            arr[arr == np.float32(src.nodata)] = np.nan
        # BOA offset（本项目 mosaic 已校正，默认不执行）
        if APPLY_BOA_OFFSET:
            arr = (arr - BOA_OFFSET) / BOA_SCALE
        # 反射率非正值视为无效（避免比值畸变）
        arr[arr <= 0] = np.nan
        meta = dict(crs=src.crs, transform=src.transform,
                    width=src.width, height=src.height, profile=src.profile.copy())
    return arr, meta


def reproject_to_ref(arr, src_meta, ref_meta, resampling=Resampling.bilinear):
    """把 src 栅格上采样/重投影对齐到基准网格（B11 20m → 10m）。NaN 安全。"""
    dst = np.full((ref_meta["height"], ref_meta["width"]), np.nan, dtype="float32")
    reproject(
        source=arr,
        destination=dst,
        src_transform=src_meta["transform"], src_crs=src_meta["crs"],
        dst_transform=ref_meta["transform"], dst_crs=ref_meta["crs"],
        src_nodata=np.nan, dst_nodata=np.nan,
        resampling=resampling,
    )
    return dst


def safe_ratio(num, den):
    """比值（分母保护 + NaN 安全）。任一为 NaN 处结果 NaN。"""
    out = num / (den + EPS)
    out = out.astype("float32")
    out[~np.isfinite(out)] = np.nan
    bad = ~np.isfinite(num) | ~np.isfinite(den)
    out[bad] = np.nan
    return out


def clip_and_save(arr, ref_meta, out_path: Path, name: str):
    """P1–P99 截断后写出 float32 GeoTIFF（DEFLATE, nodata=NaN）。"""
    valid = np.isfinite(arr)
    if valid.sum() == 0:
        raise ValueError(f"{name} 全为无效值，检查输入。")
    lo, hi = np.nanpercentile(arr, CLIP_PCTL)
    clipped = np.clip(arr, lo, hi).astype("float32")
    clipped[~valid] = NODATA_OUT

    profile = ref_meta["profile"]
    profile.update(count=1, dtype="float32", nodata=float(NODATA_OUT),
                   compress="DEFLATE", predictor=3, tiled=True)
    # ⚠️ 写前请确认 ArcGIS 已移除同名图层（铁律4）
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(clipped, 1)
        dst.set_band_description(1, name)

    v = clipped[np.isfinite(clipped)]
    print(f"  [{name}] → {out_path.name}  "
          f"min/med/max = {v.min():.4f}/{np.median(v):.4f}/{v.max():.4f}  "
          f"(clip P{CLIP_PCTL[0]}–P{CLIP_PCTL[1]} = {lo:.4f}/{hi:.4f})")
    return clipped


def save_qc_hist(arrays: dict, out_png: Path):
    """简单直方图 QC（缺 matplotlib 自动跳过）。"""
    if not SAVE_QC:
        return
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"  (QC 跳过，matplotlib 不可用: {e})")
        return
    n = len(arrays)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4))
    if n == 1:
        axes = [axes]
    for ax, (name, a) in zip(axes, arrays.items()):
        v = a[np.isfinite(a)]
        ax.hist(v, bins=80, color="#9e5b2b")
        ax.set_title(name)
        ax.set_xlabel("value"); ax.set_ylabel("count")
    fig.tight_layout()
    fig.savefig(out_png, dpi=110)
    plt.close(fig)
    print(f"  QC 直方图 → {out_png}")


# =========================================================
# 4. 主流程
# =========================================================

def main():
    # --- 定位 mosaic + CRS 校验 ---
    s2_10m = _find_one(S2_10M_GLOB)
    validate_crs(s2_10m)
    print(f"[4.1Ta] 10m mosaic: {s2_10m.name}")

    # --- 读 10m 波段（首读即基准网格）---
    b2, ref = read_band_by_desc(s2_10m, DESC_B02)
    b3, _ = read_band_by_desc(s2_10m, DESC_B03)
    b4, _ = read_band_by_desc(s2_10m, DESC_B04)

    # --- 计算 Gossan + Fe Oxide（仅可见光，10m 原生）---
    gossan = safe_ratio(b4 * b4, b3 * b2)        # B4² / (B3·B2)
    fe_oxide = safe_ratio(b4, b2)                # B4 / B2

    qc = {}
    qc["Gossan"] = clip_and_save(gossan, ref, OUT_GOSSAN, "TA_Gossan_B4sq_B3B2")
    qc["Fe_Oxide"] = clip_and_save(fe_oxide, ref, OUT_FE_OXIDE, "TA_FeOxide_B4_B2")

    # --- BR_SWIR1_Blue = B11/B2（需 20m B11，容错：缺则跳过）---
    try:
        s2_20m = _find_one(S2_20M_GLOB)
        validate_crs(s2_20m)
        b11_20, meta20 = read_band_by_desc(s2_20m, DESC_B11)
        b11 = reproject_to_ref(b11_20, meta20, ref, resampling=Resampling.bilinear)
        br = safe_ratio(b11, b2)                  # B11 / B2
        qc["BR_SWIR1_Blue"] = clip_and_save(br, ref, OUT_BR_SWIR1_BLUE,
                                            "TA_BR_SWIR1_Blue_B11_B2")
    except (FileNotFoundError, KeyError, RuntimeError) as e:
        print(f"  [BR_SWIR1_Blue 跳过] {e}")
        print(f"  → 确认 20m mosaic 文件名与 SWIR1 波段描述后，回填 DESC_B11 再重跑此条。")

    # --- QC ---
    save_qc_hist(qc, QC_DIR / "qc_4.1Ta_s2_gossan_hist.png")

    print(f"[4.1Ta] 完成。S2 gossan/Fe 指数 → {OUT_DIR}")
    print("        下一步：跑 4.2Ta_fe_anomaly.py，把这些 S2 Fe 指数纳入 Local-RX 堆叠输入。")


if __name__ == "__main__":
    main()