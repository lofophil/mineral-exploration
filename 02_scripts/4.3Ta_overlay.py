# -*- coding: utf-8 -*-
"""
4.3Ta_overlay.py  —  P2 Coltan/Ta-Nb 叠加：A × B × C  fuzzy-gamma

功能：
1. 读 A（4.1 产出 Fe 异常）、B（Al-OH 共生软约束）、C（构造距离衰减）三道证据
2. 模糊隶属化各证据 → A 主干，B/C 作乘子收敛
3. fuzzy-gamma 叠加（γ=0.6）+ 多源收敛门槛 ≥2 组
4. NDVI / Gibbsite / TWI 三道降权
5. 输出 Coltan favorability（0–1，10m 基准网格）

方法逻辑（A×B×C）：
   A 抠出"异常铁"（已去红土背景）
   × B：异常铁须有 pegmatite 矿物（muscovite Al-OH）陪伴才升权（软约束 0.3–1.0，不硬剔除）
   × C：落在构造线性体附近升权（距离衰减，只升权不硬剔除）
   → ≥2 组在场才升为高置信

注意：
- ⚠️ A 已是局部异常；B/C 是乘子约束，不是独立 Fe 源。禁止在此重新引入 FCLS 铁原值。
- 基准网格 = S2 10m；EMIT 60m 的 B/降权层上采样对齐。
- fuzzy-gamma γ=0.6（避免 salt-and-pepper）。
- ArcGIS 文件锁；成果不进 git。
"""

from pathlib import Path
import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling


# =========================================================
# 1. 项目路径
# =========================================================

PROJECT_ROOT = Path(r"D:\mineral exploration")
PROC = PROJECT_ROOT / "03_processed_data"
EMIT_DIR = PROC / "emit"
DEM_DIR = PROC / "dem"
GOLD_HYDRO = PROJECT_ROOT / "01_data" / "processed" / "gold" / "01_hydrology"
OUT_DIR = PROC / "model_outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

S2_10M = sorted((PROJECT_ROOT / "01_data" / "processed" / "sentinel2" / "mosaic").glob(
    "s2_dry_median_10m*.tif"))

# --- A: Fe 异常（4.1 产出）---
A_FE_ANOMALY = EMIT_DIR / "ta_fe_anomaly_localrx.tif"

# --- B: Al-OH 共生软约束（复用 Li，EMIT 60m）---
B_BD_ALOH = EMIT_DIR / "emit_BD_AlOH_2200.tif"     # 主：muscovite Al-OH 吸收深度
B_SAM_MUSCOVITE = EMIT_DIR / "emit_SAM_Muscovite.tif"   # 辅
B_MTMF_ALOH = EMIT_DIR / "emit_MTMF_AlOH_LiPeg.tif"     # 辅（可选）

# --- C: 构造距离衰减（复用 Li，已算好，10m）---
C_DIST_LINEAMENT = DEM_DIR / "dem_dist_to_lineament.tif"

# --- 降权层 ---
DW_NDVI = EMIT_DIR / "emit_NDVI.tif"               # 或 S2 10m 重算
DW_GIBBSITE = EMIT_DIR / "emit_FCLS_Gibbsite.tif"  # 成熟红土
DW_TWI = GOLD_HYDRO / "hydro_twi.tif"              # 低洼积水

OUT_FAVORABILITY = OUT_DIR / "ta_coltan_favorability.tif"
OUT_CONVERGENCE = OUT_DIR / "ta_coltan_convergence_count.tif"   # 收敛组数（QC）


# =========================================================
# 2. 可调参数
# =========================================================

# --- fuzzy-gamma ---
GAMMA = 0.6                  # 铁律：0.6（不是 0.9），避免 salt-and-pepper

# --- 多源收敛 ---
CONVERGENCE_MIN = 2          # ≥2 组证据在场（沿用 Li）。A/B/C 三道里至少两道"激活"
ACTIVATION_THRESH = 0.5      # 单道隶属度≥此值算"激活"，用于收敛计数。范围 0.4–0.6

# --- B 软约束乘子范围（关键：软约束不硬剔除）---
B_MULT_MIN = 0.3            # Al-OH 完全缺失时的最低乘子（不归零，留召回）。范围 0.2–0.4
B_MULT_MAX = 1.0
# ⚠️ Li 教训：Al-OH 在红土下也可能被压制（FCLS Li 真零），故 B 设软约束防过严杀真靶

# --- C 距离衰减参数 ---
C_DECAY_HALF_M = 500         # 距线性体半衰距离(m)，越近乘子越高。范围 300–1000
C_MULT_MIN = 0.4             # 远离构造的最低乘子（密林构造提取不全，不归零）。范围 0.3–0.5
C_MULT_MAX = 1.0

# --- 隶属化（各证据 → 0–1 模糊隶属度）---
FUZZ_PCTL = (5, 95)          # 线性隶属化的下/上锚点百分位

# --- 降权强度（乘性，1=不降，<1=降）---
DW_NDVI_THRESH = 0.6         # NDVI≥此值降权
DW_NDVI_FACTOR = 0.5
DW_GIBBSITE_PCTL = 90        # Gibbsite 高于此百分位=成熟红土，降权
DW_GIBBSITE_FACTOR = 0.6
DW_TWI_PCTL = 90             # TWI 高=低洼积水，降权
DW_TWI_FACTOR = 0.7

TARGET_RES_M = 10
CRS_EXPECTED = "EPSG:32629"


# =========================================================
# 3. 工具函数
# =========================================================

def load_ref(s2_10m_path: Path):
    """基准网格 profile。"""
    # TODO: 返回 dict(crs, transform, width, height, profile)
    pass


def load_align(path: Path, ref, resampling=Resampling.bilinear):
    """读取并对齐到基准网格（EMIT 60m 上采样；-9999→NaN）。"""
    # TODO: validate CRS → read → -9999/nodata→NaN → reproject 到 ref → 返回 ndarray
    pass


def fuzzify_linear(arr, pctl=FUZZ_PCTL, invert=False):
    """线性模糊隶属化到 0–1（P5–P95 锚点，NaN 安全）。invert=True 用于'越小越好'。"""
    # TODO: lo,hi = nanpercentile(arr, pctl); m=(arr-lo)/(hi-lo); clip01; invert→1-m
    pass


def b_soft_constraint(aloh_memb, sam_musc_memb):
    """B 软约束乘子：Al-OH/muscovite 隶属度 → [B_MULT_MIN, B_MULT_MAX]。
    取 Al-OH 与 muscovite 的较强者（or 加权），线性映射到 [min,max]。
    """
    # TODO: b = max(aloh_memb, sam_musc_memb)（或加权）
    # TODO: return B_MULT_MIN + (B_MULT_MAX - B_MULT_MIN) * b
    pass


def c_distance_decay(dist_m):
    """C 距离衰减乘子：exp(-ln2 * dist / half) 映射到 [C_MULT_MIN, C_MULT_MAX]。"""
    # TODO: w = exp(-np.log(2) * dist_m / C_DECAY_HALF_M)   # 半衰
    # TODO: return C_MULT_MIN + (C_MULT_MAX - C_MULT_MIN) * w
    pass


def fuzzy_gamma(members, gamma=GAMMA):
    """fuzzy-gamma 叠加：γ·(1−Π(1−m)) ... 标准 fuzzy gamma。
       result = (fuzzy_sum)^γ × (fuzzy_product)^(1−γ)
       fuzzy_sum = 1 − Π(1 − mᵢ);  fuzzy_product = Π mᵢ
    """
    # TODO: 实现标准 fuzzy-gamma（members: list of 0–1 数组）
    pass


def convergence_count(member_list, thresh=ACTIVATION_THRESH):
    """统计每像元有几道证据"激活"（隶属度≥thresh）。"""
    # TODO: sum(m >= thresh for m in member_list)
    pass


# =========================================================
# 4. 主流程
# =========================================================

def main():
    assert S2_10M, "未找到 S2 10m mosaic"
    ref = load_ref(S2_10M[0])

    # --- A: Fe 异常（已 0–1）---
    # TODO: A = load_align(A_FE_ANOMALY, ref)；A_memb = A（已归一）或 fuzzify_linear(A)

    # --- B: Al-OH 共生 → 软约束乘子 ---
    # TODO: aloh = fuzzify_linear(load_align(B_BD_ALOH, ref))
    # TODO: musc = fuzzify_linear(load_align(B_SAM_MUSCOVITE, ref))
    # TODO: B_mult = b_soft_constraint(aloh, musc)

    # --- C: 构造距离 → 衰减乘子 ---
    # TODO: dist = load_align(C_DIST_LINEAMENT, ref)
    # TODO: C_mult = c_distance_decay(dist)

    # --- 收敛计数（A 主道 + B/C 作为"激活"判据）---
    # TODO: conv = convergence_count([A_memb, aloh, C_membership_proxy])
    #   注：B/C 是乘子，但收敛计数需把它们的"隶属度形式"（aloh、C 的衰减权）纳入
    # TODO: 收敛<CONVERGENCE_MIN 的像元 → favorability 置 0（不达多源收敛门槛）

    # --- 叠加：A 经 B/C 乘子约束，再 fuzzy-gamma ---
    # TODO: A_constrained = A_memb * B_mult * C_mult
    # TODO: fav = fuzzy_gamma([A_constrained])  # 单主道时 fuzzy-gamma 退化为自身；
    #   若要把 aloh、C 也作为"加分项"并联，可 fuzzy_gamma([A_constrained, aloh*0.5, ...])
    #   —— 具体并联/串联结构在实现时定，但 A 必须是主干、B/C 是约束

    # --- 三道降权 ---
    # TODO: NDVI≥阈值 → fav *= DW_NDVI_FACTOR
    # TODO: Gibbsite>P90 → fav *= DW_GIBBSITE_FACTOR（成熟红土）
    # TODO: TWI>P90 → fav *= DW_TWI_FACTOR（低洼）

    # --- 写出 ---
    # TODO: save fav → OUT_FAVORABILITY；conv → OUT_CONVERGENCE
    # TODO: QC：fav 直方图、与河网/构造线叠加预览
    print(f"[4.3Ta] Coltan favorability → {OUT_FAVORABILITY}")


if __name__ == "__main__":
    main()
