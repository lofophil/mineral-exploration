# P2 — Coltan / Ta-Nb 管线规则（CLAUDE.md 增补段）

> 把本段并入项目根 `CLAUDE.md`。分支 `4Ta`（并行于 `3Li`，切自 master 87dcab3）。
> 脚本前缀 `4.xTa_*.py`；交付到 outputs 后手动复制到 `02_scripts/`。

## P2 概述

- **矿种**：Coltan / Ta-Nb（columbite-tantalite），优先级 P2。
- **母岩**：LCT / granitic pegmatite —— **与 Li (P1) 同源**。Ta-Nb 富集在最分异部位，
  与 Li、Cs 近乎共生 → Coltan 靶区大概率与 Li 靶区高度重叠（合理，非 bug）。
- **探测策略**：**间接，靠 Fe-oxide 蚀变晕（gossan / 铁染）+ pegmatite 指示矿物 + 构造控制**。
  columbite-tantalite 是暗色不透明氧化物，VNIR–SWIR 几乎无诊断吸收，**不能直接探矿石**
  （比 Li 更彻底；Li 至少有 spodumene/lepidolite 的 Li 谱，Coltan 连这个都没有）。

## ⚠️ P2 第一铁律：红土 Fe 假阳性（RED-LATERITE Fe FALSE-POSITIVE）

AOI 全区红土覆盖，laterite 本身就是 hematite + goethite + gibbsite 的铁氧化物富集层。
**"Fe-oxide 高值"在本区是背景常态，不是异常。**

实锤证据：Li 线端元库 `endmembers_emit244.npz` 的 `roles` 把
`Goethite / Hematite / Kaolinite / Gibbsite / Quartz` **全部标为 `background`**——
即这些铁端元在 Li 线里的身份是"要被 FCLS 减掉的红土背景"。
因此 `emit_FCLS_Goethite.tif` / `emit_FCLS_Hematite.tif` **本质就是红土背景丰度图**。

**铁律**：任何脚本**禁止**把 FCLS 铁氧化物丰度 / Fe 指数原值直接当 Coltan 靶。
Fe 证据必须先经 **Local-RX 局部异常提取**（方案 A），把区域红土背景压下去、
局部突变提出来，才允许进入叠加。

## 方法方案：A × B × C（D 搁置）

间接探测三道过滤器，相乘收敛（沿用 Li「多源收敛 ≥2 组」哲学）：

| 过滤器 | 角色 | 原理 | 数据来源（全部复用 Li 成果） |
|---|---|---|---|
| **A** Local-RX Fe 异常 | **主干** | 局部马氏距离异常，背景红土低、pegmatite 铁染高 | `emit_FCLS_Goethite.tif`、`emit_FCLS_Hematite.tif`、`emit_SAM_Goethite.tif` + S2 Fe 指数 |
| **B** Al-OH 共生软约束 | **乘子 0.3–1.0** | 真铁染须有 pegmatite 矿物（muscovite Al-OH）陪伴才升权；孤立铁染（纯红土 duricrust）降权 | `emit_BD_AlOH_2200.tif`、`emit_SAM_Muscovite.tif`（辅 `emit_MTMF_AlOH_LiPeg.tif`） |
| **C** 构造距离衰减 | **乘子** | pegmatite 受构造控制，远离线性体的孤立铁染概率低（只升权不硬剔除，密林构造提取本就不全） | `dem_dist_to_lineament.tif`（已算好，零计算） |
| ~~D~~ 残余红土铁压制 | **搁置** | hematite/gibbsite 比值区分成熟红土 vs 异常铁，光谱重叠重、易过拟合 | —（P2 跑完若假阳性过多再启用） |

**逻辑链**：A 抠出异常铁 → B 要求异常铁有 pegmatite 矿物陪伴 → C 要求最好落在构造附近
→ fuzzy-gamma 叠加 → ≥2 组收敛升为高置信。

## 关键参数（写死）

- **基准网格**：S2 10m mosaic（11082×8910），所有 10m 层 reproject 对齐到它（**不是 dem_utm10**）。
- **EMIT 60m 证据**：**上采样** coarse→fine 对齐到 10m（允许）；**禁止下采样 fine→coarse**。
- **fuzzy-gamma γ = 0.6**（避免 salt-and-pepper）。
- **多源收敛门槛 ≥ 2 组**（A/B/C 至少两道在场）。
- **贴河剔除**：靶区 buffer 内 < 500m 河网 → **outright 剔除**（不是降权）；
  河网读 `01_data/processed/gold/01_hydrology/hydro_stream_network.tif`（0/1，1=谷线）。
- **置信度分级**：**组内相对百分位**（within-target relative percentile），
  **禁止**用全局 P95（所有靶都满足，无区分度）。
- **NDVI < 0.6 植被掩膜**：EMIT 光谱分析前提（AOI 95% 密林，可分析裸露基质仅 8.4%）。
- **降权层**：NDVI（高植被）/ Gibbsite（成熟红土）/ TWI（低洼积水）三道降权（沿用 Li）。

## 复用路径清单（跨分支物理文件，切到 4Ta 照样可读）

```
# 方案 A 原料（EMIT 60m）
03_processed_data/emit/emit_FCLS_Goethite.tif      # 红土背景图 → 仅作 Local-RX 输入，禁直接用
03_processed_data/emit/emit_FCLS_Hematite.tif      # 同上
03_processed_data/emit/emit_SAM_Goethite.tif       # 辅助
# 方案 B 软约束（EMIT 60m）
03_processed_data/emit/emit_BD_AlOH_2200.tif       # muscovite Al-OH 吸收深度，pegmatite 主指示
03_processed_data/emit/emit_SAM_Muscovite.tif      # muscovite SAM
03_processed_data/emit/emit_MTMF_AlOH_LiPeg.tif    # 辅助
# 方案 C 距离衰减（10m）
03_processed_data/dem/dem_dist_to_lineament.tif    # 距线性体距离场，已算好
03_processed_data/dem/dem_lineaments_binary.tif    # 备用
# 降权 / 掩膜
03_processed_data/emit/emit_NDVI.tif               # 60m；或从 S2 10m 重算更优
03_processed_data/emit/emit_FCLS_Gibbsite.tif      # 成熟红土降权
01_data/processed/gold/01_hydrology/hydro_twi.tif  # TWI 降权（复用金矿水文）
# 贴河剔除
01_data/processed/gold/01_hydrology/hydro_stream_network.tif  # 0/1 河网
# 端元库（已含铁端元，P2 不重建）
03_processed_data/emit/endmembers_emit244.npz      # E(10,244): goethite/hematite/kaolinite 已在内
```

## 脚本清单（4 个核心，端元省略）

| 脚本 | 方案 | 输出 |
|---|---|---|
| `4.1Ta_fe_anomaly.py` | **A** | Local-RX Fe 异常度（0–1，10m） |
| `4.2Ta_s2_gossan.py` | A 辅料 | S2 gossan/Fe 指数（Gossan B4²/(B3·B2)、Fe Oxide B4/B2、BR_SWIR1_Blue B11/B2） |
| `4.3Ta_overlay.py` | **A×B×C** | Coltan favorability（fuzzy-gamma γ=0.6，≥2 收敛，三道降权） |
| `4.4Ta_targets.py` | 靶区 | 排序靶区 SHP/KMZ/CSV（贴河剔除、组内相对百分位置信度） |

## 沿用的通用铁律（不重述，见主 CLAUDE.md）

1. 基准网格 = S2 10m mosaic（11082×8910）。
2. EMIT 0–1 反射率，读入第一步 −9999→NaN；refl>0.6 去云。
3. pysheds 0.5 禁用（与 numba 不兼容）；水文复用金矿成果。
4. **ArcGIS 文件锁**：重跑前先在 ArcGIS 移除图层，否则 .tif.ovr/.shp 报 Permission denied。
5. NDVI<0.6 植被掩膜是 EMIT 光谱分析前提。
6. 密林下 SAR 构造提取失败 → 用 DEM 河谷/山脊线性体（Li 已产出，C 直接复用）。
7. **代码进 git，成果数据（tif/shp）不进 git**（靠跑代码重现）。
8. CRS 硬校验（EPSG:32629）必须在任何几何计算前执行（dem_clip CRS bug 教训）。
9. 脚本顶部常量区暴露可调参数 + 范围 + 理由。

## 战略备注

- Ta 富集段与 Li 富集段在像元尺度无法区分 → **P2 靶区很可能是 Li 靶区的"换证据重排序"版**，
  价值增量在 Fe-oxide/gossan 证据层与重排序，向客户交付时心里有数。
- 若纯看真阳性概率，REE (P3) 直接可探测性最高（Nd³⁺ 740/800nm 电子吸收，直接探矿），
  P3 时会是亮点。
