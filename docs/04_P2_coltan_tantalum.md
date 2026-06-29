# 04 — P2 Coltan / Ta-Nb（钶钽铁矿）🔄 进行中

> **状态：开发 / 验证中。** 四个脚本已写就，正在逐脚本运行验证；本管线结论未定稿。

钶钽铁矿（columbite-tantalite）**无 VNIR-SWIR 诊断吸收** → **纯间接探测**：
A 局部 Fe-oxide 蚀变晕（主干）× B Al-OH 共生（软约束）× C 构造控制（距离衰减），
A×B×C **fuzzy-gamma（γ=0.6）**，收敛门槛 ≥2 源，河网 <500m 剔除。
分支：`4Ta`（从 `master` 创建）。脚本前缀 `4.`。

## ⚠️ 第一铁律（本管线核心风险）

`emit_FCLS_Goethite.tif` 与 `emit_FCLS_Hematite.tif` 在 `endmembers_emit244.npz` 中
`role='background'` —— 它们是**红土背景图，绝不可当 Coltan 靶**。
本管线只把它们当 **Local-RX 输入原料**：区域红土背景经局部异常化被压低，pegmatite 局部铁染被提出。

## 执行顺序与产出

| 步 | 脚本 | 功能 | 主要产出 |
|---|---|---|---|
| 1 | `4.1Ta_s2_gossan.py` | S2 gossan / Fe 指数（B4²/(B3·B2)、B4/B2、B11/B2）作 Local-RX 输入 | `ta_s2_gossan.tif` / `ta_s2_fe_oxide.tif` / `ta_s2_br_swir1_blue.tif` |
| 2 | `4.2Ta_fe_anomaly.py` | **真·环形窗口 Local-RX** 局部 Fe 异常 + NDVI<0.6 掩膜 + 方向门控（仅保 Fe 正异常） | `ta_fe_anomaly_localrx.tif`（证据 A） |
| 3 | `4.3Ta_overlay.py` | A×B×C fuzzy-gamma（γ=0.6）+ 收敛门槛 ≥2 + NDVI/Gibbsite/TWI 降权 | `ta_coltan_favorability.tif` + `ta_coltan_convergence_count.tif` |
| 4 | `4.4Ta_targets.py` | P95 候选 → 连通域 → 0.1km² 过滤 → 贴河剔除 → 组内相对百分位分级 → 排序 → 导出 | `ta_coltan_targets.{shp,kmz,csv}` |

## A×B×C 逻辑

- **A（主干）**：Local-RX Fe 异常 —— 逐像元在 inner/outer 环内现算局部 μ、Σ，
  `RX(x)=(x−μ_local)ᵀ Σ_local⁻¹ (x−μ_local)`；只保 Fe 正异常，剔 Fe 亏损（石英/水/阴影）。
  6 层 Fe 证据上采样对齐 S2 10m 基准；Mahalanobis 仅在裸露基质有效像元（~8.4% AOI）求解。
- **B（软约束，乘子 0.3–1.0）**：异常铁须有 pegmatite 矿物（muscovite Al-OH）陪伴才升权，
  复用 `emit_BD_AlOH_2200.tif` + `emit_SAM_Muscovite.tif`。**不硬剔除。**
- **C（软约束，距离衰减）**：落在构造线性体附近升权，复用 `dem_dist_to_lineament.tif`。**只升权。**
- **收敛**：≥2/3 证据组在场才升为高置信（V3 §8）。

## 关键约束

1. **A 已是局部异常**；B/C 是乘子约束，**禁止在 4.3 重新引入 FCLS 铁原值**。
2. **基准网格 = S2 10m mosaic**（11082×8910）；EMIT 60m 层上采样对齐（coarse→fine 允许）。
3. **S2 mosaic 已 BOA 校正** → `APPLY_BOA_OFFSET = False`，切勿二次校正（否则暗铁染目标二次偏移）。
4. **γ=0.6**（非 0.9）：降 salt-and-pepper artifacts。
5. **置信度分级用组内相对百分位**，禁用全局 P95（全局阈值下所有靶都满足，无区分度——Li 教训）。
6. **CRS 硬校验前置**：任何面积/几何计算前确认 EPSG:32629；导出 KMZ/SHP 再转 WGS84。
7. **贴河剔除是 outright 排除**（<500m），不降权。
8. ArcGIS 文件锁：重跑前先在 ArcGIS 移除同名图层，否则 `.tif.ovr` 报 Permission denied。

## 待办

- [ ] 逐脚本运行验证 4.1 → 4.4
- [ ] 确认 S2 20m mosaic 文件名（B11/B12）
- [ ] 校核 favorability 与收敛计数空间合理性
- [ ] 出 ≥5 prospective zones，交付 PDF A3 + SHP + KMZ + CSV
