# 00 — 总体方案（V3 纯遥感光谱异常填图）

## 1. 目标与约束

在 **无地面样本、无监督** 条件下，用公开卫星遥感数据对 Kenema District（~9,612 km²，
EPSG:32629）六个矿种做光谱/地貌异常提取，输出**排序优先勘探区**供客户野外跟进。

核心约束（决定全部方法选择）：
- **~95% 致密热带植被** → 矿物诊断只能在裸露/稀疏植被像元上做，植被掩膜强制前置。
- **红土（laterite）广布** → 区域性 Fe-oxide 背景极强，直接 Fe 填图必假阳性；需局部异常化。
- **无 ground truth** → 不能用监督分类/精度评估；改用「fit-for-purpose 证据收敛」，
  以多源证据相互印证替代样本验证。

## 2. 数据源（确认主力）

| 数据 | 分辨率 | 角色 | 备注 |
|---|---|---|---|
| **EMIT L2A RFL** | 60 m | 主力高光谱（244/285 有效波段） | `.nc` 结构非标准，波长在子组；`good_wavelengths` 为权威；反射率>0.6 作云掩膜 |
| **Sentinel-2** | 10/20 m | 旱季中值 mosaic，Fe/Al-OH 指数 + 中分辨率交叉验证 | 必做 BOA offset 校正；mosaic 已校正不可重复 |
| **DEM (Copernicus)** | 30 m→重采 10 m | 水文/构造线性体/地貌 | 全图算水文再裁，避免汇水截断 |
| **Sentinel-1** | — | SAR 时序扰动（砂金规则⑤） | 逐景 SNAP 处理 |
| **Landsat C2 L2** | 30 m | 辅助 | Planetary Computer |

**已排除**：ASTER SWIR（2008 起损坏）；EnMAP（Kenema 单景覆盖 ≤9.8%、质量差）；
SAR 线性体提取（S1 C 波段 + ALOS L 波段对本 AOI 均失败）。

## 3. 通用方法框架

所有矿种共享同一管线骨架（各矿种据诊断特征裁剪）：

```
端元/指数构建 → 光谱/地貌证据层 → NDVI 掩膜 → 多源 Fuzzy-gamma 叠加
            → 收敛门槛（≥2 源）→ 连通域+面积过滤 → 置信度分级 → 排序 → SHP/KMZ/CSV/PDF
```

- **Fuzzy-gamma 叠加**：MPM 标准无样本融合；γ 按矿种调（Li γ=0.90；Ta γ=0.60 降 salt-and-pepper）。
- **收敛门槛**：高置信要求细+中+粗多分辨率证据收敛（V3 §8），单源不升高置信。
- **置信度分级**：用**组内相对百分位**，禁用全局 P95（全局阈值下所有靶都满足，无区分度——Li 教训）。
- **贴河剔除**：靶区 buffer 内 <500 m 河网 = outright 剔除（河谷红土假阳性是真实危害），非降权。

## 4. 直接 vs 间接探测策略

| 矿种 | 是否有 VNIR-SWIR 诊断吸收 | 策略 |
|---|---|---|
| Li-Pegmatite | 弱（经 Al-OH muscovite 间接） | 直接 FCLS 因红土覆盖返真零 → 改**间接蚀变晕** |
| Coltan/Ta-Nb | **无** | **纯间接**：Fe-oxide 蚀变晕 + Al-OH 共生 + 构造控制 |
| 砂金 | 无（地貌/水文控制） | 地貌+水文+SAR 扰动+水体邻近 6 规则 |

## 5. 六矿种管线与状态

见各 doc：
- `01_数据获取与预处理_data.md` — 下载与预处理
- `02_P6_alluvial_gold.md` — 砂金（✅ 完成）
- `03_P1_lithium_pegmatite.md` — 锂（✅ 完成）
- `04_P2_coltan_tantalum.md` — 钶钽（🔄 进行中）
- `05_后续路线图_P3-P5_roadmap.md` — REE / Rutile / Vanadium（⏳ 计划）

## 6. 全项目铁律

1. 红土 Fe 假阳性：FCLS_Goethite/Hematite = 背景，绝不当靶，只作局部异常输入。
2. NDVI 植被掩膜强制前置（否则纤维素/木质素污染 2200nm）。
3. S2 BOA offset 校正（Baseline ≥04.00）；已校正不可重复。
4. 面积/几何前 CRS 硬校验，统一 `dem_utm10.tif`（EPSG:32629）。
5. pysheds 0.5 禁用；水文用 hydro 河网 + scipy 局部高点。
6. ASTER SWIR 禁用。
7. 10 端元 splib07 矩阵（含 Hematite/Gibbsite）才足以约束红土光谱空间（8 端元欠定，FCLS RMSE 0.095 vs 0.036）。
