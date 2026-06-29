# Sierra Leone Mineral Exploration — 纯遥感光谱异常填图（V3）

塞拉利昂东部省 **Kenema District** 多矿种光谱异常填图项目（freelance 合同）。
方法体系：**V3 Pure Remote Sensing Spectral Anomaly Mapping** —— 全程无监督、无地面样本，
基于公开卫星数据提取异常并排序优先勘探区。

> ⚠️ **项目状态：进行中（Work In Progress）。计算尚未全部完成，正在按矿种优先级逐步推进。**
> 本仓库随工作进度持续更新；已完成矿种的成果为阶段性交付，未完成矿种的脚本/文档为开发中版本，结论以最终交付为准。

---

## 研究区与基准

| 项 | 值 |
|---|---|
| 区域 | Kenema District, Eastern Province, Sierra Leone |
| AOI 面积 | ~9,612 km² |
| 投影 / CRS | **EPSG:32629（UTM Zone 29N）** |
| 基准格网 | `dem_utm10.tif`（10 m, UTM 29N）；S2 10m mosaic 为多数管线对齐基准 |
| 地表覆盖 | ~95% 致密热带植被 → 任何 Al-OH 波深计算前**强制 NDVI 植被掩膜** |
| 覆盖类型 | 红土（laterite）广布 → Fe 假阳性是全项目第一风险 |

---

## 矿种进度（优先级顺序）

| 优先级 | 矿种 | 管线 | 状态 | git 分支 |
|---|---|---|---|---|
| P1 | Li-Pegmatite（锂辉石伟晶岩） | `3.x Li` | ✅ 完成 | `3Li` |
| P2 | Coltan / Ta-Nb（钶钽铁矿） | `4.x Ta` | 🔄 **进行中** | `4Ta` |
| P3 | REE（稀土） | `5.x REE` | ⏳ 计划中 | — |
| P4 | Rutile / Ti（金红石） | `6.x Ti` | ⏳ 计划中 | — |
| P5 | Vanadium（钒） | `7.x V` | ⏳ 计划中 | — |
| P6 | Alluvial Gold（砂金） | `2.x gold` | ✅ 完成 | `master` |

---

## 交付物

每个完成矿种交付：**排序优先勘探区图（PDF A3）+ Shapefile + KMZ + CSV**，
含 GPS 边界、异常类型、目标矿种、面积、跟进建议；至少 5 个 prospective zones。

轻量最终交付存于 [`deliverables/`](deliverables/)（进库）；
原始/中间/成果**栅格**（数十 GB）不进库，见下「数据政策」。

---

## 仓库结构

```
mineral exploration/
├── README.md                  ← 本文件
├── .gitignore
├── docs/                      ← 方案与各管线说明（进库）
│   ├── 00_总体方案_overview.md
│   ├── 01_数据获取与预处理_data.md
│   ├── 02_P6_alluvial_gold.md
│   ├── 03_P1_lithium_pegmatite.md
│   ├── 04_P2_coltan_tantalum.md
│   └── 05_后续路线图_P3-P5_roadmap.md
├── 02_scripts/                ← 全部 Python 脚本（进库）
│   ├── 1.download_*.py        数据获取
│   ├── 2.*gold*.py            P6 砂金
│   ├── 3.*Li*.py              P1 锂
│   └── 4.*Ta*.py              P2 钶钽（开发中）
├── deliverables/              ← 小体量最终交付：PDF/SHP/KMZ/CSV（进库）
├── 01_data/                   ← 原始/处理后数据（✗ 不进库，.gitignore）
├── 03_processed_data/         ← 中间栅格（✗ 不进库）
├── 04_reports/                ← QC 报告/图（✗ 不进库）
└── 05_results/                ← 成果栅格（✗ 不进库；小矢量另拷 deliverables/）
```

---

## 数据政策（为什么大文件不进 GitHub）

- 单个 EMIT `.nc` 1–3 GB、S2 mosaic 2.34 GB、EMIT 244 波段栅格 2.6 GB，`01_data/` 与
  `03_processed_data/` 合计数十 GB。**超出 GitHub 单文件 100 MB / 仓库实用上限。**
- 因此本仓库**只版本化代码、文档、与小体量最终交付**。
- 大栅格/原始数据的获取由 `02_scripts/1.download_*.py` 可复现地重建；
  若需共享大成果图，用 **GitHub Releases / 外部云盘**附件，不入 git 历史。

---

## 复现入口

环境：conda `sierraleone`（Python 3.10）。核心库：rasterio, geopandas, pystac_client,
earthaccess, scipy, scikit-learn, netCDF4, odc.stac。

```bash
# 全部脚本经 conda 环境运行
conda run -n sierraleone python "02_scripts/<脚本名>.py"
```

各管线的运行顺序与输入输出见 `docs/` 下对应说明。

---

## 关键工程铁律（全项目通用）

1. **第一铁律 — 红土 Fe 假阳性**：`emit_FCLS_Goethite/Hematite` 是红土背景图（`role='background'`），
   **绝不可直接当 Fe/Coltan 靶**；只可作 Local-RX 等局部异常化的输入原料。
2. **NDVI 植被掩膜强制前置**：~95% 致密植被，未掩膜则纤维素/木质素污染 2200nm Al-OH 诊断带。
3. **S2 BOA_ADD_OFFSET 校正**：Processing Baseline ≥04.00（2023–2026 旱季数据）必须
   `反射率=(DN−1000)/10000`，否则 Fe 比值带 ~44% 误差。已校正的 mosaic 不可二次校正。
4. **CRS 硬校验前置**：面积/几何计算前必须确认 UTM（`dem_clip.tif` 曾误为 EPSG:4326，
   导致面积全返 ~0 km²）。统一用 `dem_utm10.tif`（EPSG:32629, 10m）。
5. **pysheds 0.5 损坏**（numba 不兼容，`fill_depressions` 报 `KeyError: int64`）→ 禁用；
   水文用 hydro 河网 + scipy 局部高点法。
6. **ASTER SWIR（B04–B09）自 2008-04 永久损坏** → 禁用。

详见 `docs/00_总体方案_overview.md`。
