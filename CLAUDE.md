# Mineral Exploration — Kenema District, Sierra Leone

## 项目概述
纯遥感光谱异常制图(V3 方法论,无样本、无监督),为 grassroots 勘查阶段输出排序后的优先靶区。
目标矿种优先级:**Li-Pegmatite (P1) > Coltan/Ta-Nb (P2) > REE (P3) > Rutile/Ti (P4) > Vanadium (P5) > Alluvial Gold (P6)**。
AOI ≈ 9,612 km²(bbox 11.6°W–10.6°W, 7.5°N–8.3°N)。
核心算法:Local-RX 异常检测、FCLS 光谱解混、MTMF 弱信号、Crosta PCA、K-Means、地质规则推理。
最终交付:PDF A3 + Shapefile + KMZ(GPS 边界、异常类型、矿种、后续建议)。

## 参考文档(权威来源)
- `3_TechProposal_V3.docx`:active 方法论,134 光谱指数,§8 多源融合收敛要求。
- `SierraLeone_Technical_Framework_Report.docx`:§4.3 SAM 13 矿物、§4.4 10 个 BD 特征。
- 完整工作流见方案 S1–S28。

## 环境(务必遵守)
- conda 环境:`sierraleone`(Python 3.10),路径 `C:\ProgramData\miniconda3\envs\sierraleone`。
- **跑任何 Python 一律用 `conda run -n sierraleone python <script>`**,不要假设环境已激活。
- 项目根:`D:\mineral exploration`。脚本按 `01_ 02_ 03_ ...` 编号顺序组织,放在 `02_scripts/`。
- 工作站:AMD EPYC 9654(96 核)、768 GB RAM、RTX 3090(24 GB VRAM)——可放心并行/大内存计算。
- 主要库:rasterio, pysheds, numpy, geopandas, scipy, scikit-learn, netCDF4,
  earthaccess, pystac-client, odc-stac, planetary-computer。
- ArcGIS Pro 仅用于最终可视化;所有分析在 Python/VSCode 中完成。

## 空间参考铁律(违反 = 最昂贵的错误)
- 标准投影:**UTM Zone 29N (EPSG:32629)**,10m master grid(`dem_utm10.tif`)。
- 脚本从参考 DEM 自动探测空间参数,**不要硬编码**。
- **任何几何/面积计算前必须先核验 CRS**:geographic(度)会导致面积算成 ~0 km²
  (历史教训:`dem_clip.tif` 曾误为 EPSG:4326)。
- 用 UTM 真实几何面积,**禁止 pixel-count 推面积**。
- 已知待修:用 `02h_rebuild_ref_from_dem.py` 重建全 AOI 参考网格
  (现有索引仅覆盖 ~7% AOI,是光谱处理的硬前提)。
- 协调 S1 mosaic 与 S2 mosaic 之间 ~30m 的 bounds 偏移。

## 数据处理铁律
- **S2 PB 04.00+ 必须做 BOA_ADD_OFFSET 修正(offset = -1000)**,否则暗蚀变目标
  在 band ratio 上误差 ~44%。
- **ASTER SWIR (B04–B09) 自 2008-04 起永久失效,绝不纳入处理**;用 EMIT 替代 SWIR。
- 禁止细→粗降采样(S2 10m→60m 禁止);粗→细上采样可接受。
- SAR speckle 用自适应阈值 `max(P90, floor)`,不要用固定 dB 阈值(否则 >77% AOI 命中)。
- 水文在**完整 DEM mosaic** 上跑,不要在裁剪后的 AOI 上跑(避免上游集水区截断)。
- **EMIT 专项**:
  - NC 结构非标准:wavelengths/coordinates 在子组里,不在 root;reflectance shape (rows×cols×285)。
  - `good_wavelengths` flag 为权威;水汽波段严格不等号过滤 → 244/285 有效波段。
  - 矿物处理前先施加 `reflectance > 0.6` 全局云掩膜(参考场 ~33% 云有残留)。
  - 矿物字典 `MINERAL_SPECTRA / MTMF_TARGETS / BD_FEATURES / CROSTA_PCA_BANDS`
    已在 `1_download_emit.py` 中定义,复用,勿另起一套。

## 数据源状态(已就绪)
Copernicus DEM 30m ✅ · Sentinel-2 L2A 10m ✅(BOA offset 已校正)· Sentinel-1 GRD ✅ ·
ASTER TIR/VNIR ✅ · EMIT L2A 60m ✅(244 波段,95.2% AOI,主力高光谱源)·
ALOS-2 PALSAR-2 ✅ · Landsat 9 ✅(Planetary Computer)。
EnMAP ⚠️ 降级(质量差)· PRISMA ⚠️ Phase 2(无开放 API)。

## 当前状态
- Alluvial gold 管线(P6,纯 DEM 水文)已端到端完成:TWI/SPI/slope/flow-acc/palaeochannel,
  fuzzy-gamma overlay(γ=0.90, Bonham-Carter 1994),SAR 36 景时序,MNDWI;
  最终 300 靶区(15 Priority / 6 Regional / 279 Qualified)→ SHP/KMZ/CSV/GPKG。

## 下一步(本分支 feature/02e-emit-processing 的目标)
实现 `02e_emit_processing.py` —— P1–P5 共享的 EMIT 光谱引擎,六步:
1. SAM + Pearson(60:40),13 矿物 — 报告 §4.3
2. Local-RX 全谱异常,99px 外窗 / 11px 内窗 — 方案 §6.1
3. MTMF 弱异常,6 目标(Nd³⁺/Al-OH/Fe/CO₃/MgOH/综合)— 方案 §6.3
4. 10 个 Band Depth 特征 — 报告 §4.4
5. Crosta PCA-REE(580/740/800/870nm)— 方案 §6.4
6. FCLS 13 矿物全约束解混(端元:PPI 局部 + USGS 库)— 方案 §6.2
输入:`01_data/processed/emit/` 下的反射率 tif、`emit_wavelengths.json`、`emit_mineral_band_index.json`。
输出:`01_data/processed/emit/`;报告 JSON → `04_reports/emit/`。
完成验证后进入按优先级逐矿成图,第一个为 P1 Li-Pegmatite(诊断矿物 Muscovite/Lepidolite/Spodumene/Cookeite,主特征 Al-OH 2200nm)。

## 精度/收敛指标(方案 §11)
- RX 显著性:高置信区 p<0.001
- FCLS 重建误差:<0.015
- MTMF 不可行度:<0.8
- 多证据一致性:≥4/6
- 跨分辨率叠合(EnMAP+EMIT+S2):≥70%

## 工作习惯
- 复杂改动先 **plan mode**,审核后再执行。
- 每完成一个脚本/管线步骤就 **git commit**(本分支),message 写清「做了什么、为什么」。
- 改动 CRS / 重投影 / 面积逻辑时格外谨慎,改完务必验证 CRS 与面积合理性。
- 写新脚本前先读现有 `1_download_emit.py` 与 `2.x gold` 脚本的写法风格,保持一致。
- 不在 git 提交大栅格(.tif/.nc/.gdb 等已在 .gitignore 排除)。
