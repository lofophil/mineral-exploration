# Li-Pegmatite 锂矿识别 — 专项运算方案

> 第一个落地的矿物线,用于验证多源收敛全流程。
> 诊断特征:Al-OH 2200nm(Muscovite 为 EMIT 最强诊断矿物)
> 权威空间基准:`01_data/processed/dem/dem_utm10.tif`(UTM 29N / EPSG:32629 / 10m)

---

## 一、基础数据清单 + 坐标空间匹配保障

### 1.1 Li 需要的基础数据(4 源)

| 源 | 输入文件 | 原生分辨率 | 在 Li 中的作用 | 产出证据层 |
|---|---|---|---|---|
| **EMIT** | `01_data/processed/emit/emit_rfl_244bands_60m.tif` | 60m | 高光谱主力(Al-OH 诊断) | FCLS 丰度 · MTMF Al-OH · Crosta PC-Li · BD_AlOH_2200 |
| **Sentinel-2** | `01_data/processed/sentinel2/s2_dry_median_10m.tif` | 10m | 硅化 + 红土排除 | Silica_proxy · Fe_oxide_index · Laterite_Intensity |
| **SAR(S1+ALOS-2)** | `03_processed_data/sentinel1/` + `01_data/raw/alos2/` | 10/25m | 构造控制 | lineament_density · dist_to_lineament |
| **DEM** | `01_data/processed/dem/dem_utm10.tif` | 10m | **权威格网基准** | — (仅作对齐参考) |
| **端元库(前置)** | `03_processed_data/emit/endmembers_emit244.npz` | — | FCLS/MTMF/SAM 输入 | Spodumene·Lepidolite·Muscovite·Cookeite |

> Li 只用 13 端元中的 4 个 Li 矿物子集;建库时可一次建全 13,Li 取子集即可。

### 1.2 空间匹配保障(核心 — 三步协议)

**原则:extent 对齐 ≠ 像元对齐。叠加要求所有层在同一格网上像元逐一重合。**

**Step A — 锁定唯一权威格网**
读 `dem_utm10.tif` 一次,提取 `crs / transform / width / height`,作为所有层的目标格网。整个 Li 流程只认这一个格网,不允许任何层自定义格网。

**Step B — 各层 reproject 到精确格网(显式传参,禁止自动推算)**
```
对每个证据层:
  rasterio.warp.reproject(
      dst_crs       = ref.crs,
      dst_transform = ref.transform,   # ← 显式传,不让 GDAL 自己算
      dst_width     = ref.width,
      dst_height    = ref.height,
      resampling    = bilinear)        # 连续量用 bilinear;离散/掩膜用 nearest
```
- **粗→细允许**:EMIT 60m→10m、ALOS-2 25m→10m(上采样)
- **细→粗禁止**:S2 10m→60m 一律禁止
- S1/S2 的 ~30m 偏移:两者都对齐到 dem_utm10 即自动消除(不要互相对齐)
- `dist_to_lineament`:先在 SAR 原生分辨率提取线性构造,**对齐到 10m 格网后**再算欧氏距离,保证距离是真实米数

**Step C — 对齐验证闸门(每层必过)**
```
def assert_aligned(path, ref):
    with rasterio.open(path) as d:
        assert d.crs == ref.crs
        assert d.transform.almost_equals(ref.transform, precision=1e-6)
        assert (d.width, d.height) == (ref.width, ref.height)
```
进 feature_stack 前对每层跑一遍,**失败即停**。这一步杜绝你记录的最高代价失败模式(CRS/格网错位)。

---

## 二、模型与计算方式

### 2.1 各证据层算法

| 证据层 | 来源 | 算法 | 依据 |
|---|---|---|---|
| `BD_AlOH_2200` | EMIT | Band Depth 三点连续统去除(2100/2200/2290nm) | 框架 §4.4 |
| `Crosta PC-Li` | EMIT | 定向 PCA(2200/2350/1400/2170nm),按载荷选 PC + 定符号 | V3 §6.4 |
| `MTMF Al-OH` | EMIT | MNF 降维 → Muscovite 匹配滤波,MF score + infeasibility | V3 §6.3 |
| `FCLS 丰度` | EMIT | 全约束最小二乘解混(Spodumene+Lepidolite+Muscovite+Cookeite) | V3 §6.2 |
| `Silica_proxy` | S2 | 波段比值(硅化指示) | V3 §7.1 |
| `Fe_oxide_index` | S2 | B4/B2(红土排除) | V3 §6.6 |
| `Laterite_Intensity` | S2 | 红土强度指数(叠加时反向作校正) | V3 §7.1 |
| `dist_to_lineament` | SAR | Hough 提取线性构造 → 欧氏距离变换(反向) | V3 §7.1 |

> EMIT 四层在 02e 里产出(MNF 算一次供 MTMF 复用)。BD 先跑,验证波长索引正确后再跑重型模块。

### 2.2 加权叠加(S4)

**Fuzzy-gamma overlay,γ=0.90**(Bonham-Carter 1994 MPM 标准,与金矿一致),7 层权重:

```
FCLS Al-OH 丰度        0.28
MTMF Al-OH             0.18
Crosta PC-Li           0.12
BD_AlOH_2200           0.12
构造距离反演           0.12   (dist_to_lineament 反向)
Silica_proxy           0.10
红土校正               0.08   (Laterite_Intensity 反向)
─────────────────────────
                       1.00   → favourability_Li.tif (0–1)
```
各层先做 P1–P99 归一化到 0–1,再做 fuzzy-gamma 组合。

### 2.3 地质规则推断 + 靶区提取(S5)

**Li 规则集(§6.6,AND 逻辑,满足 N 条计置信度):**

| # | 规则 | 阈值 |
|---|---|---|
| ① | FCLS spodumene/lepidolite 丰度 | >0.08 |
| ② | BD_AlOH_2200 | >0.06 |
| ③ | Fe_oxide_index(排红土) | <0.85 |
| ④ | Silica_proxy(硅化) | >0.65 |
| ⑤ | 到 SAR 线性构造距离 | <1,500m |
| ⑥ | Laterite_Intensity | <0.7 |

**4/6 → Medium confidence;5/6 → High confidence**

提取流程(§7.2 十步,Li 适用):候选掩膜 → 红土可信度调整 → Local-RX 交叉验证(保留 RX 显著区内候选)→ 最小面积过滤(剔除 <0.1 km²)→ 人工地质复核 → 置信度分级 → 排序 `综合异常分 × 置信度 × 面积` → 矢量输出。

---

## 三、过程文件与结果保存

### 3.1 目录与命名

```
03_processed_data/
├── emit/                              【EMIT 证据层 · 60m 原生】
│   ├── emit_BD_AlOH_2200.tif
│   ├── emit_PC_Li.tif
│   ├── emit_MTMF_AlOH_LiPeg.tif
│   ├── emit_MTMF_AlOH_LiPeg_infeas.tif
│   ├── emit_FCLS_Spodumene.tif
│   ├── emit_FCLS_Lepidolite.tif
│   ├── emit_FCLS_Muscovite.tif
│   ├── emit_FCLS_Cookeite.tif
│   ├── endmembers_emit244.npz         (前置端元库)
│   └── evidence_manifest.json
├── indices/                           【S2 指数 · 10m 原生】
│   ├── s2_Silica_proxy.tif
│   ├── s2_Fe_oxide_index.tif
│   └── s2_Laterite_Intensity.tif
├── sentinel1/                         【SAR 构造】
│   ├── sar_lineament_density.tif
│   └── sar_dist_to_lineament.tif
├── feature_stack/                     【对齐后的 Li 特征栈 · 10m】
│   └── feature_stack_Li_10m.tif       (多波段:7 证据层全部对齐 dem_utm10)
└── model_outputs/                     【Li 成果】
    ├── favourability_Li.tif           (10m, 0–1)
    ├── targets_Li_candidate.tif       (规则掩膜)
    ├── targets_Li.shp (+ .dbf/.shx/.prj)
    ├── targets_Li.kmz
    └── li_ranking_table.csv           (T-01…T-N + 置信度 + 面积 + GPS 边界)
```

### 3.2 报告与最终交付

```
04_reports/li/                         【QC 与过程报告】
├── li_alignment_check.json            (每层对齐验证结果)
├── li_evidence_qc.json                (覆盖率/NaN/值域)
└── li_rule_stats.json                 (各规则命中像元数 + 置信度分布)

05_results/                            【最终交付】
├── maps/Li_priority_map_A3.pdf        (ArcGIS Pro 出图)
├── rasters/favourability_Li_10m.tif
└── tables/targets_Li_ranked.csv
```

### 3.3 保存约定

- 所有证据层:单波段 float32 GeoTIFF,`compress=deflate`,NoData=-9999
- 证据层在**原生分辨率**保存一份(03_processed_data/{源}/),对齐 10m 版只在 feature_stack 内
- `evidence_manifest.json` 记录每层:算法 / 目标矿物 / 值域 / 有效覆盖率 / 源分辨率
- 矢量统一 EPSG:32629;KMZ 导出时转 WGS84(EPSG:4326)供 Google Earth

---

## 四、Li 数据流(一图看全)

```
端元库(02d) ─┐
              ├─► EMIT 02e ─► BD/Crosta/MTMF/FCLS (60m) ─┐
emit_rfl ─────┘                                          │
                                                         │  reproject→
s2_dry_median ─► Silica/Fe_oxide/Laterite (10m) ─────────┤  dem_utm10
                                                         │  (10m 精确格网)
S1+ALOS-2 ─► lineament → dist_to_lineament ──────────────┤  +对齐验证闸门
                                                         │
                                          ┌──────────────┘
                                          ▼
                          feature_stack_Li_10m.tif (7层)
                                          │ Fuzzy-gamma γ=0.90
                                          ▼
                          favourability_Li.tif (0–1)
                                          │ §6.6 规则 + §7.2 十步
                                          ▼
                          targets_Li.shp/.kmz + 排序表
                                          │
                                          ▼
                          05_results/ (PDF A3 / SHP / KMZ)
```

---

## 五、执行顺序(给 Claude Code)

| 步 | 脚本 | 产出 | 前置 |
|---|---|---|---|
| 1 | `02d_build_endmembers` | endmembers_emit244.npz | — |
| 2 | `02e_emit_processing`(Li 子集) | emit/ 4 证据层 | 1 |
| 3 | `02f_s2_indices`(Li 子集) | indices/ 3 层 | — |
| 4 | `02h_sar_lineaments` | sentinel1/ 2 层 | — |
| 5 | `03a_build_feature_stack`(Li) | feature_stack_Li_10m.tif + 对齐验证 | 2,3,4 |
| 6 | `04a_weighted_overlay`(Li) | favourability_Li.tif | 5 |
| 7 | `05a_rule_inference`(Li) | targets_Li.* | 6 |
| 8 | `06a_export`(Li) | 05_results/ Li 交付 | 7 |

> 步 2/3/4 互相独立,可并行;建议先单独跑步 2(EMIT)的 BD 模块验证波长索引,再往下。

---
*Li 专项方案 · 跑通后,REE/Coltan/Rutile/Vanadium 复用 03a–06a 骨架,仅替换证据层与权重/规则配置。*
