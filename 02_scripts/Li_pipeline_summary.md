# Li-Pegmatite 远景区识别流程复盘（V3 Phase-2 P1）

> Kenema District, Eastern Province, Sierra Leone · AOI ≈ 9,612 km²
> 方法：V3 "Pure Remote Sensing Spectral Anomaly Mapping"（无样本/非监督）
> 状态：**Li 线收官**。端元库 → EMIT 光谱 → S2 指数 → DEM 构造 → 加权叠加 → 排序靶区，完整闭环。

---

## 0. 一句话结论

在深风化红土 + 95% 密林覆盖的客观条件下，**EMIT/S2 直接光谱证据对 Li 极弱（FCLS Li 丰度全 0、MTMF 极弱）**，Li 的定位最终由 **DEM 地形构造证据主导**，光谱退为弱/排除证据。这是 V3 间接策略的正确落地，也是本区 Li 只能定性为**弱–中等远景**的客观依据。

---

## 1. 脚本清单（执行顺序）

| 脚本 | 作用 | 关键产出 |
|---|---|---|
| `3.1Li_endmembers.py` | USGS splib07 → EMIT 244 波长端元矩阵 | `endmembers_emit244.npz`（**10 端元**） |
| `3.2Li_emit_spectral.py` | EMIT 轻模块：BD / Crosta / SAM | `emit_BD_AlOH_2200` / `emit_PC_Li` / `emit_SAM_*` / `emit_NDVI` |
| `3.3Li_emit_unmix.py` | EMIT 重模块：MNF / MTMF / FCLS | `emit_MTMF_AlOH_LiPeg(+infeas)` / `emit_FCLS_*` / `emit_FCLS_Li_ore` / `emit_FCLS_RMSE` |
| `3.4Li_s2_indices.py` | S2 红土/Al-OH 指数（全 AOI） | `s2_Fe_oxide_index` / `s2_AlOH_clay_index` / `s2_Laterite_Intensity` / `s2_NDVI` |
| `3.5Li_dem_lineaments.py` | **DEM 河谷/山脊线性构造（主力）** | `dem_lineament_density` / `dem_dist_to_lineament` / `dem_lineaments.gpkg` |
| `3.6Li_overlay.py` | 多证据 Fuzzy-gamma 叠加 + 降权 + 收敛门槛 | `favourability_Li.tif` |
| `3.7Li_targets.py` | 靶区提取 + 置信度分级 + 贴河剔除 + 排序 | `targets_Li.shp/.kmz/.csv` |

> `3.5Li_sar_lineaments.py` 为**废弃备份**（SAR 线性提取，密林下噪声主导，详见 §4）。Li 线不使用，保留备查。

---

## 2. 关键数据路径

**输入**
- EMIT 立方体：`01_data/processed/emit/emit_rfl_244bands_60m.tif`（244 band, float32, **0–1 反射率**, nodata=-9999, EPSG:32629, 1485×1847@60m）；波长 `emit_wavelengths.json` 键 `wavelengths_nm`
- S2 三组 mosaic：`01_data/processed/sentinel2/mosaic/s2_dry_median_{10m,20m,60m}*.tif`（**按 band description 读**；10m=B02/B03/B04/B08，20m=...B11/B12；0–1 BOA 反射率）
- DEM 主格网：`01_data/processed/dem/dem_utm10.tif`（10m UTM29N）
- **复用金矿水文成果**：`01_data/processed/gold/01_hydrology/`
  - `hydro_stream_network.tif`（**0/1 河网=谷线**）、`hydro_filled_dem.tif`（算脊线）、`hydro_twi.tif`（低地降权）
- USGS splib07：`01_data/raw/usgs_splib07/.../ASCIIdata_splib07a/`（ScienceBase `5807a2a2e4b0841e59e3a18d`）

**输出（10m，统一对齐到 S2 10m mosaic 网格 11082×8910）**
- 证据层：`03_processed_data/{emit,indices,dem}/`
- 有利度 + 靶区：`03_processed_data/model_outputs/`
- 交付：`05_results/tables/` · QC manifest：`04_reports/li/`

> **统一基准网格 = S2 10m mosaic（11082×8910）**，不是 dem_utm10。3.4/3.5/3.6/3.7 全部 reproject 对齐到此，保证像元逐一对应。

---

## 3. 端元矩阵（10 端元，已验证真实 splib07 样本）

| 角色 | 端元 | 样本 ID |
|---|---|---|
| Li | Muscovite | `Muscovite_GDS113_Ruby_ASDNGa_AREF` |
| Li | Spodumene | `Spodumene_HS210.1B_ASDFRc_AREF` |
| Li | Lepidolite | `Lepidolite_HS167.1B_ASDFRb_AREF` |
| Li | Cookeite | `Cookeite_CAr-1.a_104-150um_BECKb_AREF` |
| 背景 | Kaolinite | `Kaolinite_CM9_ASDNGb_AREF` |
| 背景 | Goethite | `Goethite_GDS134_ASDFRb_AREF` |
| 背景 | **Hematite** | `Hematite_HS45.3_ASDFRb_AREF` ← 补，降 RMSE |
| 背景 | **Gibbsite** | `Gibbsite_HS423.1B_ASDFRb_AREF` ← 补，红土 Al-OH 混淆控制 |
| 背景 | Quartz | `Quartz_HS32.1B_ASDFRc_AREF` |
| 背景 | Vegetation | `Lawn_Grass_GDS91_green_BECKa_AREF` |

- 2200nm Al-OH 校验：Muscovite BD=+0.296、Lepidolite BD=+0.107（PASS，验证波长对齐）

---

## 4. 关键决策与踩坑（核心经验）

1. **植被掩膜 NDVI<0.6 是 EMIT 光谱分析的前提**。AOI 均值 NDVI≈0.76，可分析裸露基质仅 **8.4% AOI（228,013 像元）**。绿/干植被纤维素吸收（~2100/2280nm）骑在 Al-OH 2200nm 上，不掩膜则 BD 全场为负。
2. **FCLS 必须含完整红土端元集**。8 端元时 RMSE=0.0947、Goethite 独大(0.853)；**补 Hematite+Gibbsite → 10 端元，RMSE 降至 0.0357**，Goethite 0.853→0.364、Hematite 接手 0.962。证实地表=赤铁矿主导红土壳。
3. **Li 直接光谱探测在本区不可行**（FCLS 四 Li 矿物 P95 全 0、MTMF MF P95=+0.019）。补端元后仍为 0 → 是**可信的真零**（红土覆盖），非噪声埋没。EMIT 定性为弱/排除证据。
4. **构造证据从 SAR 改为 DEM（方案 B）**。SAR 在密林失败：S1(C 波段)只见冠层纹理（43 线），ALOS(L 波段)噪声爆炸（万级碎线）。**DEM 地形直接反映基岩，不受植被红土干扰**。
5. **DEM 线性提取必须用汇流法，不能用 TPI**。TPI 给面状斑块（谷脊各 1172 万像元）→ 骨架破碎 → 仅 42 条短线。正解：**谷线=复用现成 0/1 河网；脊线=平滑 DEM 局部高点带（纯 scipy，避开 pysheds）** → Hough 提平直段（平直=构造控制）。
6. **pysheds 0.5 与 numba 不兼容**（`fill_depressions` → `KeyError: int64 generator`）。脊线改纯 scipy（`minimum_filter` 局部高点 + `skeletonize`），不依赖 pysheds。
7. **Fuzzy-gamma γ 从 0.9 降到 0.6**：γ=0.9 偏 OR，"任一层高就上位"导致椒盐。
8. **多源收敛门槛（V3 §8）是去椒盐关键**：构造/光谱/红土排除三组，**≥2 组达标(>P75)** 才保留，单层高的归零。
9. **三道降权保险**：NDVI 植被 k=0.7、Gibbsite 红土 Al-OH k=0.5、TWI 低地 k=0.6。
10. **靶区贴河伪影**：favourability 高值高度贴河（谷线源自河网，把有利度拉向河边）。ArcGIS 分色证实——**离河(N)靶区落在高地（真信号），贴河(Y)沿河成珠（伪影）**。最终 `3.7` **距河<500m 直接剔除**，离河靶区内部重新分级。
11. **ArcGIS 文件锁**：重跑前先在 ArcGIS 移除图层，否则 `.tif.ovr`/`.shp` 报 `Permission denied`。

---

## 5. 关键参数（顶部常量，可调）

**3.2/3.3（EMIT）**：`NDVI_THRESHOLD=0.60`、`CLOUD_REFL_MAX=0.60`、`MNF_K=25`、`FCLS_ASC_DELTA=30`（Σa=1.000 验证 OK）
**3.4（S2）**：`Laterite = 0.6·norm(Fe)+0.4·norm(B11)`、norm 用 P2–P98
**3.5（DEM 构造）**：`RIDGE_SMOOTH_SIGMA=3`、`RIDGE_WIN_M=600`、`HOUGH_MIN_LEN_M=800`、`HOUGH_THRESHOLD=12`、`DENSITY_RADIUS_M=1000`
**3.6（叠加）**：`GAMMA=0.60`、`NDVI_WEIGHT=0.7`、`GIBBSITE_WEIGHT=0.5`、`TWI_WEIGHT=0.6`、`CONV_PCT=75`、`CONV_MIN_GROUPS=2`、`MIN_BLOB_PX=100`
**3.7（靶区）**：`CAND_PCT=95`、`MIN_AREA_KM2=0.1`、`DIST_THR_M=1500`、`NDVI_THR=0.60`、`RIVER_THR_M=500`（贴河剔除）

**3.6 证据权重（重分配，反映"构造强、光谱弱"）**

| 证据 | 权重 | 组 |
|---|---|---|
| dem_lineament_density | 0.30 | structure |
| dem_dist_to_lineament（反向） | 0.10 | structure |
| s2_AlOH_clay_index | 0.15 | spectral |
| emit_BD_AlOH_2200 | 0.10 | spectral |
| emit_PC_Li | 0.08 | spectral |
| emit_MTMF_AlOH_LiPeg | 0.05 | spectral |
| emit_FCLS_Li_ore | 0.05 | spectral |
| s2_Fe_oxide_index（反向） | 0.04 | laterite |
| s2_Laterite_Intensity（反向） | 0.03 | laterite |

---

## 6. 最终成果

- `favourability_Li.tif`：P50=0.145 / P95=0.471（raw）→ 降权+收敛后整体压低，高值集中在离河高地构造带
- `targets_Li.{shp,kmz,csv}`：**离河高地靶区**（距河<500m 已剔除），相对分位分级 High/Medium/Low，按 `fav_mean × 置信度权重 × log(面积)` 排序
- 每靶区含：GPS 中心、面积、各证据均值、距构造、距河、满足规则(①②③④⑤)、置信度、排序分

**定性**：本区 Li 为弱–中等远景，靶区为**相对高值**而非绝对强异常。建议 High/Medium 靶区优先**野外溪流沉积物地球化学采样**验证（地表红土覆盖使遥感无法替代地化）。

---

## 7. 可复用骨架（→ P2–P5）

`3.1→3.7` 骨架可直接复用于 Coltan/Ta-Nb(P2)、REE(P3)、Rutile/Ti(P4)、Vanadium(P5)，按矿种替换：
- **端元**（3.1 ENDMEMBER_SPEC）、**诊断波段/指数**（3.2/3.4）、**证据权重与规则**（3.6/3.7）
- **不变的基础设施**：S2 10m 基准网格、NDVI 掩膜逻辑、红土端元集、DEM 构造证据、Fuzzy-gamma+收敛门槛、贴河剔除、ArcGIS 文件锁规避

> 注意各矿种是否同样"光谱弱、构造强"：Coltan/Ta-Nb 同受红土覆盖，预期与 Li 类似以构造为主；REE 可能在风化壳富集（离子吸附型），策略需调整。
