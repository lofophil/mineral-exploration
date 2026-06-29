# 02 — P6 Alluvial Gold（砂金）✅ 完成

砂金无光谱诊断吸收，识别基于**地貌 + 水文 + SAR 扰动 + 水体邻近**的多规则收敛。
分支：`master`。脚本前缀 `2.`。

## 执行顺序与产出

| 步 | 脚本 | 功能 | 主要产出 |
|---|---|---|---|
| 1 | `2.0gold_hydrology.py` | DEM 水文引擎（完整 mosaic、UTM 29N，不裁 AOI） | `hydro_{twi,slope_deg,flowacc,palaeo,stream_network,filled_dem}.tif` |
| 2 | `2.1gold_evidence.py` | 4 个 DEM 证据层对齐 + 百分位归一化（方向统一「大=有利」） | `gold_ev_{twi,palaeo,slope,flowacc}.tif` |
| 3 | `2.3gold_overlay.py` | 模糊γ叠加（远景分）+ 地质规则计数（rules_met） | prospectivity + rules_met（纯 DEM 阶段 4/6 规则，置信封顶 Medium） |
| 4 | `2.4gold_targets.py` | 靶区矢量化 + 优先级分级 + 导出（整合版） | SHP/KMZ/CSV，四层分级 |
| 5 | `2.5gold_sar.py` | S1 时序（逐景 SNAP → 季内 std + 年际趋势 → 规则⑤） | SAR 扰动指数 + 规则⑤布尔层 |
| 6 | `2.6gold_mndwi.py` | MNDWI 水体邻近（规则⑥，<200m） | `mndwi.tif` + `water_mask.tif` |
| 7 | `2.7gold_final.py` | **六规则最终整合（10m UTM，解封高置信）** | 最终 prospectivity + 靶区 SHP/KMZ/CSV/GPKG |

## 六条规则

| # | 规则 | 来源 |
|---|---|---|
| ① | TWI 高（汇水/低洼） | DEM |
| ② | 古河道 palaeochannel | DEM |
| ③ | 坡度小（★反向归一化） | DEM |
| ④ | 流量累积高（log1p 压缩长尾） | DEM |
| ⑤ | SAR 季内/年际扰动 >1 dB（采矿翻动/河道摆动） | S1 |
| ⑥ | MNDWI 水体邻近 <200 m | S2 |

## 置信度解封逻辑

- 纯 DEM 阶段（步 3–4）：仅 4/6 规则可用 → `confidence_cap="Medium"`，**绝不输出高置信**。
- 接入 SAR + MNDWI 后（步 7）：**≥5 条 = High，3–4 条 = Medium**，解封。

## 优先级排序

`Priority_Score = 远景分 × 置信因子 × (1 + Channel占比)`，奖励「在活动河道上」，
不让面积主导。四层交付分级：

- **Priority**：Medium(4/4) + 在河道 + 非超大块 → 可直接野外淘洗
- **Regional**：超大面积块 → 区域性河道走廊，需沿支流细分
- **Qualified**：其余 Medium / 河道型 Low → 次级目标
- **Candidate**：河谷型 Low → 留档待确认

全部靶区按 Priority_Score 排序、统一编号 `T-001…`，不丢弃任何候选。
