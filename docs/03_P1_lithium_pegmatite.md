# 03 — P1 Li-Pegmatite（锂辉石伟晶岩）✅ 完成

直接 Li 矿物 FCLS 因红土覆盖返**真零丰度** → 改**间接蚀变晕策略**（Al-OH muscovite 蚀变 +
构造控制 + 红土排除）。分支：`3Li`（归档 commit `cef1637`）。脚本前缀 `3.`。

## 执行顺序与产出

| 步 | 脚本 | 功能 | 主要产出 |
|---|---|---|---|
| 1 | `3.1Li_endmembers.py` | 构建端元矩阵（USGS splib07 → EMIT 244 波长，**10 端元**含红土 Hematite/Gibbsite） | `endmembers_emit244.npz`（E/names/roles/wl_nm）+ QC |
| 2 | `3.2Li_emit_spectral.py` | EMIT 轻模块：NDVI<0.4 掩膜 + BD_AlOH_2200 连续统去除 + Crosta PC-Li + SAM | `emit_BD_AlOH_2200.tif` / `emit_PC_Li.tif` / SAM 层 |
| 3 | `3.3Li_emit_unmix.py` | EMIT 重模块：MNF + MTMF（muscovite Al-OH 弱信号）+ FCLS 8 端元解混 | `emit_MTMF_AlOH_LiPeg.tif`/`_infeas.tif` / `emit_FCLS_*.tif` |
| 4 | `3.4Li_s2_indices.py` | S2 红土/Al-OH 蚀变指数（全 AOI） | `s2_{Fe_oxide,AlOH_clay,Laterite_Intensity,NDVI}.tif` |
| 5 | `3.5Li_dem_lineaments.py` | DEM 地形线性构造（汇流法：河谷线复用河网 + 山脊线 scipy 局部高点 → Hough） | `dem_lineament_density.tif` / `dem_dist_to_lineament.tif` |
| 6 | `3.6Li_overlay.py` | 多证据 Fuzzy-gamma 叠加（**γ=0.90**）+ NDVI 降权 + Gibbsite 排除 | `favourability_Li.tif`(+`_raw`) |
| 7 | `3.7Li_targets.py` | 靶区提取 + 5 规则评估 + 置信度分级 + 排序 | `targets_Li.{shp,kmz,csv}` → 同步 `05_results/` |

## 关键方法点

- **端元矩阵必须 10 端元**：含 Hematite + Gibbsite 才足以约束红土光谱空间；
  8 端元欠定（FCLS RMSE 0.095 vs 10 端元 0.036）。
- **NDVI 掩膜**：3.2 用 NDVI<0.4，3.3 沿用 NDVI<0.6 保持空间一致；密植被置 NoData。
- **波长有效性自检**：红边 R(850)>R(660) + 三点 snap 容差，不靠 BD 正负判定。
- **间接策略已验证正确**：直接 FCLS 返真零是红土覆盖所致，蚀变晕路径是唯一可行解。
- **Fuzzy-gamma γ=0.90**：各层 P2–P98 归一化 → 反向层取 1−x → 加权组合。
- **构造证据**：SAR 线性体提取失败 → 改汇流法（谷线=河网，脊线=平滑 DEM 局部高点 → 骨架化 → Hough）。

## 复用资产（被 P2 引用）

- `emit_BD_AlOH_2200.tif`、`emit_SAM_Muscovite.tif` → P2 的 Al-OH 共生软约束（证据 B）
- `dem_dist_to_lineament.tif` → P2 的构造距离衰减（证据 C）
- `endmembers_emit244.npz` 的 `role='background'` 标记（Goethite/Hematite/Gibbsite）→ P2 第一铁律来源
