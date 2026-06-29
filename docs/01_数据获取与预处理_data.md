# 01 — 数据获取与预处理

下载脚本位于 `02_scripts/1.download_*.py`，按数据源各自获取并预处理到 `01_data/`。
所有大栅格不进 git，由这些脚本可复现重建。

## 脚本清单

| 脚本 | 数据源 / 端点 | 产出 |
|---|---|---|
| `1.download_dem.py` | Copernicus DEM | DEM mosaic / clip / boundary |
| `1.download_emit.py` | EMIT L2A RFL（earthaccess / NASA） | `emit_rfl_244bands_60m.tif` + `emit_wavelengths.json` + `emit_mineral_band_index.json` |
| `1.download_sentinel2.py` | Sentinel-2 L2A | 旱季中值 mosaic（10m / 20m） |
| `1.download_sentinel1.py` | Sentinel-1 GRD | 逐景原始 GRD（供砂金 SAR 时序） |
| `1.download_landsat.py` | Landsat C2 L2（Planetary Computer，collection `landsat-c2-l2`） | 旱季中值 30m |
| `1.download_aster.py` | ASTER L1T | ⚠️ 仅 VNIR/TIR 可用，SWIR 已损坏 |
| `0.document name.py` | — | 目录树扫描，生成结构文档 |

## 关键 STAC 端点

| 源 | 端点 |
|---|---|
| EMIT / NASA | `earthaccess` |
| Planetary Computer | `https://planetarycomputer.microsoft.com/api/stac/v1`（`landsat-c2-l2`） |
| DE Africa | `https://explorer.digitalearth.africa/stac`（`alos_palsar_mosaic`；`MissingLink` 警告无害） |
| DLR EOC | `https://geoservice.dlr.de/eoc/ogc/stac/v1`（EnMAP L2A） |

## 预处理铁律

1. **EMIT `.nc` 非标准结构**：波长与坐标在子组、非根变量；`good_wavelengths` 标志权威
   （244/285 有效波段）；反射率 >0.6 作云掩膜。
2. **S2 BOA_ADD_OFFSET 校正**（Processing Baseline ≥04.00，覆盖全部 2023–2026 旱季数据）：
   `反射率 = (DN − 1000) / 10000`。未校正则 Fe-oxide 比值带 ~44% 误差。
   **mosaic 已校正 → 下游脚本 `APPLY_BOA_OFFSET = False`，不可二次校正。**
3. **DEM 全图算水文再裁**：流量累积须在完整 mosaic 上算，否则边界外上游汇水被截为 0，
   TWI / 主干河网判定全错。重投影到 UTM 29N 后全图算，裁剪留到证据层步骤。
4. **CRS**：`dem_clip.tif` 曾误为 EPSG:4326 → 面积计算全错。统一用
   `dem_utm10.tif`（EPSG:32629, 10m）作面积/几何基准。
5. **ASTER SWIR（B04–B09）自 2008-04 永久损坏** → 不使用。
6. **EnMAP** Kenema 全区不可用（单景覆盖 ≤9.8%、质量差）→ EMIT 60m 为确认主力高光谱源。

## 安全开关

- `CONFIRM_DOWNLOAD = False` 模式：脚本默认不实际下载，确认后再开。
- 脚本从参考 DEM 自动探测空间参数（CRS/分辨率/范围），不硬编码。
