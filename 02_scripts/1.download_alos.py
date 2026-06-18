#!/usr/bin/env python3
"""
ALOS-2 PALSAR-2 下载 —— Digital Earth Africa (DE Africa) STAC  [端点已确认]
以本地已处理 DEM 为空间基准（范围+投影），ALOS-2 保留原生 25m。
AOI: Kenema District, Sierra Leone

用途：V3 sample-free 方案的 L 波段构造证据层（Coltan 构造控制断裂线性提取）。

空间基准策略（按用户确认）：
  · 范围(bounds) + 投影(CRS)  ←  取自 03_processed_data/dem/ 的已处理 DEM
  · 分辨率                    ←  保留 ALOS-2 原生 25m（不重采样到 DEM 的 30m）
  理由：SAR 重采样到 30m 会模糊线性构造边缘；25m 对断裂提取更有利。
        最终特征叠加阶段再统一重采样。

数据形态：ALOS/PALSAR 年度镶嵌，已多次过境合成、无云、覆盖完整。
  · L 波段 HH + HV 双极化，25m。ALOS-2 部分为 2015-2020 逐年。
  · 存 DN 值；转 dB(gamma0=10*log10(DN^2)-83.0) 留到 SAR 处理阶段。

确认信息（2026-06）：
  STAC      : https://explorer.digitalearth.africa/stac
  Collection: alos_palsar_mosaic
  S3 桶     : s3://deafrica-input-datasets/alos_palsar_mosaic/  (af-south-1, 匿名)

前置：
  pip install pystac-client odc-stac rioxarray rasterio
"""

import os
import re
from pathlib import Path
import rasterio
from rasterio.warp import transform_bounds
from pystac_client import Client
import odc.stac
import rioxarray  # noqa: F401

# ── rasterio 匿名读取 + 区域（DE Africa 桶在 af-south-1）──────────────────
os.environ["AWS_NO_SIGN_REQUEST"] = "YES"
os.environ["AWS_DEFAULT_REGION"] = "af-south-1"

# ── 端点（已确认）──────────────────────────────────────────────────────────
STAC = "https://explorer.digitalearth.africa/stac"
COLLECTION = "alos_palsar_mosaic"

# ── DEM 空间基准（已处理的裁剪 DEM，作为范围+投影基准）────────────────────
DEM_PATH = Path(r"D:\mineral exploration\01_data\processed\dem\dem_clip_utm29n_30m.tif")

OUT_DIR = Path(r"D:\mineral exploration\01_data\raw\alos2")
RES = 25                       # 保留 ALOS-2 原生 25m

# 年份：最近五年逐年各存一份（备用档案）
YEARS = ["2018", "2019", "2020", "2021", "2022"]
# 是否在逐年下载后，额外生成一张多年中值合成（降噪用；中值抗单年异常噪声）
MAKE_MEDIAN_COMPOSITE = True

# 安全开关：先 False 看清单，确认后改 True 下载
CONFIRM_DOWNLOAD = True


def read_dem_reference(dem_path: Path):
    """从 DEM 读取空间基准：CRS、bounds（DEM 自身 CRS 下）、bbox（WGS84，供 STAC 检索）。"""
    with rasterio.open(dem_path) as ds:
        dem_crs = ds.crs
        dem_bounds = ds.bounds            # (left, bottom, right, top) in DEM CRS
        dem_res = ds.res                  # (xres, yres)
        # STAC 检索要 WGS84 经纬度 bbox
        bbox_wgs84 = transform_bounds(dem_crs, "EPSG:4326",
                                      dem_bounds.left, dem_bounds.bottom,
                                      dem_bounds.right, dem_bounds.top)
    return dem_crs, dem_bounds, dem_res, list(bbox_wgs84)


def main():
    # ── 1. 以 DEM 确定空间基准 ────────────────────────────────────────────
    if not DEM_PATH.exists():
        print(f"找不到 DEM 基准文件: {DEM_PATH}")
        return
    dem_crs, dem_bounds, dem_res, bbox_wgs84 = read_dem_reference(DEM_PATH)
    print("空间基准 DEM:", DEM_PATH.name)
    print(f"  CRS       : {dem_crs}")
    print(f"  DEM 分辨率: {dem_res[0]:.1f} x {dem_res[1]:.1f}  (ALOS-2 将保留 {RES}m)")
    print(f"  bounds(DEM CRS): {tuple(round(b,1) for b in dem_bounds)}")
    print(f"  bbox(WGS84 供检索): {[round(b,4) for b in bbox_wgs84]}\n")

    # ── 2. STAC 检索（用 DEM 推出的 WGS84 bbox）──────────────────────────
    cat = Client.open(STAC)
    coll_ids = [c.id for c in cat.get_collections()]
    if COLLECTION not in coll_ids:
        print(f"未找到 collection '{COLLECTION}'。可用的 alos/palsar 相关:")
        for cid in coll_ids:
            if "alos" in cid.lower() or "palsar" in cid.lower():
                print("   -", cid)
        return

    items = list(cat.search(collections=[COLLECTION], bbox=bbox_wgs84,
                            max_items=200).items())
    print(f"AOI 内年度镶嵌瓦片命中: {len(items)} 个")
    if not items:
        print("空结果。检查 DEM 范围或 collection。")
        return

    def item_year(it):
        # it.datetime 为 None；年份在 properties 的 end_datetime / start_datetime
        for key in ("end_datetime", "start_datetime", "datetime"):
            v = it.properties.get(key)
            if v:
                return str(v)[:4]
        # 兜底：从资产路径里抓年份 .../alos_palsar_mosaic/2020/...
        for a in it.assets.values():
            m = re.search(r"/alos_palsar_mosaic/(\d{4})/", a.href)
            if m:
                return m.group(1)
        return "?"

    sel = [(item_year(it), it) for it in items]
    sel = [(y, it) for y, it in sel if y in YEARS]
    print(f"选定年份 {YEARS}: {len(sel)} 个瓦片\n")
    for yr, it in sorted(sel, key=lambda x: x[0]):
        print(f"  {yr}  {it.id}")
        print(f"     资产: {','.join(sorted(it.assets.keys()))}")

    if not CONFIRM_DOWNLOAD:
        print("\n【预览模式】确认清单（年份/资产 hh,hv）无误后，把 CONFIRM_DOWNLOAD 改 True。")
        return

    # ── 3. 下载：逐年各存一份（备用），范围/投影对齐 DEM，保留 25m ─────────
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    import xarray as xr
    yearly_ds = {}    # 年份 -> 该年 dataset（含 hh/hv），供后面中值合成

    for yr in YEARS:
        yr_items = [it for y, it in sel if y == yr]
        if not yr_items:
            print(f"  {yr}: 无瓦片，跳过")
            continue
        dest = OUT_DIR / f"ALOS2_PALSAR_{yr}_HH_HV_25m_DEMaligned.tif"
        try:
            ds = odc.stac.load(
                yr_items,
                crs=dem_crs,                          # 投影对齐 DEM
                resolution=RES,                       # 保留 25m
                x=(dem_bounds.left, dem_bounds.right),    # 范围对齐 DEM
                y=(dem_bounds.bottom, dem_bounds.top),
            )
            ds = ds.compute()
            # odc-stac 默认带一个长度为1的 time 维 → 压掉，否则 to_raster 报 4D 错
            if "time" in ds.dims:
                ds = ds.isel(time=0, drop=True)
            ds.rio.write_crs(dem_crs, inplace=True)
            keep = [v for v in ds.data_vars if v.lower() in ("hh", "hv")]
            ds = ds[keep] if keep else ds
            yearly_ds[yr] = ds
            if dest.exists():
                print(f"  {yr} 已存在，跳过写盘: {dest.name}")
            else:
                ds.rio.to_raster(dest)
                print(f"  {yr} 完成: {dest.name}")
        except Exception as e:
            print(f"  {yr} 失败: {e}")

    # ── 4. 多年中值合成（降噪；中值抗单年异常噪声）──────────────────────────
    if MAKE_MEDIAN_COMPOSITE and len(yearly_ds) >= 2:
        comp_dest = OUT_DIR / (
            f"ALOS2_PALSAR_{min(yearly_ds)}-{max(yearly_ds)}_median_HH_HV_25m_DEMaligned.tif")
        if comp_dest.exists():
            print(f"\n中值合成已存在，跳过: {comp_dest.name}")
        else:
            print(f"\n生成 {len(yearly_ds)} 年中值合成 ...")
            try:
                # 沿新维度(year)堆叠各年，按像元取中值
                stacked = xr.concat(list(yearly_ds.values()), dim="year")
                median = stacked.median(dim="year", skipna=True)
                median.rio.write_crs(dem_crs, inplace=True)
                median.rio.to_raster(comp_dest)
                print(f"中值合成完成: {comp_dest.name}")
            except Exception as e:
                print(f"中值合成失败: {e}")
    elif MAKE_MEDIAN_COMPOSITE:
        print("\n可用年份不足 2 年，跳过中值合成。")

    print("\n已对齐 DEM 范围+投影，分辨率保留 25m。存的是 DN 值。")
    print("产出：①逐年各一份(备用档案) ②多年中值合成(降噪，用于后续构造提取)")
    print("下一步(05_sar_texture)：①斑点滤波(Refined Lee) ②转 dB ③GLCM 纹理 ④边缘/Hough 提取断裂线性。")
    print("注：SAR 是 L 波段，穿透云、无需除云；要处理的是相干斑噪声(speckle)。")


if __name__ == "__main__":
    main()