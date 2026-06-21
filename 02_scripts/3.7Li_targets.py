# -*- coding: utf-8 -*-
"""
3.7Li_targets.py —— Li 靶区提取 + 置信度分级 + 排序（Li 线收官，§6.6/§7.2/§8）

流程
  favourability_Li ≥ P95 → 候选掩膜 → 形态学闭合 → 连通域 → 最小面积过滤(0.1km²)
  → 多边形矢量化 → 逐靶区评估 5 条规则 → 置信度(High/Medium/Low) → 排序
  → 输出 SHP + KMZ + CSV

输入  03_processed_data/
  model_outputs/favourability_Li.tif
  dem/dem_dist_to_lineament.tif · indices/s2_AlOH_clay_index.tif / s2_Fe_oxide_index.tif / s2_NDVI.tif
  emit/emit_BD_AlOH_2200.tif
输出  03_processed_data/model_outputs/
  targets_Li.shp / .kmz / .csv  ·  05_results/ 同步交付

运行
  conda run -n sierraleone python "D:/mineral exploration/02_scripts/3.7Li_targets.py"
"""

from pathlib import Path
import json, warnings
import numpy as np
import rasterio
from rasterio.warp import reproject
from rasterio.enums import Resampling
from rasterio.features import shapes
from scipy.ndimage import binary_closing, label, distance_transform_edt
import geopandas as gpd
from shapely.geometry import shape as shp_shape

warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT     = Path("D:/mineral exploration")
MODEL    = ROOT / "03_processed_data/model_outputs"
DEM_DIR  = ROOT / "03_processed_data/dem"
IDX_DIR  = ROOT / "03_processed_data/indices"
EMIT_DIR = ROOT / "03_processed_data/emit"
HYDRO_DIR= ROOT / "01_data/processed/gold/01_hydrology"
RESULTS  = ROOT / "05_results"
QC_DIR   = ROOT / "04_reports/li"

FAV_TIF       = MODEL / "favourability_Li.tif"
CAND_PCT      = 95          # 候选下限分位
MIN_AREA_KM2  = 0.1         # 最小靶区面积
DIST_THR_M    = 1500        # 规则② 构造距离阈值
NDVI_THR      = 0.60        # 规则⑤ 植被阈值
RIVER_THR_M   = 500         # 贴河降级阈值：靶区距河网<此 → 置信度降一级


def load_ref():
    with rasterio.open(FAV_TIF) as ds:
        fav = ds.read(1).astype(np.float32); fav[fav == ds.nodata] = np.nan
        return fav, ds.profile.copy(), ds.transform, ds.crs, ds.res[0]


def aligned(path, tr, crs, W, H):
    dst = np.full((H, W), np.nan, np.float32)
    with rasterio.open(path) as ds:
        reproject(rasterio.band(ds,1), dst, src_transform=ds.transform, src_crs=ds.crs,
                  dst_transform=tr, dst_crs=crs, src_nodata=ds.nodata, dst_nodata=np.nan,
                  resampling=Resampling.bilinear)
    return dst


def main():
    print("="*72); print("3.7  Li 靶区提取 + 置信度分级"); print("="*72)
    MODEL.mkdir(parents=True, exist_ok=True)
    for d in (RESULTS/"maps", RESULTS/"tables", RESULTS/"rasters"): d.mkdir(parents=True, exist_ok=True)

    fav, profile, tr, crs, px = load_ref()
    H, W = fav.shape
    valid = np.isfinite(fav)
    cand_thr = np.nanpercentile(fav[valid], CAND_PCT)
    p95_global = cand_thr
    print(f"[候选] favourability ≥ P{CAND_PCT} = {cand_thr:.3f}")

    # 证据层（评估规则用）
    dist  = aligned(DEM_DIR/"dem_dist_to_lineament.tif", tr, crs, W, H)
    aloh  = aligned(IDX_DIR/"s2_AlOH_clay_index.tif", tr, crs, W, H)
    bd    = aligned(EMIT_DIR/"emit_BD_AlOH_2200.tif", tr, crs, W, H)
    feox  = aligned(IDX_DIR/"s2_Fe_oxide_index.tif", tr, crs, W, H)
    ndvi  = aligned(IDX_DIR/"s2_NDVI.tif", tr, crs, W, H)
    aloh_p75 = np.nanpercentile(aloh[valid], 75)
    bd_p75   = np.nanpercentile(bd[np.isfinite(bd)], 75) if np.isfinite(bd).any() else np.inf
    feox_p85 = np.nanpercentile(feox[valid], 85)

    # 河网距离场（贴河降级用）：到 hydro_stream_network 的欧氏距离(米)
    stream = aligned(HYDRO_DIR/"hydro_stream_network.tif", tr, crs, W, H)
    river_dist = distance_transform_edt(~(np.isfinite(stream) & (stream > 0.5))) * px
    print(f"[河网距离场] 已构建（贴河<{RIVER_THR_M}m 将降级）")

    # 候选掩膜 → 闭合 → 连通域 → 最小面积
    cand = valid & (fav >= cand_thr)
    cand = binary_closing(cand, iterations=2)
    lab, n = label(cand)
    min_px = int(MIN_AREA_KM2 * 1e6 / (px*px))
    print(f"[连通域] {n} 个；最小面积 {MIN_AREA_KM2}km² = {min_px}px")

    # ── 第一遍：收集每个靶区的原始统计 ──────────────────────────────────
    raw = []
    for geom, val in shapes(lab.astype(np.int32), mask=(lab>0), transform=tr):
        gid = int(val); poly = shp_shape(geom)
        area_km2 = poly.area / 1e6
        if area_km2 < MIN_AREA_KM2:
            continue
        m = (lab == gid)
        raw.append({"geometry": poly, "area_km2": area_km2,
                    "fav_mean": float(np.nanmean(fav[m])),
                    "dist_med": float(np.nanmedian(dist[m])),
                    "aloh_max": float(np.nanmax(aloh[m])),
                    "bd_max": float(np.nanmax(bd[m])) if np.isfinite(bd[m]).any() else np.nan,
                    "feox_med": float(np.nanmedian(feox[m])),
                    "ndvi_med": float(np.nanmedian(ndvi[m])),
                    "river_med": float(np.nanmedian(river_dist[m]))})
    if not raw:
        print("[警告] 无连通域达到最小面积"); return

    # ── 靶区相对分位（让 High 在靶区内部收敛，不再恒真）────────────────
    fav_arr = np.array([t["fav_mean"] for t in raw])
    fav_p75, fav_p50 = np.percentile(fav_arr, 75), np.percentile(fav_arr, 50)
    print(f"[靶区相对] fav_mean P75={fav_p75:.3f} P50={fav_p50:.3f}")

    DOWN = {"High":"Medium", "Medium":"Low", "Low":"Low"}

    # ── 第二遍：先剔除贴河靶区(<RIVER_THR_M)，再在离河靶区内部分级 ──────
    kept = [t for t in raw if t["river_med"] >= RIVER_THR_M]
    n_drop = len(raw) - len(kept)
    print(f"[贴河剔除] 距河<{RIVER_THR_M}m 剔除 {n_drop} 个；保留离河靶区 {len(kept)} 个")
    if not kept:
        print("[警告] 剔除后无靶区，可降 RIVER_THR_M 或检查 favourability 是否河流主导"); return
    # 用保留靶区重算相对分位
    favk = np.array([t["fav_mean"] for t in kept])
    fav_p75, fav_p50 = np.percentile(favk, 75), np.percentile(favk, 50)
    print(f"[离河靶区相对] fav_mean P75={fav_p75:.3f} P50={fav_p50:.3f}")

    recs = []
    for t in kept:
        r2 = t["dist_med"] < DIST_THR_M
        r3 = (t["aloh_max"] > aloh_p75) or (np.isfinite(t["bd_max"]) and t["bd_max"] > bd_p75)
        r4 = t["feox_med"] < feox_p85
        r5 = t["ndvi_med"] < NDVI_THR
        extra = int(r3) + int(r4) + int(r5)
        if   t["fav_mean"] >= fav_p75 and r2 and extra >= 2: conf = "High"
        elif t["fav_mean"] >= fav_p50 and (int(r2)+extra) >= 2: conf = "Medium"
        else: conf = "Low"
        cw = {"High":1.0, "Medium":0.6, "Low":0.3}[conf]
        score = t["fav_mean"] * cw * np.log10(max(t["area_km2"],MIN_AREA_KM2)*10+1)
        r1 = t["fav_mean"] >= fav_p50
        recs.append({"geometry": t["geometry"], "area_km2": round(t["area_km2"],3),
                     "fav_mean": round(t["fav_mean"],3), "dist_m": round(t["dist_med"],0),
                     "AlOH_max": round(t["aloh_max"],3),
                     "BD_max": round(t["bd_max"],3) if np.isfinite(t["bd_max"]) else None,
                     "Feox_med": round(t["feox_med"],3), "NDVI_med": round(t["ndvi_med"],3),
                     "river_m": round(t["river_med"],0),
                     "rules": f"{'①' if r1 else ''}{'②' if r2 else ''}{'③' if r3 else ''}{'④' if r4 else ''}{'⑤' if r5 else ''}",
                     "confidence": conf, "score": round(float(score),4)})

    if not recs:
        print("[警告] 无靶区达标（可降 CAND_PCT 或 MIN_AREA_KM2）"); return
    gdf = gpd.GeoDataFrame(recs, crs=crs).sort_values("score", ascending=False).reset_index(drop=True)
    gdf.insert(0, "target_id", [f"Li-{i+1:02d}" for i in range(len(gdf))])
    # 经纬度中心（WGS84）
    cen = gdf.geometry.centroid.to_crs(4326)
    gdf["lon"] = cen.x.round(5); gdf["lat"] = cen.y.round(5)

    # 输出
    shp = MODEL/"targets_Li.shp"; gdf.to_file(shp)
    gdf.to_crs(4326).to_file(MODEL/"targets_Li.kmz", driver="KML")
    csv = MODEL/"targets_Li.csv"; gdf.drop(columns="geometry").to_csv(csv, index=False, encoding="utf-8-sig")
    gdf.to_file(RESULTS/"tables"/"targets_Li.shp")
    gdf.drop(columns="geometry").to_csv(RESULTS/"tables"/"targets_Li_ranked.csv", index=False, encoding="utf-8-sig")

    nH = (gdf.confidence=="High").sum(); nM = (gdf.confidence=="Medium").sum(); nL=(gdf.confidence=="Low").sum()
    print(f"\n[靶区] 离河靶区 {len(gdf)} 个  High={nH} Medium={nM} Low={nL}")
    print(gdf[["target_id","area_km2","fav_mean","dist_m","river_m","confidence","rules","score"]].head(15).to_string(index=False))
    QC_DIR.joinpath("li_targets_summary.json").write_text(json.dumps(
        {"n_targets":len(gdf),"High":int(nH),"Medium":int(nM),"Low":int(nL),
         "cand_pct":CAND_PCT,"min_area_km2":MIN_AREA_KM2}, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "="*72)
    print(f"OK  -> {MODEL}/targets_Li.shp/.kmz/.csv  +  {RESULTS}/tables/")
    print("    Li 线收官。建议 High 置信靶区优先野外溪流沉积物地化采样验证。")
    print("="*72)


if __name__ == "__main__":
    main()