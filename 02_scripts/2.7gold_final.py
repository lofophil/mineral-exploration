# -*- coding: utf-8 -*-
"""
gold_final_6rule.py  ——  砂金识别 · 六规则最终整合(10m UTM,解封高置信)

════════════════════════════════════════════════════════════════════════
取代旧的第三步(4规则叠加)+ 第四步(30m 地理格网靶区)。一次跑完:
  1. DEM 四层(TWI/坡度/流量/古河道,30m UTM)重采样对齐到 dem_utm10(10m UTM)
     —— 方案 A:不重算,只对齐;重采样保留数值,物理阈值仍有效。
  2. 汇成 6 证据层(DEM四 + SAR扰动 + MNDWI邻近),模糊γ叠加 → prospectivity。
  3. 6 规则布尔层 → rules_met(0–6)。
  4. ★ 解封高置信(V3 §8):≥5 条 = High,3–4 条 = Medium。
  5. 候选(≥3)→ 形态清理 → 矢量化(UTM 真实面积)→ 优先级重排(奖励在河道上)
     → 四层分级(Priority/Regional/Qualified)→ 导出 SHP/KMZ/CSV/GPKG。

输入:
  DEM 原始(30m UTM):gold/01_hydrology/hydro_{twi,slope_deg,flowacc,palaeo}.tif
  SAR(10m UTM):sentinel1/timeseries/evidence/{sar_disturbance_index.tif, rule5_sar.tif}
  MNDWI(10m UTM):sentinel2/mndwi/{gold_ev_mndwi.tif, rule6_mndwi.tif}
  参考格网:dem/dem_utm10.tif    AOI:dem/dem_boundary.shp
产出(gold/final_10m/):
  evidence/gold_ev_*.tif (6 层) , overlay/{gold_prospectivity, gold_rules_met}.tif
  targets/{gold_targets.gpkg/.shp/.kmz, gold_targets_ranked.csv}
  + gold/05_qc/qc_*.png

运行:
    conda activate sierraleone
    python "D:/mineral exploration/02_scripts/gold_final_6rule.py"
"""

from pathlib import Path
import json
import warnings
from collections import Counter

import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling
from rasterio.features import rasterize, shapes as rio_shapes
from scipy import ndimage
import geopandas as gpd
from shapely.geometry import mapping, shape as shp_shape
from shapely.ops import unary_union

warnings.filterwarnings("ignore")

# =============================================================================
# 1. 配置
# =============================================================================
ROOT     = Path(r"D:/mineral exploration")
PROC     = ROOT / "01_data" / "processed"

REF_TIF  = PROC / "dem" / "dem_utm10.tif"
BOUNDARY = PROC / "dem" / "dem_boundary.shp"
HYDRO    = PROC / "gold" / "01_hydrology"
SAR_DIR  = PROC / "sentinel1" / "timeseries" / "evidence"
MNDWI_DIR = PROC / "sentinel2" / "mndwi"

OUT      = PROC / "gold" / "final_10m"
OUT_EV   = OUT / "evidence"
OUT_OV   = OUT / "overlay"
OUT_TGT  = OUT / "targets"
OUT_QC   = PROC / "gold" / "05_qc"
for d in (OUT_EV, OUT_OV, OUT_TGT, OUT_QC):
    d.mkdir(parents=True, exist_ok=True)

# 叠加
GAMMA = 0.90
PCT   = (2, 98)

# 规则阈值(物理量;重采样保留数值,阈值不变)
RULE_TWI_MIN     = 8.0
RULE_SLOPE_MAX   = 3.0
RULE_FLOWACC_MIN = 5000      # 30m-cell 单位,重采样保留
RULE_PALAEO_PCT  = 80

# 置信度(解封 High)
HIGH_RULES = 5               # ≥5 → High
MED_RULES  = 3               # ≥3 → Medium(同时是候选门槛)

# 靶区
MIN_AREA_KM2    = 0.1
CLOSE_ITER      = 1
SIMPLIFY_TOL_M  = 10.0
PRIORITY_TOP_N  = 20
CHANNEL_MIN_PCT = 15.0
REGIONAL_KM2    = 10.0
CONF_FACTOR     = {"High": 1.6, "Medium": 1.0}
LABEL_TOP_N     = 20
N_TOTAL_RULES   = 6


def log(tag, msg):
    print(f"[{tag}] {msg}", flush=True)


# =============================================================================
# 2. 工具
# =============================================================================
def ref_profile():
    with rasterio.open(REF_TIF) as s:
        p = s.profile.copy()
        p.update(count=1, dtype="float32", nodata=np.nan, compress="deflate",
                 tiled=True, blockxsize=512, blockysize=512)
    return p


def aoi_mask(prof):
    gdf = gpd.read_file(BOUNDARY).to_crs(prof["crs"])
    geoms = [(mapping(g), 1) for g in gdf.geometry]
    m = rasterize(geoms, out_shape=(prof["height"], prof["width"]),
                  transform=prof["transform"], fill=0, dtype="uint8").astype(bool)
    log("AOI", f"边界内像元 {m.sum():,} ({m.mean()*100:.1f}%)")
    return m


def read_aligned(path, prof, resampling=Resampling.bilinear):
    dst = np.full((prof["height"], prof["width"]), np.nan, dtype="float32")
    with rasterio.open(path) as s:
        arr = s.read(1).astype("float32")
        if s.nodata is not None and not np.isnan(s.nodata):
            arr[arr == s.nodata] = np.nan
        reproject(source=arr, destination=dst, src_transform=s.transform, src_crs=s.crs,
                  dst_transform=prof["transform"], dst_crs=prof["crs"],
                  resampling=resampling, src_nodata=np.nan, dst_nodata=np.nan)
    return dst


def save(arr, prof, path, dtype="float32", nodata=np.nan):
    p = prof.copy(); p.update(dtype=dtype, nodata=nodata)
    with rasterio.open(path, "w", **p) as d:
        d.write(arr.astype(dtype), 1)
    log("SAVE", path.name)


def normalize01(arr, mask, invert=False, take_log=False):
    work = np.log1p(np.clip(arr, 0, None)) if take_log else arr
    valid = mask & np.isfinite(work)
    v = work[valid]
    if v.size == 0:
        return np.zeros_like(arr, dtype="float32")
    lo, hi = np.percentile(v, PCT)
    if hi <= lo:
        hi = lo + 1e-6
    out = np.clip((work - lo) / (hi - lo), 0, 1).astype("float32")
    if invert:
        out = 1.0 - out
    out[~valid] = 0.0
    return out


def fuzzy_gamma(layers, mask, gamma):
    mu = np.stack([np.where(mask & np.isfinite(m), np.clip(m, 0, 1), 0.0) for m in layers], 0)
    prod = np.prod(mu, axis=0)
    asum = 1.0 - np.prod(1.0 - mu, axis=0)
    out = (asum ** gamma) * (prod ** (1.0 - gamma))
    out = out.astype("float32"); out[~mask] = np.nan
    return out


def qc_png(arr, title, path, cmap="viridis", vmin=None, vmax=None, discrete=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    v = arr[np.isfinite(arr)]
    if v.size == 0:
        return
    if vmin is None:
        vmin, vmax = np.percentile(v, PCT)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(arr, cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_title(title); ax.axis("off")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    if discrete:
        cb.set_ticks(range(int(np.nanmax(arr)) + 1))
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
    log("QC", path.name)


# =============================================================================
# 3. 主流程
# =============================================================================
def main():
    print("=" * 72)
    print("砂金识别 · 六规则最终整合(10m UTM,解封高置信)")
    print("=" * 72)
    prof = ref_profile()
    inside = aoi_mask(prof)
    cell = abs(prof["transform"].a)
    px_km2 = (cell * cell) / 1e6

    # ── DEM 四层重采样对齐(原始物理值)──
    log("STEP", "1. DEM 四层重采样到 dem_utm10")
    twi   = read_aligned(HYDRO / "hydro_twi.tif",       prof)
    slope = read_aligned(HYDRO / "hydro_slope_deg.tif", prof)
    facc  = read_aligned(HYDRO / "hydro_flowacc.tif",   prof)
    pal   = read_aligned(HYDRO / "hydro_palaeo.tif",    prof)

    # SAR / MNDWI(已是 10m UTM,直接读对齐)
    sar_ev = read_aligned(SAR_DIR / "sar_disturbance_index.tif", prof)
    mndwi_ev = read_aligned(MNDWI_DIR / "gold_ev_mndwi.tif",     prof)
    r5 = read_aligned(SAR_DIR / "rule5_sar.tif",    prof, Resampling.nearest)
    r6 = read_aligned(MNDWI_DIR / "rule6_mndwi.tif", prof, Resampling.nearest)

    # ── 6 证据层(0–1)──
    log("STEP", "2. 构建 6 证据层 + 模糊γ叠加")
    ev = {
        "twi":     normalize01(twi,   inside),
        "palaeo":  normalize01(pal,   inside),
        "slope":   normalize01(slope, inside, invert=True),
        "flowacc": normalize01(facc,  inside, take_log=True),
        "sar":     normalize01(sar_ev, inside),
        "mndwi":   normalize01(mndwi_ev, inside),
    }
    for k, a in ev.items():
        save(a, prof, OUT_EV / f"gold_ev_{k}.tif")

    prospect = fuzzy_gamma([ev[k] for k in ev], inside, GAMMA)
    save(prospect, prof, OUT_OV / "gold_prospectivity.tif")
    qc_png(prospect, "Gold prospectivity (6-rule, fuzzy-gamma)",
           OUT_QC / "qc_prospectivity_6r.png", "viridis")

    # ── 6 规则布尔 + 计数 ──
    log("STEP", "3. 六规则计数(0–6)")
    pal_thr = float(np.percentile(pal[inside & np.isfinite(pal)], RULE_PALAEO_PCT))
    rules = {
        "r1_twi":     (twi   > RULE_TWI_MIN),
        "r2_slope":   (slope < RULE_SLOPE_MAX),
        "r3_flowacc": (facc  > RULE_FLOWACC_MIN),
        "r4_palaeo":  (pal   > pal_thr),
        "r5_sar":     (r5 > 0.5),
        "r6_mndwi":   (r6 > 0.5),
    }
    rules_met = np.zeros(prof["height"] * prof["width"], dtype="uint8").reshape(twi.shape)
    for k, m in rules.items():
        rules[k] = (m & inside)
        rules_met += rules[k].astype("uint8")
        cnt = int(rules[k].sum())
        print(f"         {k:12s} {cnt:,} ({cnt/inside.sum()*100:.1f}%)")
    rules_met[~inside] = 0
    save(rules_met, prof, OUT_OV / "gold_rules_met.tif", dtype="uint8", nodata=0)
    rm = rules_met.astype("float32"); rm[~inside] = np.nan
    qc_png(rm, "Rules met (0-6); High>=5 Medium>=3", OUT_QC / "qc_rules_met_6r.png",
           "YlOrRd", 0, 6, discrete=True)
    log("RULES", f"AOI 内 ≥{HIGH_RULES}条(High)={int((rules_met>=HIGH_RULES).sum()):,}  "
                 f"≥{MED_RULES}条(候选)={int((rules_met>=MED_RULES).sum()):,}")

    # ── 候选 → 矢量化 ──
    log("STEP", "4. 候选矢量化 + 分级 + 导出")
    cand = (rules_met >= MED_RULES) & inside
    if CLOSE_ITER > 0:
        cand = ndimage.binary_closing(cand, structure=np.ones((3, 3)), iterations=CLOSE_ITER)
    cand = ndimage.binary_fill_holes(cand) & inside
    r3arr = rules["r3_flowacc"].astype("uint8")

    labels, n = ndimage.label(cand)
    recs, geoms = [], []
    geoms_by_label = {}
    for geom, val in rio_shapes(labels.astype("int32"), mask=cand, transform=prof["transform"]):
        geoms_by_label.setdefault(int(val), []).append(shp_shape(geom))
    for lab, glist in geoms_by_label.items():
        sel = labels == lab
        recs.append({"prospect": round(float(np.nanmean(prospect[sel])), 3),
                     "rules_max": int(rules_met[sel].max()),
                     "channel_pct": round(float(r3arr[sel].mean() * 100), 1)})
        geoms.append(unary_union(glist))
    if not recs:
        log("DONE", "未提取到候选靶区"); return

    gdf = gpd.GeoDataFrame(recs, geometry=geoms, crs=prof["crs"])
    gdf["geometry"] = gdf.geometry.simplify(SIMPLIFY_TOL_M, preserve_topology=True)
    gdf["area_km2"] = (gdf.geometry.area / 1e6).round(3)
    gdf = gdf[gdf["area_km2"] >= MIN_AREA_KM2].reset_index(drop=True)
    log("VEC", f"连通域 {n};面积过滤后保留 {len(gdf)} 个靶区")
    if not len(gdf):
        log("DONE", "面积过滤后无靶区,可降 MIN_AREA_KM2"); return

    # 置信度(解封 High)
    def conf(r):
        return "High" if r >= HIGH_RULES else "Medium"
    gdf["Confidence"] = gdf["rules_max"].map(conf)

    # 优先级(奖励在河道上)
    cf = gdf["Confidence"].map(CONF_FACTOR).fillna(1.0)
    gdf["Priority_Score"] = (gdf["prospect"] * cf * (1 + gdf["channel_pct"].fillna(0)/100)).round(4)
    gdf = gdf.sort_values("Priority_Score", ascending=False).reset_index(drop=True)
    gdf["Rank"] = np.arange(1, len(gdf) + 1)
    gdf["Zone_ID"] = [f"T-{i:03d}" for i in gdf["Rank"]]

    # 四层分级
    def eligible(r):
        on_ch = r["channel_pct"] >= CHANNEL_MIN_PCT
        return (r["area_km2"] < REGIONAL_KM2 and
                (r["Confidence"] == "High" or (r["Confidence"] == "Medium" and on_ch)))
    def tier(r):
        if r["area_km2"] >= REGIONAL_KM2:
            return "Regional"
        if eligible(r) and r["Rank"] <= PRIORITY_TOP_N:
            return "Priority"
        return "Qualified"
    gdf["Tier"] = gdf.apply(tier, axis=1)

    # 属性
    gdf["Mineral"]   = "Alluvial Gold"
    gdf["Anom_Score"] = gdf["prospect"]
    gdf["Rules_Met"]  = gdf["rules_max"].astype(str) + f"/{N_TOTAL_RULES}"
    gdf["Interpret"]  = gdf.apply(
        lambda r: ("Channel-hosted placer (on active drainage)" if r.channel_pct >= 5
                   else "Valley-floor / palaeochannel placer setting"), axis=1)
    gdf["Follow_up"]  = "Stream sediment sampling (Au panning) along drainage"
    gdf["Stage"]      = "6-rule (DEM4+SAR+MNDWI), 10m UTM; multi-source convergence"
    gdf["Season"]     = "Dry-season boundary; wet-season offset +/-100-300m"
    gdf["NOT_Prob"]   = "Anomaly intensity, NOT probability; geochem validation required"

    cols = ["Zone_ID", "Rank", "Tier", "Priority_Score", "Mineral", "Anom_Score",
            "Confidence", "Rules_Met", "channel_pct", "area_km2", "Interpret",
            "Follow_up", "Stage", "Season", "NOT_Prob", "geometry"]
    gdf = gdf[cols].rename(columns={"channel_pct": "Channel_pct", "area_km2": "Area_km2"})

    tc = Counter(gdf["Tier"]); cc = Counter(gdf["Confidence"])
    log("GRADE", f"靶区 {len(gdf)} → Tier {dict(tc)};Confidence {dict(cc)}")
    log("GRADE", "Priority 前 5:")
    for _, r in gdf[gdf.Tier == "Priority"].head(5).iterrows():
        print(f"         {r.Zone_ID}  {r.Confidence}  rules={r.Rules_Met}  "
              f"score={r.Anom_Score}  chan={r.Channel_pct}%  P={r.Priority_Score}")

    # 导出
    gdf.to_file(OUT_TGT / "gold_targets.gpkg", driver="GPKG", layer="gold_targets")
    gdf.to_crs(epsg=4326).to_file(OUT_TGT / "gold_targets.shp", encoding="utf-8")
    gdf.drop(columns="geometry").to_csv(OUT_TGT / "gold_targets_ranked.csv",
                                        index=False, encoding="utf-8-sig")
    log("EXPORT", "gold_targets.gpkg / .shp / _ranked.csv")
    try:
        import simplekml
        kml = simplekml.Kml()
        col = {"Priority": simplekml.Color.red, "Regional": simplekml.Color.purple,
               "Qualified": simplekml.Color.orange}
        for _, r in gdf.to_crs(epsg=4326).iterrows():
            polys = r.geometry.geoms if r.geometry.geom_type == "MultiPolygon" else [r.geometry]
            for poly in polys:
                p = kml.newpolygon(name=f"{r.Zone_ID} [{r.Tier}/{r.Confidence}]",
                    description=(f"Rules={r.Rules_Met} | Score={r.Anom_Score} | "
                                 f"Channel={r.Channel_pct}% | Area={r.Area_km2}km²"),
                    outerboundaryis=list(poly.exterior.coords))
                p.style.polystyle.color = simplekml.Color.changealphaint(
                    130, col.get(r.Tier, simplekml.Color.white))
                p.style.linestyle.width = 2
        kml.savekmz(str(OUT_TGT / "gold_targets.kmz"))
        log("EXPORT", "gold_targets.kmz")
    except ImportError:
        log("EXPORT", "未装 simplekml,跳过 KMZ")

    # QC 总览
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with rasterio.open(OUT_OV / "gold_prospectivity.tif") as s:
        pr = s.read(1); b = s.bounds
    extent = [b.left, b.right, b.bottom, b.top]
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(pr, cmap="Greys", extent=extent, vmin=0, vmax=1)
    style = {"Priority": ("#E03020", 1.6), "Regional": ("#7A3CA8", 1.4),
             "Qualified": ("#EF9F27", 0.6)}
    for t, (c, lw) in style.items():
        sub = gdf[gdf.Tier == t]
        if len(sub):
            sub.boundary.plot(ax=ax, color=c, linewidth=lw, label=f"{t} ({len(sub)})")
    for _, r in gdf[gdf.Tier == "Priority"].head(LABEL_TOP_N).iterrows():
        c = r.geometry.representative_point()
        ax.annotate(r.Zone_ID, (c.x, c.y), fontsize=6, color="navy")
    ax.set_title("Alluvial gold — 6-rule targets (10m, High unlocked)")
    ax.legend(loc="upper right", fontsize=8); ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout(); fig.savefig(OUT_QC / "qc_targets_6r.png", dpi=150); plt.close(fig)
    log("QC", "qc_targets_6r.png")

    (OUT / "gold_final_config.json").write_text(json.dumps({
        "grid": "dem_utm10 (10m, EPSG:32629)", "gamma": GAMMA,
        "rules": ["twi>8", "slope<3", "flowacc>5000", f"palaeo>P{RULE_PALAEO_PCT}",
                  "sar_interannual_bared", "mndwi_water<200m"],
        "palaeo_thr": pal_thr,
        "confidence": {"High": f">={HIGH_RULES}/6", "Medium": f">={MED_RULES}/6"},
        "n_targets": len(gdf), "tiers": dict(tc), "confidence_counts": dict(cc),
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    log("SAVE", "gold_final_config.json")

    print("\n" + "=" * 72)
    print(f"✅ 砂金六规则最终成果 → {OUT}")
    print(f"   靶区 {len(gdf)} 个;Tier {dict(tc)};Confidence {dict(cc)}")
    print("   交付:targets/gold_targets.shp/.kmz/_ranked.csv")
    print("   QC  :qc_targets_6r.png / qc_prospectivity_6r.png / qc_rules_met_6r.png")
    print("\n目检:")
    print("  · qc_rules_met_6r:是否出现 ≥5 条(High)的像元,集中在哪")
    print("  · qc_targets_6r:Priority(红)是否高置信+在河道;High 靶区是否多源收敛处")
    print("  · 若 High 靶区为 0:说明 6 条规则少有 5 条同时满足(SAR/MNDWI 稀疏所致),正常")
    print("=" * 72)


if __name__ == "__main__":
    main()