# -*- coding: utf-8 -*-
"""
step4_targets.py  ——  砂金识别 · 第四步(整合版):靶区矢量化 + 优先级分级 + 导出

════════════════════════════════════════════════════════════════════════
本步整合了原"矢量化"与"优先级分级"两段,一步产出最终交付物:
  ① 候选(≥3 规则)→ 形态学清理 → 连通域 → UTM 真实面积过滤
  ② 置信度(读第三步 config,纯 DEM 阶段封顶 Medium,无 High)
  ③ 优先级重排 —— 奖励"在活动河道上",不让面积主导:
        Priority_Score = 远景分 × 置信因子 × (1 + Channel占比)
  ④ 四层交付分级:
        Priority  : Medium(4/4)+ 在河道(Channel%≥阈值)+ 非超大块 → 可直接野外淘洗
        Regional  : 面积≥阈值的大块 → "区域性河道走廊,需沿支流细分"
        Qualified : 其余 Medium,或河道型 Low → 次级目标
        Candidate : 河谷型 Low → 完整异常清单留档,待 SAR/MNDWI 确认
  全部 N 个靶区按 Priority_Score 排序、统一编号 T-001…,不丢弃任何候选。

★ 面积/简化在 UTM 32629(米)下计算 —— 参考格网即便是地理坐标(度)也不受影响。
★ 置信度封顶 Medium —— 高置信需多源收敛(V3 §8),接 SAR+MNDWI 后解封。

输入:
  03_overlay/gold_prospectivity.tif / gold_rules_met.tif / gold_overlay_config.json
  03_overlay/rules/rule_r3_flowacc.tif
产出(04_targets/):
  gold_targets.gpkg(UTM 分析)/ gold_targets.shp(WGS84 交付)/ gold_targets.kmz
  gold_targets_ranked.csv(按优先度全量排序,带 Tier/Rank)
QC(05_qc/):  qc_targets_overview.png(全部,查河道分布)/ qc_priority_targets.png(仅 Priority+Regional)

运行:
    conda activate sierraleone
    python "D:/mineral exploration/02_scripts/step4_targets.py"
"""

from pathlib import Path
import json
import warnings
from collections import Counter

import numpy as np
import rasterio
from rasterio.features import shapes as rio_shapes
from scipy import ndimage
import geopandas as gpd
from shapely.geometry import shape as shp_shape
from shapely.ops import unary_union

warnings.filterwarnings("ignore")

# =============================================================================
# 1. 配置
# =============================================================================
ROOT     = Path(r"D:/mineral exploration")
PROC     = ROOT / "01_data" / "processed"

IN_OV    = PROC / "gold" / "03_overlay"
OUT_TGT  = PROC / "gold" / "04_targets"
OUT_QC   = PROC / "gold" / "05_qc"
OUT_TGT.mkdir(parents=True, exist_ok=True)
OUT_QC.mkdir(parents=True, exist_ok=True)

# ── 候选 / 形态学 / 面积 ──
MIN_RULES_MET      = 3       # 候选门槛:满足 ≥3 条规则
MIN_AREA_KM2       = 0.1     # 最小靶区面积(UTM 真实面积);0.1 砍掉过碎小块,嫌多可提到 0.2
CLOSE_ITER         = 1       # 闭运算迭代:桥接河道走廊缝隙(轻量)
CORRIDOR_DILATE_PX = 0       # 膨胀像元数:默认 0,靠真实面积过滤去碎;需加宽走廊再设 1
SIMPLIFY_TOL_M     = 30.0    # 多边形简化容差(米,UTM 下生效)
PROSPECT_GATE_PCT  = None    # 可选:叠远景分门槛聚焦(默认关闭)

# ── 优先级 / 分级 ──
PRIORITY_TOP_N  = 20         # ★ Priority 只取按 Priority_Score 排名前 N 个,其余够格的降 Qualified
CHANNEL_MIN_PCT = 15.0       # "在活动河道上"判定阈值(Channel_pct)
REGIONAL_KM2    = 10.0       # 超大块 → 区域走廊(需细分)
CONF_FACTOR     = {"Medium": 1.0, "Low": 0.6}   # 置信因子(Low 显著降权)
LABEL_TOP_N     = 20         # QC 图标注的 Priority 数量

WORK_EPSG = 32629            # UTM Zone 29N(面积/简化用)


def log(tag, msg):
    print(f"[{tag}] {msg}", flush=True)


# =============================================================================
# 2. 读取第三步成果
# =============================================================================
def load_inputs():
    with rasterio.open(IN_OV / "gold_prospectivity.tif") as s:
        prospect = s.read(1).astype("float32")
        transform, crs = s.transform, s.crs
    with rasterio.open(IN_OV / "gold_rules_met.tif") as s:
        rules_met = s.read(1).astype("uint8")
    r3_path = IN_OV / "rules" / "rule_r3_flowacc.tif"
    r3 = None
    if r3_path.exists():
        with rasterio.open(r3_path) as s:
            r3 = s.read(1).astype("uint8")
    cfg = json.loads((IN_OV / "gold_overlay_config.json").read_text(encoding="utf-8"))
    return prospect, rules_met, r3, transform, crs, cfg


# =============================================================================
# 3. 候选 → 连通域 → 矢量化(UTM 真实面积)
# =============================================================================
def build_candidate(prospect, rules_met):
    inside = np.isfinite(prospect)
    raw = (rules_met >= MIN_RULES_MET) & inside
    log("CAND", f"原始候选(≥{MIN_RULES_MET}规则)像元 {raw.sum():,} "
                f"({raw.sum()/inside.sum()*100:.1f}% of AOI)")
    if PROSPECT_GATE_PCT is not None:
        thr = np.percentile(prospect[inside], PROSPECT_GATE_PCT)
        raw &= (prospect > thr)
        log("CAND", f"附加远景分门槛 P{PROSPECT_GATE_PCT}={thr:.3f} → {raw.sum():,}")
    # 砂金靶区是沿河道的线状走廊,不用开运算(会侵蚀细河道)。
    cand = raw
    if CLOSE_ITER > 0:
        cand = ndimage.binary_closing(cand, structure=np.ones((3, 3)), iterations=CLOSE_ITER)
    if CORRIDOR_DILATE_PX > 0:
        cand = ndimage.binary_dilation(cand, structure=np.ones((3, 3)),
                                       iterations=CORRIDOR_DILATE_PX)
    cand = ndimage.binary_fill_holes(cand) & inside
    log("CAND", f"形态学清理后候选像元 {cand.sum():,} "
                f"({cand.sum()/inside.sum()*100:.1f}% of AOI)")
    return cand


def vectorize(cand, prospect, rules_met, r3, transform, crs):
    labels, n = ndimage.label(cand)
    log("VEC", f"连通域 {n} 个,矢量化中 ...")

    geoms_by_label = {}
    for geom, val in rio_shapes(labels.astype("int32"), mask=cand, transform=transform):
        geoms_by_label.setdefault(int(val), []).append(shp_shape(geom))

    recs, geoms = [], []
    for lab, glist in geoms_by_label.items():
        sel = labels == lab
        recs.append({
            "prospect":    round(float(np.nanmean(prospect[sel])), 3),
            "rules_max":   int(rules_met[sel].max()),
            "channel_pct": round(float(r3[sel].mean() * 100), 1) if r3 is not None else np.nan,
        })
        geoms.append(unary_union(glist))
    if not recs:
        return None

    gdf = gpd.GeoDataFrame(recs, geometry=geoms, crs=crs)
    # 面积/简化在 UTM(米)下做
    gdf = gdf.to_crs(epsg=WORK_EPSG)
    gdf["geometry"] = gdf.geometry.simplify(SIMPLIFY_TOL_M, preserve_topology=True)
    gdf["area_km2"] = (gdf.geometry.area / 1e6).round(3)

    sizes = np.sort(gdf["area_km2"].values)[::-1]
    n_pass = int((sizes >= MIN_AREA_KM2).sum())
    log("VEC", f"连通域 {len(gdf)} 个;≥{MIN_AREA_KM2}km²(UTM 真实面积)的 {n_pass} 个;"
               f"最大几个(km²): {', '.join(f'{x:.2f}' for x in sizes[:5])}")
    gdf = gdf[gdf["area_km2"] >= MIN_AREA_KM2].reset_index(drop=True)
    log("VEC", f"面积过滤后保留 {len(gdf)} 个候选(CRS=UTM {WORK_EPSG})")
    return gdf if len(gdf) else None


# =============================================================================
# 4. 置信度 + 优先级 + 四层分级 + 属性
# =============================================================================
def grade(gdf, cfg):
    cap = cfg.get("confidence_cap", "Medium")
    n_active = cfg["rules"]["n_active"]
    n_total  = cfg["rules"]["n_total_design"]

    # 置信度(封顶):rules_max=n_active→Medium,否则 Low;永不 High
    def conf(rmax):
        c = "Medium" if rmax >= n_active else "Low"
        return "Medium" if (cap == "Medium" and c == "High") else c
    gdf["Confidence"] = gdf["rules_max"].map(conf)

    # 优先级:奖励在河道上,不让面积主导
    cf = gdf["Confidence"].map(CONF_FACTOR).fillna(0.6)
    chan_frac = gdf["channel_pct"].fillna(0) / 100.0
    gdf["Priority_Score"] = (gdf["prospect"] * cf * (1.0 + chan_frac)).round(4)

    # 先按 Priority_Score 排序 + 编号
    gdf = gdf.sort_values("Priority_Score", ascending=False).reset_index(drop=True)
    gdf["Rank"] = np.arange(1, len(gdf) + 1)
    gdf["Zone_ID"] = [f"T-{i:03d}" for i in gdf["Rank"]]

    # 四层分级:Priority = "够格"(Medium+在河道+非超大)且排名前 N;其余够格者降 Qualified
    def eligible(r):
        return (r["Confidence"] == "Medium"
                and r["channel_pct"] >= CHANNEL_MIN_PCT
                and r["area_km2"] < REGIONAL_KM2)

    def tier(r):
        if r["area_km2"] >= REGIONAL_KM2:
            return "Regional"
        if eligible(r) and r["Rank"] <= PRIORITY_TOP_N:
            return "Priority"
        if r["Confidence"] == "Medium" or r["channel_pct"] >= CHANNEL_MIN_PCT:
            return "Qualified"
        return "Candidate"
    gdf["Tier"] = gdf.apply(tier, axis=1)

    # 属性
    gdf["Mineral"]   = "Alluvial Gold"
    gdf["Anom_Score"] = gdf["prospect"]
    gdf["Rules_Met"]  = gdf["rules_max"].astype(str) + f"/{n_total}"
    gdf["Stage"]      = f"DEM-only ({n_active}/{n_total} rules); SAR+MNDWI pending"
    gdf["Season"]     = "Dry-season boundary; wet-season offset +/-100-300m"
    gdf["Interpret"]  = gdf.apply(
        lambda r: ("Channel-hosted placer (on active drainage)" if r.channel_pct >= 5
                   else "Valley-floor / palaeochannel placer setting"), axis=1)
    gdf["Follow_up"]  = "Stream sediment sampling (Au panning) along drainage"
    gdf["NOT_Prob"]   = "Terrain anomaly intensity, NOT probability; geochem validation required"

    tc = Counter(gdf["Tier"])
    log("GRADE", f"靶区 {len(gdf)} 个 → Priority={tc['Priority']} Regional={tc['Regional']} "
                 f"Qualified={tc['Qualified']} Candidate={tc['Candidate']}(High 已封顶,0)")
    log("GRADE", "Priority 前 5(新优先度):")
    for _, r in gdf[gdf.Tier == "Priority"].head(5).iterrows():
        print(f"         {r.Zone_ID}  score={r.Anom_Score}  chan={r.channel_pct}%  "
              f"area={r.area_km2}km²  P={r.Priority_Score}")

    cols = ["Zone_ID", "Rank", "Tier", "Priority_Score", "Mineral", "Anom_Score",
            "Confidence", "Rules_Met", "channel_pct", "area_km2", "Interpret",
            "Follow_up", "Stage", "Season", "NOT_Prob", "geometry"]
    gdf = gdf[cols].rename(columns={"channel_pct": "Channel_pct", "area_km2": "Area_km2"})
    return gdf


# =============================================================================
# 5. 导出 + QC
# =============================================================================
def export(gdf):
    gdf.to_file(OUT_TGT / "gold_targets.gpkg", driver="GPKG", layer="gold_targets")
    gdf.to_crs(epsg=4326).to_file(OUT_TGT / "gold_targets.shp", encoding="utf-8")
    gdf.drop(columns="geometry").to_csv(
        OUT_TGT / "gold_targets_ranked.csv", index=False, encoding="utf-8-sig")
    log("EXPORT", "gold_targets.gpkg / .shp / _ranked.csv")
    try:
        import simplekml
        kml = simplekml.Kml()
        col = {"Priority": simplekml.Color.red, "Regional": simplekml.Color.purple,
               "Qualified": simplekml.Color.orange, "Candidate": simplekml.Color.yellow}
        for _, r in gdf.to_crs(epsg=4326).iterrows():
            polys = r.geometry.geoms if r.geometry.geom_type == "MultiPolygon" else [r.geometry]
            for poly in polys:
                p = kml.newpolygon(
                    name=f"{r.Zone_ID} [{r.Tier}]",
                    description=(f"Priority={r.Priority_Score} | Score={r.Anom_Score} | "
                                 f"Channel={r.Channel_pct}% | Area={r.Area_km2}km² | "
                                 f"{r.Confidence} | {r.Interpret}"),
                    outerboundaryis=list(poly.exterior.coords))
                p.style.polystyle.color = simplekml.Color.changealphaint(
                    130, col.get(r.Tier, simplekml.Color.white))
                p.style.linestyle.width = 2
        kml.savekmz(str(OUT_TGT / "gold_targets.kmz"))
        log("EXPORT", "gold_targets.kmz")
    except ImportError:
        log("EXPORT", "未装 simplekml,跳过 KMZ:pip install simplekml")


def qc_maps(gdf):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with rasterio.open(IN_OV / "gold_prospectivity.tif") as s:
        pr = s.read(1); b = s.bounds; rcrs = s.crs
    extent = [b.left, b.right, b.bottom, b.top]
    gp = gdf.to_crs(rcrs)

    # 全部(按置信度,查河道分布)
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(pr, cmap="Greys", extent=extent, vmin=0, vmax=1)
    for conf, c in [("Medium", "#D85A30"), ("Low", "#EF9F27")]:
        sub = gp[gp.Confidence == conf]
        if len(sub):
            sub.boundary.plot(ax=ax, color=c, linewidth=1.0, label=f"{conf} ({len(sub)})")
    ax.set_title("Alluvial gold — all targets over prospectivity (DEM-only)")
    ax.legend(loc="upper right", fontsize=8); ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout(); fig.savefig(OUT_QC / "qc_targets_overview.png", dpi=150); plt.close(fig)
    log("QC", "qc_targets_overview.png")

    # 仅 Priority + Regional(交付重点)
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(pr, cmap="Greys", extent=extent, vmin=0, vmax=1)
    for tier, (c, lw) in {"Priority": ("#E03020", 1.6), "Regional": ("#7A3CA8", 1.4)}.items():
        sub = gp[gp.Tier == tier]
        if len(sub):
            sub.boundary.plot(ax=ax, color=c, linewidth=lw, label=f"{tier} ({len(sub)})")
    for _, r in gp[gp.Tier == "Priority"].head(LABEL_TOP_N).iterrows():
        c = r.geometry.representative_point()
        ax.annotate(r.Zone_ID, (c.x, c.y), fontsize=6, color="navy")
    ax.set_title("Alluvial gold — Priority & Regional targets (DEM-only)")
    ax.legend(loc="upper right", fontsize=8); ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout(); fig.savefig(OUT_QC / "qc_priority_targets.png", dpi=150); plt.close(fig)
    log("QC", "qc_priority_targets.png")


# =============================================================================
# 6. 主流程
# =============================================================================
def main():
    print("=" * 72)
    print("砂金识别 · 第四步(整合版):矢量化 + 优先级分级 + 导出")
    print("=" * 72)

    prospect, rules_met, r3, transform, crs, cfg = load_inputs()
    log("CONFIG", f"method={cfg['overlay']['method']}, cap={cfg.get('confidence_cap')}, "
                  f"active_rules={cfg['rules']['n_active']}/{cfg['rules']['n_total_design']}")

    cand = build_candidate(prospect, rules_met)
    gdf = vectorize(cand, prospect, rules_met, r3, transform, crs)
    if gdf is None:
        log("DONE", "未提取到达标靶区。可降 MIN_AREA_KM2 或检查规则阈值。")
        return

    gdf = grade(gdf, cfg)
    export(gdf)
    qc_maps(gdf)

    print("\n" + "=" * 72)
    print(f"✅ 第四步(整合)完成。靶区成果 → {OUT_TGT}")
    print("   交付:gold_targets.shp(WGS84)/ .kmz / _ranked.csv(带 Tier/Rank/Priority_Score)")
    print("   分析:gold_targets.gpkg(UTM)")
    print("   QC  :qc_priority_targets.png(红=Priority, 紫=Regional)/ qc_targets_overview.png")
    print("\n验证:Priority(红)应落在活动河道上且分值高;Regional(紫)应为主干河谷系统。")
    print(f"调参(秒级重跑):Priority 过多→提 CHANNEL_MIN_PCT(当前 {CHANNEL_MIN_PCT});"
          f"大块拆分阈值 REGIONAL_KM2(当前 {REGIONAL_KM2})。")
    print("⚠ 全部 DEM-only,置信封顶 Medium;接 SAR+MNDWI 后重跑三/四步解封高置信。")
    print("=" * 72)


if __name__ == "__main__":
    main()