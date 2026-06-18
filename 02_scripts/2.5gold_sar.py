# -*- coding: utf-8 -*-
"""
s1_timeseries.py  ——  Sentinel-1 时序分析(逐景 SNAP → 时序特征 → 规则⑤,一次跑完)

════════════════════════════════════════════════════════════════════════
合并流程,无需人工干预:
  阶段 A — 逐景 SNAP 处理 + 对齐
    01_data/raw/sentinel1/ 的 36 景 ASCENDING #162 原始 GRD,逐景复用你 S1 下载
    脚本里调通的 process_scene()(Read→Orbit→ThermalNoise→Calibration→Speckle→
    Terrain-Correction→dB),取 VH(dB)对齐到主参考格网 dem_utm10。不合成、不删
    逐景,保留完整时间维。带 SKIP_EXISTS,中断重跑跳过已完成的景。
  阶段 B — 时序特征 + 规则⑤
    ① 季内标准差(各年 + 多年平均)= 季内地表反复变化(采矿翻动/河道摆动/水位)
    ② 年际趋势斜率(等间隔 OLS)= 持续变化;负斜率 = 植被清除/地表变裸 → 采矿扩张
    合成 SAR 扰动指数(0–1)+ 规则⑤布尔层(>1dB 变化)。

目录(全部在 sentinel1/timeseries/ 下,清晰独立):
  aligned_vh/   vh_db_YYYYMMDD.tif (×36) + _index.json
  seasonal/     vh_seasonal_std_{YYYY}.tif , vh_seasonal_std_mean.tif
  interannual/  vh_annual_mean_{YYYY}.tif , vh_interannual_slope.tif
  evidence/     sar_disturbance_index.tif (0–1) , rule5_sar.tif , sar_timeseries_config.json
  qc/           qc_*.png

★ 阶段 A 慢(36 景 SNAP 约 1–2 小时,串行,不吃多核);阶段 B 快。
★ 依赖:import 你的 S1 下载脚本复用其函数。确认 S1_SCRIPT 路径正确。

运行:
    conda activate sierraleone
    python "D:/mineral exploration/02_scripts/s1_timeseries.py"
可选:只跑某一阶段(调试用)
    设 RUN_PROCESS=False 跳过阶段 A(复用已对齐结果);RUN_FEATURES=False 只处理不算特征。
"""

from pathlib import Path
import importlib.util
import sys
import re
import json
import warnings
from datetime import datetime
from collections import defaultdict, Counter

import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling

warnings.filterwarnings("ignore")

# =============================================================================
# 配置
# =============================================================================
ROOT      = Path(r"D:/mineral exploration")
PROC      = ROOT / "01_data" / "processed"
RAW_DIR   = ROOT / "01_data" / "raw" / "sentinel1"
S1_SCRIPT = ROOT / "02_scripts" / "1.download_sentinel1.py"  # ★ 你的 S1 下载脚本(点号命名)
REF_TIF   = PROC / "dem" / "dem_utm10.tif"                    # 主参考格网

TS_DIR    = PROC / "sentinel1" / "timeseries"
ALIGNED   = TS_DIR / "aligned_vh"
OUT_SEAS  = TS_DIR / "seasonal"
OUT_YEAR  = TS_DIR / "interannual"
OUT_EV    = TS_DIR / "evidence"
OUT_QC    = TS_DIR / "qc"
for d in (ALIGNED, OUT_SEAS, OUT_YEAR, OUT_EV, OUT_QC):
    d.mkdir(parents=True, exist_ok=True)

# 阶段开关
RUN_PROCESS  = True    # 阶段 A:逐景 SNAP + 对齐
RUN_FEATURES = True    # 阶段 B:时序特征 + 规则⑤

VH_BAND_IN_DB = 2      # process_scene 输出 dB tif:band1=VV, band2=VH

# 规则⑤(方案1:只用年际"持续变裸",季内 std 仅作参考不进规则)
RULE_DROP_PCT = 90     # 年际降幅(首年−末年)> AOI 内 P90 → 规则⑤命中(自适应,避开斑点噪声基线)
DROP_MIN_DB   = 1.0    # 同时要求年际降幅 ≥ 该绝对下限(dB),防止 P90 落在噪声里
PCT = (2, 98)          # 归一化裁剪百分位

DATE_RE = re.compile(r"_(\d{8})T\d{6}_")   # S1 文件名日期


def log(tag, msg):
    print(f"[{tag}] {msg}", flush=True)


def season_year(d):
    """干季年归属:12 月属次年干季(如 2025-12-29 → 2026)。"""
    return d.year + 1 if d.month >= 12 else d.year


def ref_profile():
    with rasterio.open(REF_TIF) as s:
        p = s.profile.copy()
        p.update(count=1, dtype="float32", nodata=np.nan, compress="deflate",
                 tiled=True, blockxsize=512, blockysize=512)
    return p


def save(arr, prof, path, dtype="float32", nodata=np.nan):
    p = prof.copy(); p.update(dtype=dtype, nodata=nodata)
    with rasterio.open(path, "w", **p) as d:
        d.write(arr.astype(dtype), 1)
    log("SAVE", str(path.relative_to(TS_DIR)))


def normalize01(arr, mask, invert=False):
    v = arr[mask & np.isfinite(arr)]
    if v.size == 0:
        return np.zeros_like(arr, dtype="float32")
    lo, hi = np.percentile(v, PCT)
    if hi <= lo:
        hi = lo + 1e-6
    out = np.clip((arr - lo) / (hi - lo), 0, 1).astype("float32")
    if invert:
        out = 1.0 - out
    out[~mask] = 0.0
    out[~np.isfinite(arr)] = 0.0
    return out


def qc_png(arr, title, path, cmap="viridis", vmin=None, vmax=None):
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
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
    log("QC", path.name)


# =============================================================================
# 阶段 A:逐景 SNAP 处理 + 对齐
# =============================================================================
def import_s1():
    if not S1_SCRIPT.exists():
        raise FileNotFoundError(f"找不到 S1 脚本:{S1_SCRIPT}(改 S1_SCRIPT 路径)")
    spec = importlib.util.spec_from_file_location("s1mod", S1_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["s1mod"] = mod
    spec.loader.exec_module(mod)          # 顶层只做 env 引导,main() 有守卫不会跑
    log("IMPORT", f"已加载 S1 模块:{S1_SCRIPT.name}")
    return mod


def align_vh_to_ref(db_tif, prof, out_tif):
    dst = np.full((prof["height"], prof["width"]), np.nan, dtype="float32")
    with rasterio.open(db_tif) as src:
        vh = src.read(VH_BAND_IN_DB).astype("float32")
        if src.nodata is not None and not np.isnan(src.nodata):
            vh[vh == src.nodata] = np.nan
        reproject(source=vh, destination=dst,
                  src_transform=src.transform, src_crs=src.crs,
                  dst_transform=prof["transform"], dst_crs=prof["crs"],
                  resampling=Resampling.bilinear, src_nodata=np.nan, dst_nodata=np.nan)
    with rasterio.open(out_tif, "w", **prof) as d:
        d.write(dst, 1)


def stage_a_process(prof):
    log("STAGE", "A — 逐景 SNAP 处理 + 对齐")
    s1 = import_s1()
    dem_crs = s1.resolve_target_crs()
    _, _, dem_nodata = s1.dem_info_raw()
    log("CONF", f"目标 CRS={dem_crs}  外部DEM nodata={dem_nodata}")
    try:
        s1.require_tools()
    except Exception as e:
        log("WARN", f"require_tools 警告(若 gpt 可用可忽略):{e}")

    zips = sorted(RAW_DIR.rglob("*.zip"))
    log("SCAN", f"{RAW_DIR}:{len(zips)} 个 zip")
    if not zips:
        raise RuntimeError("未找到原始 zip,确认 RAW_DIR")

    index, ok, fail, skip = [], 0, 0, 0
    for i, zp in enumerate(zips, 1):
        m = DATE_RE.search(zp.name)
        if not m:
            log("SKIP", f"({i}/{len(zips)}) 文件名无日期:{zp.name}"); continue
        d = datetime.strptime(m.group(1), "%Y%m%d").date()
        out_aligned = ALIGNED / f"vh_db_{d:%Y%m%d}.tif"
        rec = {"date": str(d), "season_year": season_year(d),
               "aligned": str(out_aligned), "zip": zp.name}
        if out_aligned.exists() and out_aligned.stat().st_size > 1024 * 100:
            log("SKIP", f"({i}/{len(zips)}) 已对齐:{out_aligned.name}")
            index.append(rec); skip += 1; continue
        log("PROC", f"({i}/{len(zips)}) {d} ← {zp.name}")
        try:
            qc = s1.process_scene(zp, dem_crs, dem_nodata)
            db_path = Path(qc.output_path)
            if not db_path.exists():
                raise RuntimeError(f"process_scene 未产出 dB:{db_path}")
            align_vh_to_ref(db_path, prof, out_aligned)
            log("ALIGN", f"→ {out_aligned.name}")
            index.append(rec); ok += 1
        except Exception as e:
            log("FAIL", f"{zp.name}: {e}"); fail += 1

    index.sort(key=lambda r: r["date"])
    (ALIGNED / "_index.json").write_text(json.dumps(index, indent=2, ensure_ascii=False),
                                         encoding="utf-8")
    yr = Counter(r["season_year"] for r in index)
    log("STAGE", f"A 完成:成功 {ok} 跳过 {skip} 失败 {fail};按干季年 {dict(sorted(yr.items()))}")
    return index


# =============================================================================
# 阶段 B:时序特征 + 规则⑤
# =============================================================================
def stage_b_features(prof, index=None):
    log("STAGE", "B — 季内标准差 + 年际趋势 → 规则⑤")
    if index is None:
        idx_path = ALIGNED / "_index.json"
        if not idx_path.exists():
            raise RuntimeError("缺少 aligned_vh/_index.json,请先跑阶段 A")
        index = json.loads(idx_path.read_text(encoding="utf-8"))

    by_year = defaultdict(list)
    for r in index:
        if Path(r["aligned"]).exists():
            by_year[int(r["season_year"])].append(r["aligned"])
    years = sorted(by_year)
    log("LOAD", f"干季年 {years};各年景数 {{{', '.join(f'{y}:{len(by_year[y])}' for y in years)}}}")
    if len(years) < 2:
        raise RuntimeError("可用干季年 < 2,无法做年际趋势")

    H, W = prof["height"], prof["width"]
    with rasterio.open(REF_TIF) as s:
        aoi = np.isfinite(s.read(1).astype("float32"))

    # 逐年:季内标准差 + 年均值
    annual_mean, seasonal_std = {}, {}
    for y in years:
        paths = by_year[y]
        stack = np.full((len(paths), H, W), np.nan, dtype="float32")
        for k, p in enumerate(paths):
            with rasterio.open(p) as s:
                stack[k] = s.read(1)
        amean = np.nanmean(stack, axis=0).astype("float32")
        astd  = np.nanstd(stack, axis=0).astype("float32")
        amean[~aoi] = np.nan; astd[~aoi] = np.nan
        annual_mean[y], seasonal_std[y] = amean, astd
        save(amean, prof, OUT_YEAR / f"vh_annual_mean_{y}.tif")
        save(astd,  prof, OUT_SEAS / f"vh_seasonal_std_{y}.tif")
        qc_png(astd, f"Seasonal VH std {y} (dB)", OUT_QC / f"qc_seasonal_std_{y}.png", "inferno")
        del stack

    # 季内标准差多年平均
    std_mean = np.nanmean(np.stack([seasonal_std[y] for y in years], 0), axis=0).astype("float32")
    std_mean[~aoi] = np.nan
    save(std_mean, prof, OUT_SEAS / "vh_seasonal_std_mean.tif")
    qc_png(std_mean, "Seasonal VH std — multi-year mean (dB)",
           OUT_QC / "qc_seasonal_std_mean.png", "inferno")

    # 年际趋势斜率(等间隔 OLS = (末年 − 首年)/(年跨度))
    y0, yN = years[0], years[-1]
    span = max(yN - y0, 1)
    slope = ((annual_mean[yN] - annual_mean[y0]) / span).astype("float32")  # dB/年
    slope[~aoi] = np.nan
    save(slope, prof, OUT_YEAR / "vh_interannual_slope.tif")
    qc_png(slope, f"Inter-annual VH slope {y0}->{yN} (dB/yr; negative=bared)",
           OUT_QC / "qc_interannual_slope.png", "RdBu", vmin=-2, vmax=2)
    total_drop = (annual_mean[y0] - annual_mean[yN]).astype("float32")
    total_drop[~aoi] = np.nan

    # SAR 扰动指数(0–1)= 以年际"持续变裸"为主(特异),季内 std 仅作小权重辅助
    std_n  = normalize01(std_mean, aoi)
    drop_n = normalize01(np.clip(total_drop, 0, None), aoi)   # 只取下降(变裸)
    disturb = (0.75 * drop_n + 0.25 * std_n).astype("float32")  # 年际为主,季内为辅
    disturb[~aoi] = np.nan
    save(disturb, prof, OUT_EV / "sar_disturbance_index.tif")
    qc_png(disturb, "SAR disturbance index (0-1; inter-annual bared dominant)",
           OUT_QC / "qc_sar_disturbance.png", "magma", 0, 1)

    # 规则⑤(方案1):只用年际"持续变裸"。自适应高百分位 + 绝对下限,避开斑点噪声
    drop_valid = total_drop[aoi & np.isfinite(total_drop)]
    drop_thr_pct = float(np.percentile(drop_valid, RULE_DROP_PCT))
    drop_thr = max(drop_thr_pct, DROP_MIN_DB)
    rule5 = (total_drop > drop_thr) & aoi
    save(rule5.astype("uint8"), prof, OUT_EV / "rule5_sar.tif", dtype="uint8", nodata=0)
    hit, tot = int(rule5.sum()), int(aoi.sum())
    log("RULE5", f"年际降幅阈值 = max(P{RULE_DROP_PCT}={drop_thr_pct:.2f}, "
                 f"{DROP_MIN_DB}dB) = {drop_thr:.2f}dB")
    log("RULE5", f"命中 {hit:,} ({hit/tot*100:.1f}% of AOI)  [仅年际持续变裸;季内 std 不进规则]")

    (OUT_EV / "sar_timeseries_config.json").write_text(json.dumps({
        "years": years, "scenes_per_year": {str(y): len(by_year[y]) for y in years},
        "rule5_scheme": "Scheme 1: inter-annual bared only (seasonal std NOT in rule)",
        "rule_drop_pct": RULE_DROP_PCT, "drop_min_db": DROP_MIN_DB,
        "drop_threshold_db": round(drop_thr, 3),
        "slope_def": f"(mean_{yN} - mean_{y0}) / {span}  dB/yr",
        "disturbance_weights": {"inter_annual_bared": 0.75, "seasonal_std": 0.25},
        "rule5_hit_pct": round(hit / tot * 100, 2),
        "note": "Rule5 = persistent inter-annual VH drop (vegetation removal / bared ground = "
                "mining-expansion signal). Seasonal std kept as reference layer only (low S/N, "
                "confounded by farming/water level), excluded from rule.",
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    log("SAVE", "evidence/sar_timeseries_config.json")
    return hit / tot * 100


# =============================================================================
# 主流程
# =============================================================================
def main():
    print("=" * 72)
    print("Sentinel-1 时序分析(逐景 SNAP → 时序特征 → 规则⑤)")
    print("=" * 72)
    prof = ref_profile()

    index = None
    if RUN_PROCESS:
        index = stage_a_process(prof)
    if RUN_FEATURES:
        hit_pct = stage_b_features(prof, index)
    else:
        hit_pct = None

    print("\n" + "=" * 72)
    print(f"✅ 全流程完成。时序成果 → {TS_DIR}")
    print("   季内:seasonal/  年际:interannual/  证据:evidence/  预览:qc/")
    if hit_pct is not None:
        print(f"   规则⑤命中:{hit_pct:.1f}% of AOI")
    print("\n目检:")
    print("  · qc_interannual_slope:蓝色(负斜率=持续变裸)是否沿河道/采金带聚集")
    print("  · qc_sar_disturbance:高值是否落在河道而非全域弥散")
    print("  · 规则⑤命中率:目标 5–15%。过高调高 RULE_DROP_PCT(如 95),过低调低(如 85)")
    print("\n下一步:sar_disturbance_index → 砂金证据层 gold_ev_sar;rule5_sar → 规则⑤;")
    print("        再与 MNDWI(规则⑥)一起进 6 规则重跑分级,解封高置信。")
    print("=" * 72)


if __name__ == "__main__":
    main()