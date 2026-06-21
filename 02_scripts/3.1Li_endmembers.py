# -*- coding: utf-8 -*-
"""
3.1Li_endmembers.py —— 构建 Li 端元矩阵（方案 A：USGS splib07 → EMIT 244 波长）
                       【优化版：单次目录索引 + 精确匹配 + 2200nm 自动校验】

本脚本
  · 自动检测本地 splib07（已解压则跳过下载/解压；未解压则下载+解压）
  · 提取 10 个端元（4 Li 矿物 + 6 背景含红土 Hematite/Gibbsite）标准光谱，重采样到 EMIT 244 波长
  · 输出端元矩阵 npz + QC 图 + manifest，并自动校验 Muscovite 2200nm 吸收

输入   01_data/processed/emit/emit_wavelengths.json      （键 wavelengths_nm）
       01_data/raw/usgs_splib07/.../ASCIIdata_splib07a/  （已解压）
输出   03_processed_data/emit/endmembers_emit244.npz     E/names/roles/wl_nm
       04_reports/li/endmember_qc.png  /  endmember_manifest.json

格式依据（USGS DS-1035）
  ASCII：首行标题，其后逐值 np.loadtxt(skiprows=1)
  剔除带 -1.23e34 → NaN  |  波长单位 µm → ×1000 转 nm
运行
  conda run -n sierraleone python "D:/mineral exploration/02_scripts/3.1Li_endmembers.py"
"""

from pathlib import Path
import json
import zipfile
import urllib.request
import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_PLT = True
except Exception:
    HAS_PLT = False

# ═══════════════════════════════════════════════════════════════════════════
# 0. 路径与配置
# ═══════════════════════════════════════════════════════════════════════════
ROOT          = Path("D:/mineral exploration")
SPLIB_DIR     = ROOT / "01_data/raw/usgs_splib07"
SPLIB_ZIP     = SPLIB_DIR / "usgs_splib07.zip"
EMIT_WL_JSON  = ROOT / "01_data/processed/emit/emit_wavelengths.json"
OUT_NPZ       = ROOT / "03_processed_data/emit/endmembers_emit244.npz"
QC_DIR        = ROOT / "04_reports/li"

SB_ITEM_ID    = "5807a2a2e4b0841e59e3a18d"
SB_ITEM_JSON  = f"https://www.sciencebase.gov/catalog/item/{SB_ITEM_ID}?format=json"
SB_FALLBACK   = f"https://www.sciencebase.gov/catalog/file/get/{SB_ITEM_ID}?name=usgs_splib07.zip"

DELETED_LO, DELETED_HI = -1.23001e34, -1.22999e34          # 剔除带范围

WL_FILENAME = {   # 按光谱仪共享的波长文件（精确名）
    "ASD":  "splib07a_Wavelengths_ASD_0.35-2.5_microns_2151_ch.txt",
    "BECK": "splib07a_Wavelengths_BECK_Beckman_0.2-3.0_microns.txt",
}

# ── 端元规格（查证过的真实样本标识符）──────────────────────────────────────
ENDMEMBER_SPEC = {
    "Muscovite":  {"role": "li", "spectrometer": "ASD",
                   "sample": "Muscovite_GDS113_Ruby_ASDNGa_AREF"},   # Al-OH 2200 蚀变晕核心
    "Spodumene":  {"role": "li", "spectrometer": "ASD",
                   "sample": "Spodumene_HS210.1B_ASDFRc_AREF"},
    "Lepidolite": {"role": "li", "spectrometer": "ASD",
                   "sample": "Lepidolite_HS167.1B_ASDFRb_AREF"},
    "Cookeite":   {"role": "li", "spectrometer": "BECK",
                   "sample": "Cookeite_CAr-1.a_104-150um_BECKb_AREF"},
    "Kaolinite":  {"role": "background", "spectrometer": "ASD",
                   "sample": "Kaolinite_CM9_ASDNGb_AREF"},
    "Goethite":   {"role": "background", "spectrometer": "ASD",
                   "sample": "Goethite_GDS134_ASDFRb_AREF"},
    "Hematite":   {"role": "background", "spectrometer": "ASD",
                   "sample": "Hematite_HS45.3_ASDFRb_AREF"},        # 红土铁氧化物（补，降 RMSE）
    "Gibbsite":   {"role": "background", "spectrometer": "ASD",
                   "sample": "Gibbsite_HS423.1B_ASDFRb_AREF"},      # 红土 Al-OH 混淆控制（补）
    "Quartz":     {"role": "background", "spectrometer": "ASD",
                   "sample": "Quartz_HS32.1B_ASDFRc_AREF"},
    "Vegetation": {"role": "background", "spectrometer": "BECK",
                   "sample": "Lawn_Grass_GDS91_green_BECKa_AREF"},
}


# ═══════════════════════════════════════════════════════════════════════════
# 1. 定位 splib07（已解压则跳过；否则下载+解压）
# ═══════════════════════════════════════════════════════════════════════════
def find_asciidata_root():
    hits = list(SPLIB_DIR.rglob("ASCIIdata_splib07a"))
    return hits[0] if hits else None


def resolve_download_url():
    try:
        with urllib.request.urlopen(SB_ITEM_JSON, timeout=60) as r:
            meta = json.loads(r.read().decode("utf-8"))
        files = list(meta.get("files", []))
        for fc in meta.get("facets", []):
            files += fc.get("files", [])
        for f in files:
            if f.get("name", "").lower() == "usgs_splib07.zip":
                return f.get("downloadUri") or f.get("url")
    except Exception as e:
        print(f"  [warn] item JSON 解析失败({e})，使用回退链接")
    return SB_FALLBACK


def ensure_splib07():
    root = find_asciidata_root()
    if root:
        print(f"[splib07] 已解压，跳过下载: {root}")
        return root
    SPLIB_DIR.mkdir(parents=True, exist_ok=True)
    if not SPLIB_ZIP.exists():
        url = resolve_download_url()
        print(f"[splib07] 下载: {url}")
        def hook(b, bs, total):
            if total > 0:
                print(f"\r  {min(100, b*bs*100//total):3d}%  "
                      f"({b*bs//(1<<20)}/{total//(1<<20)} MB)", end="")
        urllib.request.urlretrieve(url, SPLIB_ZIP, reporthook=hook); print()
    print(f"[splib07] 解压 {SPLIB_ZIP.name} ...")
    with zipfile.ZipFile(SPLIB_ZIP) as z:
        z.extractall(SPLIB_DIR)
    root = find_asciidata_root()
    if not root:
        raise RuntimeError("解压后未找到 ASCIIdata_splib07a，请检查压缩包完整性")
    return root


# ═══════════════════════════════════════════════════════════════════════════
# 2. 单次目录索引（优化：只遍历一次，之后全是字典查找）
# ═══════════════════════════════════════════════════════════════════════════
def build_file_index(ascii_root):
    """返回 {小写文件名: Path}。整个 ASCIIdata_splib07a 只递归一次。"""
    idx = {}
    for p in ascii_root.rglob("*.txt"):
        idx[p.name.lower()] = p
    print(f"[index] 索引 {len(idx)} 个 .txt 文件（单次遍历）")
    return idx


def lookup(idx, exact_name=None, contains=None):
    """先精确文件名，再子串（兜底）。"""
    if exact_name:
        p = idx.get(exact_name.lower())
        if p:
            return p
    if contains:
        c = contains.lower()
        for name, p in idx.items():
            if c in name:
                return p
    return None


# ═══════════════════════════════════════════════════════════════════════════
# 3. 读取与重采样
# ═══════════════════════════════════════════════════════════════════════════
def load_ascii(path):
    arr = np.loadtxt(path, skiprows=1).astype(np.float64).ravel()
    arr[(arr >= DELETED_LO) & (arr <= DELETED_HI)] = np.nan
    return arr


def load_endmember(idx, sample, spectrometer):
    spec_path = lookup(idx, exact_name=f"splib07a_{sample}.txt", contains=sample)
    if spec_path is None:
        raise FileNotFoundError(f"找不到样本: {sample}")
    wl_path = lookup(idx, exact_name=WL_FILENAME[spectrometer],
                     contains=f"Wavelengths_{spectrometer}")
    if wl_path is None:
        raise FileNotFoundError(f"找不到 {spectrometer} 波长文件")
    refl = load_ascii(spec_path)
    wl   = load_ascii(wl_path) * 1000.0          # µm → nm
    n = min(len(wl), len(refl))
    return wl[:n], refl[:n], spec_path.name


def resample_to_emit(wl_src_nm, refl_src, wl_emit_nm):
    ok = np.isfinite(wl_src_nm) & np.isfinite(refl_src)
    ws, rs = wl_src_nm[ok], refl_src[ok]
    order = np.argsort(ws)
    ws, rs = ws[order], rs[order]
    # 覆盖范围检查（EMIT 落在源范围外会被钳边）
    extrap = (wl_emit_nm.min() < ws.min() - 1) or (wl_emit_nm.max() > ws.max() + 1)
    vec = np.interp(wl_emit_nm, ws, rs).astype(np.float32)
    return vec, extrap, (ws.min(), ws.max())


def load_emit_wavelengths():
    d = json.loads(EMIT_WL_JSON.read_text(encoding="utf-8"))
    wl = np.array(d["wavelengths_nm"], dtype=np.float64)
    print(f"[EMIT] {len(wl)} 波长  {wl.min():.0f}-{wl.max():.0f}nm")
    return wl


def band_depth_2200(wl_emit, refl):
    """三点连续统去除算 2200nm 吸收深度，用于自动校验波长对齐。"""
    def nb(t): return int(np.argmin(np.abs(wl_emit - t)))
    ci, li, ri = nb(2200), nb(2120), nb(2280)
    cont = refl[li] + (refl[ri]-refl[li]) * (wl_emit[ci]-wl_emit[li])/(wl_emit[ri]-wl_emit[li])
    return float(1.0 - refl[ci]/cont) if cont > 0 else float("nan")


# ═══════════════════════════════════════════════════════════════════════════
# 主流程
# ═══════════════════════════════════════════════════════════════════════════
def main():
    print("=" * 72)
    print("3.1  构建 Li 端元矩阵（优化版）")
    print("=" * 72)
    OUT_NPZ.parent.mkdir(parents=True, exist_ok=True)
    QC_DIR.mkdir(parents=True, exist_ok=True)

    wl_emit    = load_emit_wavelengths()
    ascii_root = ensure_splib07()
    idx        = build_file_index(ascii_root)

    E, names, roles, manifest, missing = [], [], [], {}, []
    print("\n[提取端元]")
    for label, spec in ENDMEMBER_SPEC.items():
        try:
            wl_src, refl, src_name = load_endmember(idx, spec["sample"], spec["spectrometer"])
            vec, extrap, srng = resample_to_emit(wl_src, refl, wl_emit)
            E.append(vec); names.append(label); roles.append(spec["role"])
            manifest[label] = {"status": "OK", "sample": spec["sample"],
                               "source_file": src_name, "role": spec["role"],
                               "src_range_nm": [round(srng[0],1), round(srng[1],1)],
                               "extrapolated": bool(extrap)}
            flag = "  [外推!]" if extrap else ""
            print(f"  OK  {label:11s} <- {src_name}{flag}")
        except Exception as e:
            missing.append(label)
            manifest[label] = {"status": "MISSING", "sample": spec["sample"], "error": str(e)}
            print(f"  XX  {label:11s} {e}")

    if not E:
        raise RuntimeError("无端元成功加载，请检查 ASCIIdata_splib07a 是否完整。")

    E = np.vstack(E).astype(np.float32)
    np.savez(OUT_NPZ, E=E, names=np.array(names), roles=np.array(roles),
             wl_nm=wl_emit.astype(np.float32))
    QC_DIR.joinpath("endmember_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    # ── 自动校验：Al-OH 2200nm 吸收（波长对齐的硬指标）─────────────────────
    print("\n[2200nm Al-OH 自动校验]")
    for li_min in ["Muscovite", "Lepidolite"]:
        if li_min in names:
            bd = band_depth_2200(wl_emit, E[names.index(li_min)])
            verdict = "PASS" if bd > 0.02 else "CHECK(吸收过弱,疑波长错位)"
            print(f"  {li_min:11s} BD_2200 = {bd:+.4f}  -> {verdict}")

    # ── QC 图 ─────────────────────────────────────────────────────────────
    if HAS_PLT:
        plt.figure(figsize=(10, 5))
        for i, nm in enumerate(names):
            plt.plot(wl_emit, E[i], lw=1.2, label=nm)
        plt.axvline(2200, ls="--", c="gray", lw=0.8)
        plt.text(2210, 0.9*float(np.nanmax(E)), "Al-OH 2200nm", fontsize=8)
        plt.xlabel("Wavelength (nm)"); plt.ylabel("Reflectance")
        plt.title("Li endmembers resampled to EMIT 244 bands")
        plt.legend(fontsize=7); plt.tight_layout()
        plt.savefig(QC_DIR / "endmember_qc.png", dpi=130)
        print(f"\n[QC] -> {QC_DIR/'endmember_qc.png'}")

    print("\n" + "=" * 72)
    print(f"OK  端元矩阵 E = {E.shape}  -> {OUT_NPZ}")
    print(f"    成功 {len(names)}: {names}")
    if missing:
        print(f"    缺失 {missing}")
    print("    若 2200nm 校验 PASS 且无 [外推!]，即可进入 3.2")
    print("=" * 72)


if __name__ == "__main__":
    main()