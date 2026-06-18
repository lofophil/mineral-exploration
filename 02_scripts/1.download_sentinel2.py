# -*- coding: utf-8 -*-
"""
02_download_preprocess_sentinel2.py  (FIXED — aligned with the Sentinel-1 workflow)

Sentinel-2 L2A dry-season download + SCL cloud masking + native-resolution median mosaic
+ DEM CRS/extent clip + QC for Kenema mineral exploration.

Fixes applied vs. the previous version (mirrors the proven Sentinel-1 script)
---------------------------------------------------------------------------------
1.  CDSE token now auto-refreshes (the access token lives only ~10 min). A CDSEAuth
    manager stores the refresh_token, refreshes before expiry, and re-authenticates on
    401/403. The token is fetched fresh before every download attempt. The old script
    fetched ONE token at the start and reused it for the whole batch, so any download run
    longer than ~10 minutes (very likely for ~1 GB S2 products) died with HTTP 401.
2.  Download now follows HTTP redirects MANUALLY and re-sends the Authorization header on
    every hop. Python `requests` strips the auth header on cross-host redirects by default,
    which broke CDSE downloads (CDSE redirects to a storage node that still needs the Bearer
    token). The old `requests.get(..., stream=True)` with default redirects silently saved an
    HTML error page or a truncated file.
3.  ZIP validation before SKIP_EXISTS. The old code skipped any local file > 10 MB, so a
    truncated/partial download was wrongly treated as complete. Now a ZIP is accepted only
    when it opens, passes CRC, contains MTD_MSIL2A.xml, an SCL 20 m JP2, and at least one
    requested band JP2. Corrupt/partial products are deleted and re-downloaded.
4.  Resume from a partial .part file via HTTP Range when the server supports it.
5.  **CRITICAL for mineral indices** — Processing Baseline 04.00 (since 2022-01-25, i.e. ALL
    dry-season dates here) shifts L2A reflectance by BOA_ADD_OFFSET (= -1000) and scales by
    QUANTIFICATION_VALUE (= 10000):  reflectance = (DN + BOA_ADD_OFFSET) / QUANTIFICATION_VALUE.
    The old script kept "raw DN" with the +1000 offset baked in. Feeding that into band ratios
    (Fe oxide B4/B2, clay B11/B12, NDVI, ...) gives WRONG indices, because an additive offset
    distorts ratios — worst over the dark alteration targets you care about. The fix reads the
    real offset/quantification from MTD_MSIL2A.xml and converts every band to true surface
    reflectance (float32, ~0..1) before masking and compositing. Downstream index scripts then
    work on physically correct reflectance.
6.  Process exactly the scenes downloaded/selected this run (passed through from the download
    stage) instead of re-globbing every S2*.zip left in RAW_DIR from previous runs.
7.  Full-resource median: nodata-aware, windowed per-block nanmedian (no need to hold every
    scene fully in RAM at once); uses all CPU cores for warping. Safe even with many scenes.
8.  Optional QuickLook composites from the finished mosaics (true-colour B04/B03/B02 and an
    alteration false-colour B12/B11/B04) — the S2 analogue of the S1 RGB visual, so you can
    eyeball the result in QGIS. Spectral *indices* remain the job of the separate 03_indices.py.

Project root: D:\\mineral exploration
Run:
    cd "D:\\mineral exploration"
    python "02_scripts\\02_download_preprocess_sentinel2.py"

Credentials (PROJECT_ROOT/.env or environment):
    CDSE_USERNAME=...   CDSE_PASSWORD=...   (optional CDSE_TOTP for 2FA)

Dependencies:
    pip install requests geopandas shapely rasterio numpy
"""

from __future__ import annotations

import csv
import json
import math
import os
import re
import shutil
import time
import warnings
import zipfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import requests
from shapely.geometry import Polygon, shape
from shapely import wkt as shapely_wkt

try:
    import geopandas as gpd  # optional; AOI falls back to DEM bounds.
    from shapely.ops import unary_union
except Exception:
    gpd = None

import rasterio
from rasterio.crs import CRS as RioCRS
from rasterio.enums import Resampling
from rasterio.warp import reproject, transform_bounds
from rasterio.transform import from_origin

# =============================================================================
# 0. CONFIG
# =============================================================================
PROJECT_ROOT = Path(r"D:\mineral exploration")

DEM_PATH = PROJECT_ROOT / "01_data" / "processed" / "dem" / "dem_clip.tif"
AOI_GEOJSON = PROJECT_ROOT / "01_data" / "processed" / "dem" / "dem_boundary.geojson"

RAW_DIR = PROJECT_ROOT / "01_data" / "raw" / "sentinel2"
PROC_DIR = PROJECT_ROOT / "01_data" / "processed" / "sentinel2"
SCENE_DIR = PROC_DIR / "scenes"
MOSAIC_DIR = PROC_DIR / "mosaic"
WORK_DIR = PROJECT_ROOT / "03_processing" / "sentinel2_work"
LOG_DIR = PROJECT_ROOT / "04_reports" / "01_download_logs"
QC_DIR = PROJECT_ROOT / "04_reports" / "sentinel_qc"

CDSE_TOKEN_URL = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
CDSE_ODATA_URL = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
CDSE_DOWNLOAD_URL = "https://download.dataspace.copernicus.eu/odata/v1/Products"

# Sierra Leone / Kenema dry-season windows (same as the S1 script).
DRY_SEASONS = [
    ("2023-11-01", "2024-05-31"),
    ("2024-11-01", "2025-05-31"),
    ("2025-11-01", "2026-05-29"),
]

# Coarse pre-download product cloud filter; real masking is SCL-based per pixel.
MAX_PRODUCT_CLOUD_PERCENT = 45.0
MAX_PRODUCTS_PER_SEASON = 180
MIN_AOI_INTERSECTION_RATIO = 0.05
MAX_PRODUCTS_PER_TILE_PER_SEASON = 18  # None = keep all filtered products.

# SCL classes to mask. 0 nodata,1 defective,2 dark/shadow,3 cloud shadow,
# 8 med-cloud,9 high-cloud,10 cirrus,11 snow. Kept: 4 veg,5 bare soil,6 water,7 unclassified.
KEEP_UNCLASSIFIED = True  # class 7
SCL_BAD_BASE = {0, 1, 2, 3, 8, 9, 10, 11}

# Native band groups; no cross-resolution upsampling.
BANDS_BY_RES = {
    "10m": ["B02", "B03", "B04", "B08"],
    "20m": ["B05", "B06", "B07", "B8A", "B11", "B12"],
    "60m": ["B01", "B09"],
}
RES_METERS = {"10m": 10.0, "20m": 20.0, "60m": 60.0}

# Sentinel-2 L2A reflectance scaling (read from metadata; these are the standard fallbacks).
DEFAULT_QUANTIFICATION_VALUE = 10000.0
DEFAULT_BOA_ADD_OFFSET = -1000.0  # baseline >= 04.00 (2022-01-25 onward).

NODATA_FLOAT = -9999.0
CHUNK_SIZE = 1024 * 1024 * 8
RETRY = 4
MAX_REDIRECTS = 10
REQUEST_TIMEOUT = 180
TOKEN_SAFETY_MARGIN_S = 60

# Resource / behaviour switches (high-end workstation: process everything).
DOWNLOAD_ENABLED = True
PROCESS_ENABLED = True
DELETE_UNZIPPED_SAFE_AFTER_PROCESS = False
MAKE_QUICKLOOK = os.getenv("S2_QUICKLOOK", "1") == "1"
WARP_THREADS = int(os.getenv("S2_WARP_THREADS", str(os.cpu_count() or 8)))  # rasterio reproject num_threads.

# =============================================================================
# 1. RECORDS
# =============================================================================
@dataclass
class ProductRecord:
    mission: str
    product_id: str
    name: str
    dry_season: str
    sensing_start: str
    tile_id: str
    cloud_cover: float
    size_gb: float
    intersection_ratio: float
    local_path: str
    status: str
    error: str = ""


@dataclass
class S2SceneQC:
    product: str
    tile_id: str
    sensing_date: str
    resolution_group: str
    valid_ratio_after_scl_mask: float
    nodata_ratio_after_clip: float
    shadow_ratio_scl3: float
    cloud_ratio_scl8_9: float
    cirrus_ratio_scl10: float
    snow_ratio_scl11: float
    crs_match_dem: bool
    output_path: str
    status: str
    error: str = ""


@dataclass
class S2MosaicQC:
    resolution_group: str
    bands: str
    output_path: str
    crs_match_dem: bool
    width: int
    height: int
    valid_ratio_all_bands: float
    valid_ratio_any_band: float
    scene_count: int
    status: str
    error: str = ""

# =============================================================================
# 2. BASIC UTILITIES
# =============================================================================
def ensure_dirs() -> None:
    for d in [RAW_DIR, PROC_DIR, SCENE_DIR, MOSAIC_DIR, WORK_DIR, LOG_DIR, QC_DIR]:
        d.mkdir(parents=True, exist_ok=True)


def load_env_file() -> None:
    env_path = PROJECT_ROOT / ".env"
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and value and not os.getenv(key):
            os.environ[key] = value


def safe_float(value, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return default


def crs_equal(a, b) -> bool:
    try:
        return RioCRS.from_user_input(a) == RioCRS.from_user_input(b)
    except Exception:
        return False


def load_aoi_wkt() -> Tuple[str, object, float]:
    """AOI from DEM bounds (robust). Falls back to the DEM-boundary GeoJSON, then a bbox."""
    if DEM_PATH.exists():
        with rasterio.open(DEM_PATH) as ds:
            if ds.crs is not None:
                left, bottom, right, top = transform_bounds(ds.crs, "EPSG:4326", *ds.bounds, densify_pts=21)
                poly = Polygon([(left, bottom), (right, bottom), (right, top), (left, top), (left, bottom)])
                print(f"[S2] AOI derived from DEM bounds in EPSG:4326: {left:.6f}, {bottom:.6f}, {right:.6f}, {top:.6f}")
                return poly.wkt, poly, float(poly.area)
    if gpd is not None and AOI_GEOJSON.exists():
        gdf = gpd.read_file(AOI_GEOJSON).to_crs("EPSG:4326")
        geom = unary_union(gdf.geometry)
        return geom.wkt, geom, float(geom.area)
    poly = Polygon([(-11.6, 7.5), (-10.6, 7.5), (-10.6, 8.3), (-11.6, 8.3), (-11.6, 7.5)])
    return poly.wkt, poly, float(poly.area)


# 目标投影：与 Sentinel-1 链路一致，强制 UTM Zone 29N（单位米）。
TARGET_CRS = RioCRS.from_epsg(32629)

def get_dem_profile():
    if not DEM_PATH.exists():
        raise FileNotFoundError(f"DEM 不存在: {DEM_PATH}")
    with rasterio.open(DEM_PATH) as dem:
        if dem.crs is None:
            raise RuntimeError(f"DEM 没有 CRS: {DEM_PATH}")
        # DEM 可能是经纬度(EPSG:4326)。把它的范围转换到 UTM 29N，并对齐到分辨率网格，
        # 这样 width/height 才是用"米/分辨率"算出来的合理像素数，而不是"度/10"被压成 1×1。
        left, bottom, right, top = transform_bounds(dem.crs, TARGET_CRS, *dem.bounds, densify_pts=21)
        # 对齐到 60 m(三组分辨率的最大公约数)整数边界，保证三组网格完美嵌套。
        snap = 60.0
        left = math.floor(left / snap) * snap
        bottom = math.floor(bottom / snap) * snap
        right = math.ceil(right / snap) * snap
        top = math.ceil(top / snap) * snap
        utm_bounds = (left, bottom, right, top)
        print(f"[S2] Target CRS: EPSG:32629 | UTM bounds (snapped 60m): {utm_bounds}")
        return TARGET_CRS, utm_bounds


def attr_value(item: dict, names: Iterable[str], default=""):
    keys = {n.lower() for n in names}
    for a in item.get("Attributes", []):
        if a.get("Name", "").lower() in keys:
            val = a.get("Value", default)
            return default if val is None else val
    return default


def tile_from_name(name: str) -> str:
    m = re.search(r"_T(\d{2}[A-Z]{3})_", name)
    return m.group(1) if m else "UNKNOWN"


def sensing_date_from_name(name: str) -> str:
    m = re.search(r"_(\d{8})T\d{6}_", name)
    return m.group(1) if m else "UNKNOWN"


def safe_name_from_zip(zip_path: Path) -> str:
    stem = zip_path.stem
    return stem[:-5] if stem.endswith(".SAFE") else stem

# =============================================================================
# 3. CDSE AUTH (token refresh-aware) — mirrors the S1 script
# =============================================================================
class CDSEAuth:
    def __init__(self) -> None:
        self.access_token: Optional[str] = None
        self.refresh_token: Optional[str] = None
        self.access_expiry: float = 0.0
        self.refresh_expiry: float = 0.0

    def _store(self, payload: dict) -> None:
        now = time.time()
        self.access_token = payload["access_token"]
        self.refresh_token = payload.get("refresh_token", self.refresh_token)
        self.access_expiry = now + safe_float(payload.get("expires_in", 600), 600) - TOKEN_SAFETY_MARGIN_S
        self.refresh_expiry = now + safe_float(payload.get("refresh_expires_in", 3600), 3600) - TOKEN_SAFETY_MARGIN_S

    def _password_login(self) -> None:
        load_env_file()
        username = os.getenv("CDSE_USERNAME")
        password = os.getenv("CDSE_PASSWORD")
        if not username or not password:
            raise RuntimeError("请设置环境变量 CDSE_USERNAME 和 CDSE_PASSWORD（或在项目根目录建 .env）")
        data = {
            "client_id": "cdse-public",
            "username": username,
            "password": password,
            "grant_type": "password",
        }
        totp = os.getenv("CDSE_TOTP")
        if totp:
            data["totp"] = totp
        r = requests.post(CDSE_TOKEN_URL, data=data, timeout=60)
        if r.status_code >= 400:
            raise RuntimeError(f"CDSE 登录失败 HTTP {r.status_code}: {r.text[:300]}")
        self._store(r.json())
        print("[AUTH] CDSE password login OK.")

    def _refresh(self) -> None:
        data = {"client_id": "cdse-public", "grant_type": "refresh_token", "refresh_token": self.refresh_token}
        r = requests.post(CDSE_TOKEN_URL, data=data, timeout=60)
        if r.status_code >= 400:
            raise RuntimeError(f"refresh failed HTTP {r.status_code}")
        self._store(r.json())
        print("[AUTH] CDSE token refreshed.")

    def token(self) -> str:
        now = time.time()
        if self.access_token is None:
            self._password_login()
        elif now >= self.access_expiry:
            if self.refresh_token and now < self.refresh_expiry:
                try:
                    self._refresh()
                except Exception as exc:
                    print(f"[AUTH] refresh failed ({exc}); re-logging in.")
                    self._password_login()
            else:
                self._password_login()
        return self.access_token  # type: ignore[return-value]

    def invalidate(self) -> None:
        self.access_expiry = 0.0

# =============================================================================
# 4. CDSE QUERY
# =============================================================================
def odata_query(filter_expr: str, top: int) -> List[dict]:
    params = {
        "$filter": filter_expr,
        "$top": str(top),
        "$orderby": "ContentDate/Start desc",
        "$expand": "Attributes",
    }
    results: List[dict] = []
    url: Optional[str] = CDSE_ODATA_URL
    while url and len(results) < top:
        # CDSE 目录服务偶尔响应慢/瞬断；每个分页请求重试，避免一次超时就让整个搜索崩掉。
        payload = None
        for attempt in range(1, RETRY + 1):
            try:
                r = requests.get(
                    url,
                    params=params if url == CDSE_ODATA_URL else None,
                    timeout=(30, 180),  # (连接超时, 读取超时)；读取放宽到 180s
                )
                r.raise_for_status()
                payload = r.json()
                break
            except requests.exceptions.RequestException as exc:
                if attempt == RETRY:
                    raise RuntimeError(f"OData 查询失败（已重试 {RETRY} 次）: {exc}") from exc
                wait = 5 * attempt
                print(f"  [S2-SEARCH] query timeout/err, retry {attempt}/{RETRY} in {wait}s: {exc}")
                time.sleep(wait)
        if payload is None:
            break
        results.extend(payload.get("value", []))
        url = payload.get("@odata.nextLink")
        params = None
    return results[:top]


def item_geometry(item: dict):
    geo = item.get("GeoFootprint")
    if isinstance(geo, dict):
        try:
            return shape(geo)
        except Exception:
            pass
    fp = item.get("Footprint")
    if isinstance(fp, str):
        m = re.search(r"(MULTIPOLYGON|POLYGON)\s*\(.*\)", fp, flags=re.IGNORECASE)
        if m:
            try:
                return shapely_wkt.loads(m.group(0))
            except Exception:
                pass
    return None


def intersection_ratio(item: dict, aoi_geom, aoi_area: float) -> float:
    geom = item_geometry(item)
    if geom is None or aoi_area <= 0:
        return 0.0
    try:
        return float(geom.intersection(aoi_geom).area / aoi_area)
    except Exception:
        return 0.0


def search_sentinel2(aoi_wkt: str, aoi_geom, aoi_area: float) -> List[Tuple[dict, str]]:
    selected: List[Tuple[dict, str]] = []
    for start, end in DRY_SEASONS:
        season_label = f"{start}_{end}"
        print(f"[S2-SEARCH] Dry season {start} -> {end}")
        filt = (
            "Collection/Name eq 'SENTINEL-2' "
            f"and ContentDate/Start ge {start}T00:00:00.000Z "
            f"and ContentDate/Start le {end}T23:59:59.000Z "
            f"and OData.CSC.Intersects(area=geography'SRID=4326;{aoi_wkt}')"
        )
        items = odata_query(filt, MAX_PRODUCTS_PER_SEASON)
        print(f"  raw candidates: {len(items)}")
        filtered: List[dict] = []
        for item in items:
            name = item.get("Name", "")
            if "MSIL2A" not in name:
                continue
            cc = safe_float(attr_value(item, ["cloudCover", "cloud cover"], 100.0), 100.0)
            if cc > MAX_PRODUCT_CLOUD_PERCENT:
                continue
            ratio = intersection_ratio(item, aoi_geom, aoi_area)
            if ratio < MIN_AOI_INTERSECTION_RATIO:
                continue
            filtered.append(item)

        if MAX_PRODUCTS_PER_TILE_PER_SEASON:
            buckets: Dict[str, List[dict]] = {}
            for it in filtered:
                buckets.setdefault(tile_from_name(it.get("Name", "")), []).append(it)
            limited: List[dict] = []
            for tile, arr in buckets.items():
                arr.sort(key=lambda it: (
                    safe_float(attr_value(it, ["cloudCover", "cloud cover"], 100.0), 100.0),
                    -intersection_ratio(it, aoi_geom, aoi_area),
                ))
                limited.extend(arr[:MAX_PRODUCTS_PER_TILE_PER_SEASON])
            filtered = limited

        print(f"  filtered L2A candidates: {len(filtered)}")
        for item in filtered:
            selected.append((item, season_label))

    seen = set()
    unique: List[Tuple[dict, str]] = []
    for item, season in selected:
        pid = item.get("Id")
        if pid and pid not in seen:
            unique.append((item, season))
            seen.add(pid)
    # Report tiles found (helps verify full AOI coverage across S2 tiles).
    tiles: Dict[str, int] = {}
    for it, _ in unique:
        tiles[tile_from_name(it.get("Name", ""))] = tiles.get(tile_from_name(it.get("Name", "")), 0) + 1
    print(f"[S2] Selected products by tile: {tiles}")
    return unique

# =============================================================================
# 5. CDSE DOWNLOAD (manual redirect + token refresh + resume + validation)
# =============================================================================
def _product_zip_name(name: str) -> str:
    return name if name.endswith(".zip") else f"{name}.zip"


def validate_s2_l2a_zip(zip_path: Path) -> Tuple[bool, str]:
    """A complete S2 L2A SAFE ZIP must open, pass CRC, and contain the product metadata,
    an SCL 20 m JP2, and at least one requested band JP2."""
    if not zip_path.exists():
        return False, "missing"
    if zip_path.stat().st_size < 50 * 1024 * 1024:
        return False, f"too small ({zip_path.stat().st_size / 1024**2:.1f} MB)"
    try:
        with zipfile.ZipFile(zip_path, "r") as z:
            bad = z.testzip()
            if bad:
                return False, f"zip CRC failed at {bad}"
            names = [n.replace("\\", "/").lower() for n in z.namelist()]
    except Exception as exc:
        return False, f"zip open failed: {exc}"
    has_mtd = any(n.endswith("mtd_msil2a.xml") for n in names)
    has_scl = any(("img_data/r20m/" in n and "_scl_20m.jp2" in n) or n.endswith("_scl_20m.jp2") for n in names)
    wanted = {b.lower() for grp in BANDS_BY_RES.values() for b in grp}
    has_band = any(n.endswith(".jp2") and any(f"_{b}_" in n for b in wanted) for n in names)
    missing = []
    if not has_mtd:
        missing.append("MTD_MSIL2A.xml")
    if not has_scl:
        missing.append("SCL 20m jp2")
    if not has_band:
        missing.append("band jp2")
    if missing:
        return False, "missing " + ", ".join(missing)
    return True, "OK mtd=1 scl=1 bands>=1"


def delete_bad_local_product(out_path: Path) -> None:
    for p in [out_path, out_path.with_suffix(out_path.suffix + ".part")]:
        try:
            if p.exists():
                print(f"  [ZIP-VALIDATE] deleting invalid local file: {p}")
                p.unlink()
        except Exception as exc:
            print(f"  [ZIP-VALIDATE] failed to delete {p}: {exc}")


def _follow_redirects_get(session: requests.Session, url: str, token: str,
                          range_start: int = 0) -> requests.Response:
    """GET that follows redirects MANUALLY, re-sending the Bearer (and Range) header each hop."""
    headers = {"Authorization": f"Bearer {token}"}
    if range_start > 0:
        headers["Range"] = f"bytes={range_start}-"
    cur = url
    for _ in range(MAX_REDIRECTS):
        r = session.get(cur, headers=headers, stream=True, allow_redirects=False, timeout=REQUEST_TIMEOUT)
        if r.status_code in (301, 302, 303, 307, 308):
            loc = r.headers.get("Location")
            r.close()
            if not loc:
                raise RuntimeError("redirect without Location header")
            cur = loc
            continue
        return r
    raise RuntimeError("too many redirects")


def download_product(auth: CDSEAuth, pid: str, out_path: Path) -> Tuple[str, str]:
    if out_path.exists():
        ok, reason = validate_s2_l2a_zip(out_path)
        if ok:
            print(f"  [ZIP-VALIDATE] existing ZIP OK: {reason}")
            return "SKIP_EXISTS", ""
        print(f"  [ZIP-VALIDATE] existing ZIP invalid -> re-download: {reason}")
        delete_bad_local_product(out_path)

    url = f"{CDSE_DOWNLOAD_URL}({pid})/$value"
    tmp = out_path.with_suffix(out_path.suffix + ".part")
    session = requests.Session()
    for attempt in range(1, RETRY + 1):
        r = None
        try:
            token = auth.token()
            resume = tmp.stat().st_size if tmp.exists() else 0
            r = _follow_redirects_get(session, url, token, range_start=resume)

            if r.status_code in (401, 403):
                r.close()
                auth.invalidate()
                raise RuntimeError(f"auth HTTP {r.status_code}")
            if resume > 0 and r.status_code == 206:
                mode = "ab"
            elif r.status_code == 200:
                mode = "wb"; resume = 0
            elif r.status_code == 416:  # range not satisfiable -> restart
                r.close()
                if tmp.exists():
                    tmp.unlink()
                resume = 0
                r = _follow_redirects_get(session, url, token, range_start=0)
                mode = "wb"
            else:
                r.raise_for_status()
                raise RuntimeError(f"unexpected HTTP {r.status_code}")

            with open(tmp, mode) as f:
                for chunk in r.iter_content(chunk_size=CHUNK_SIZE):
                    if chunk:
                        f.write(chunk)
            r.close()

            if tmp.stat().st_size < 50 * 1024 * 1024:
                return "FAILED", "downloaded file too small"
            tmp.replace(out_path)
            ok, reason = validate_s2_l2a_zip(out_path)
            if not ok:
                delete_bad_local_product(out_path)
                raise RuntimeError(f"downloaded ZIP failed validation: {reason}")
            print(f"  [ZIP-VALIDATE] downloaded ZIP OK: {reason}")
            return "DOWNLOADED", ""
        except Exception as exc:
            if r is not None:
                try:
                    r.close()
                except Exception:
                    pass
            if attempt == RETRY:
                return "FAILED", str(exc)
            print(f"  retry {attempt}/{RETRY}: {exc}")
            time.sleep(5 * attempt)
    return "FAILED", "unknown"


def download_sentinel2() -> List[ProductRecord]:
    aoi_wkt, aoi_geom, aoi_area = load_aoi_wkt()
    items = search_sentinel2(aoi_wkt, aoi_geom, aoi_area)
    print(f"[S2] Target L2A dry-season products after filters: {len(items)}")
    if not items:
        return []
    auth = CDSEAuth()
    records: List[ProductRecord] = []
    for i, (item, season_label) in enumerate(items, 1):
        name = item.get("Name", "")
        pid = item.get("Id", "")
        out = RAW_DIR / _product_zip_name(name)
        cc = safe_float(attr_value(item, ["cloudCover", "cloud cover"], 100.0), 100.0)
        ratio = intersection_ratio(item, aoi_geom, aoi_area)
        size_gb = safe_float(item.get("ContentLength", 0)) / 1024**3
        print(f"[{i}/{len(items)}] {name} | tile={tile_from_name(name)} | cloud={cc:.1f}% | AOI={ratio:.2%} | {size_gb:.2f}GB")
        status, error = download_product(auth, pid, out)
        print(f"  -> {status} {error}")
        records.append(ProductRecord(
            mission="Sentinel-2",
            product_id=pid,
            name=name,
            dry_season=season_label,
            sensing_start=item.get("ContentDate", {}).get("Start", ""),
            tile_id=tile_from_name(name),
            cloud_cover=cc,
            size_gb=size_gb,
            intersection_ratio=ratio,
            local_path=str(out),
            status=status,
            error=error,
        ))
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = LOG_DIR / f"sentinel2_inventory_{ts}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(ProductRecord.__annotations__.keys()))
        writer.writeheader()
        for r in records:
            writer.writerow(asdict(r))
    print("[S2] Download inventory saved:", csv_path)
    return records

# =============================================================================
# 6. SAFE / BAND DISCOVERY + REFLECTANCE SCALING
# =============================================================================
def unzip_product(zip_path: Path) -> Path:
    safe_name = safe_name_from_zip(zip_path)
    direct_safe = WORK_DIR / f"{safe_name}.SAFE"
    if direct_safe.exists():
        return direct_safe
    out = WORK_DIR / safe_name
    if out.exists():
        found = list(out.glob("*.SAFE"))
        if found:
            return found[0]
    out.mkdir(parents=True, exist_ok=True)
    print(f"[S2-UNZIP] {zip_path.name}")
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(out)
    found = list(out.glob("*.SAFE"))
    if not found:
        raise RuntimeError(f"解压后未找到 SAFE: {zip_path}")
    return found[0]


def find_band_jp2(safe: Path, band: str, res: str) -> Optional[Path]:
    patterns = [
        f"GRANULE/*/IMG_DATA/R{res}/*_{band}_{res}.jp2",
        f"GRANULE/*/IMG_DATA/*_{band}_{res}.jp2",
    ]
    for p in patterns:
        matches = list(safe.glob(p))
        if matches:
            return matches[0]
    return None


def find_scl(safe: Path) -> Optional[Path]:
    matches = list(safe.glob("GRANULE/*/IMG_DATA/R20m/*_SCL_20m.jp2"))
    if matches:
        return matches[0]
    matches = list(safe.glob("GRANULE/*/IMG_DATA/*_SCL_20m.jp2"))
    return matches[0] if matches else None


def read_l2a_radiometry(safe: Path) -> Tuple[float, Dict[str, float]]:
    """Read QUANTIFICATION_VALUE (BOA) and per-band BOA_ADD_OFFSET from MTD_MSIL2A.xml.

    Baseline >= 04.00 (all dates here) embeds these. We map BOA_ADD_OFFSET band_id -> value;
    band_id ordering follows the product's <Spectral_Information_List> (B01,B02,...,B12,B8A).
    Falls back to the standard -1000 / 10000 if the metadata is absent (pre-04.00 products).
    """
    mtd = list(safe.glob("MTD_MSIL2A.xml"))
    quant = DEFAULT_QUANTIFICATION_VALUE
    # Default: every band offset = -1000 (true for baseline >= 04.00).
    offsets: Dict[str, float] = {b: DEFAULT_BOA_ADD_OFFSET for grp in BANDS_BY_RES.values() for b in grp}
    if not mtd:
        print("  [S2-RADIO] MTD_MSIL2A.xml not found -> using defaults (offset -1000, quant 10000).")
        return quant, offsets
    try:
        root = ET.parse(str(mtd[0])).getroot()
        # band physical names in product order, to map BOA_ADD_OFFSET band_id -> Bxx.
        band_order: List[str] = []
        for elem in root.iter():
            tag = elem.tag.split("}")[-1]
            if tag == "Spectral_Information" and elem.get("physicalBand"):
                band_order.append(elem.get("physicalBand").replace("B0", "B").replace("B", "B"))
        # normalise names like "B8A" / "B2" -> keep as-is; build index->name
        norm_order = []
        for nm in band_order:
            n = nm.upper()
            if n in ("B1",): n = "B01"
            if len(n) == 2 and n[1].isdigit(): n = "B0" + n[1]
            norm_order.append(n)
        found_quant = False
        for elem in root.iter():
            tag = elem.tag.split("}")[-1]
            if tag == "QUANTIFICATION_VALUE" and elem.text and not found_quant:
                quant = safe_float(elem.text, DEFAULT_QUANTIFICATION_VALUE)
                found_quant = True
            if tag == "BOA_ADD_OFFSET" and elem.text is not None:
                bid = elem.get("band_id")
                val = safe_float(elem.text, DEFAULT_BOA_ADD_OFFSET)
                if bid is not None and bid.isdigit() and int(bid) < len(norm_order):
                    offsets[norm_order[int(bid)]] = val
                else:
                    for b in list(offsets.keys()):
                        offsets[b] = val
        print(f"  [S2-RADIO] quantification={quant:g}, BOA offsets (sample B04={offsets.get('B04')}, B11={offsets.get('B11')})")
    except Exception as exc:
        print(f"  [S2-RADIO] metadata parse failed ({exc}); using defaults (offset -1000, quant 10000).")
    return quant, offsets


def scl_bad_mask(scl_arr: np.ndarray) -> np.ndarray:
    bad = set(SCL_BAD_BASE)
    if not KEEP_UNCLASSIFIED:
        bad.add(7)
    return np.isin(scl_arr, list(bad))

# =============================================================================
# 7. DEM CRS CLIP / PROCESSING
# =============================================================================
def target_grid_for_res(dst_crs, dem_bounds, res_m: float):
    left, bottom, right, top = dem_bounds
    width = int(math.ceil((right - left) / res_m))
    height = int(math.ceil((top - bottom) / res_m))
    transform = from_origin(left, top, res_m, res_m)
    return transform, width, height


def warp_to_dem_crs_clip(src_path: Path, dst_path: Path, dst_crs, dem_bounds, res_m: float,
                         resampling: Resampling, src_nodata=None, dst_nodata=None) -> Path:
    transform, width, height = target_grid_for_res(dst_crs, dem_bounds, res_m)
    with rasterio.open(src_path) as src:
        profile = src.profile.copy()
        dtype = src.dtypes[0]
        nodata = dst_nodata if dst_nodata is not None else src_nodata
        profile.update(driver="GTiff", crs=dst_crs, transform=transform, width=width, height=height,
                       count=src.count, dtype=dtype, nodata=nodata, compress="deflate",
                       tiled=True, blockxsize=256, blockysize=256, BIGTIFF="YES")
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(dst_path, "w", **profile) as dst:
            for b in range(1, src.count + 1):
                reproject(
                    source=rasterio.band(src, b), destination=rasterio.band(dst, b),
                    src_transform=src.transform, src_crs=src.crs,
                    dst_transform=transform, dst_crs=dst_crs,
                    resampling=resampling, src_nodata=src_nodata, dst_nodata=nodata,
                    num_threads=WARP_THREADS,
                )
    return dst_path


def process_scene_resolution(safe: Path, res: str, dst_crs, dem_bounds) -> S2SceneQC:
    product = safe.name.replace(".SAFE", "")
    tile = tile_from_name(product)
    sensing_date = sensing_date_from_name(product)
    scene_out = SCENE_DIR / res / f"{product}_{res}_boa_sclmasked_demcrs_clip.tif"

    if scene_out.exists() and scene_out.stat().st_size > 1024 * 1024:
        with rasterio.open(scene_out) as ds:
            arr = ds.read()
            valid_all = np.all(arr != NODATA_FLOAT, axis=0)
            valid_any = np.any(arr != NODATA_FLOAT, axis=0)
            return S2SceneQC(product, tile, sensing_date, res, float(np.mean(valid_all)),
                             float(1 - np.mean(valid_any)), 0, 0, 0, 0,
                             crs_equal(ds.crs, dst_crs), str(scene_out), "SKIP_EXISTS")

    scl_src = find_scl(safe)
    if scl_src is None:
        raise RuntimeError("未找到 Sentinel-2 L2A SCL 20m 文件")

    quant, offsets = read_l2a_radiometry(safe)

    tmp_dir = WORK_DIR / "tmp_warp" / product / res
    tmp_dir.mkdir(parents=True, exist_ok=True)

    scl_warp = tmp_dir / f"{product}_SCL_{res}_demcrs_clip.tif"
    warp_to_dem_crs_clip(scl_src, scl_warp, dst_crs, dem_bounds, RES_METERS[res], Resampling.nearest, src_nodata=0, dst_nodata=0)

    with rasterio.open(scl_warp) as scl_ds:
        scl = scl_ds.read(1)
        bad = scl_bad_mask(scl)
        shadow_ratio = float(np.mean(scl == 3))
        cloud_ratio = float(np.mean(np.isin(scl, [8, 9])))
        cirrus_ratio = float(np.mean(scl == 10))
        snow_ratio = float(np.mean(scl == 11))

    arrays: List[np.ndarray] = []
    band_names: List[str] = []
    out_profile = None

    for band in BANDS_BY_RES[res]:
        jp2 = find_band_jp2(safe, band, res)
        if jp2 is None:
            print(f"  [WARN] Missing band {band} {res}: {safe.name}")
            continue
        warped = tmp_dir / f"{product}_{band}_{res}_demcrs_clip.tif"
        warp_to_dem_crs_clip(jp2, warped, dst_crs, dem_bounds, RES_METERS[res], Resampling.bilinear, src_nodata=0, dst_nodata=0)
        with rasterio.open(warped) as ds:
            raw = ds.read(1)
            # DN == 0 is NODATA. Convert valid DN to BOA surface reflectance:
            #   reflectance = (DN + BOA_ADD_OFFSET) / QUANTIFICATION_VALUE
            nodata_mask = (raw == 0)
            off = offsets.get(band, DEFAULT_BOA_ADD_OFFSET)
            refl = (raw.astype("float32") + np.float32(off)) / np.float32(quant)
            refl[nodata_mask] = NODATA_FLOAT
            refl[bad] = NODATA_FLOAT
            # Physically valid reflectance is ~[0, 1.x]; clamp tiny negatives from dark pixels to 0.
            neg = (refl != NODATA_FLOAT) & (refl < 0)
            refl[neg] = 0.0
            arrays.append(refl)
            band_names.append(band)
            out_profile = ds.profile.copy()

    if not arrays or out_profile is None:
        raise RuntimeError(f"{product} {res}: 未找到有效波段")

    stack = np.stack(arrays).astype("float32")
    out_profile.update(driver="GTiff", count=len(arrays), dtype="float32", nodata=NODATA_FLOAT,
                       compress="deflate", predictor=2, tiled=True, blockxsize=256, blockysize=256, BIGTIFF="YES")
    scene_out.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(scene_out, "w", **out_profile) as dst:
        dst.write(stack)
        for idx, nm in enumerate(band_names, 1):
            dst.set_band_description(idx, nm)

    valid_all = np.all(stack != NODATA_FLOAT, axis=0)
    valid_any = np.any(stack != NODATA_FLOAT, axis=0)
    return S2SceneQC(product, tile, sensing_date, res, float(np.mean(valid_all)),
                     float(1.0 - np.mean(valid_any)), shadow_ratio, cloud_ratio, cirrus_ratio, snow_ratio,
                     crs_equal(out_profile["crs"], dst_crs), str(scene_out), "OK")

# =============================================================================
# 8. MEDIAN MOSAIC (windowed, nodata-aware)
# =============================================================================
def median_mosaic(res: str, scene_files: List[Path], dst_crs) -> S2MosaicQC:
    out = MOSAIC_DIR / f"s2_dry_median_{res}_demcrs_clip.tif"
    if not scene_files:
        return S2MosaicQC(res, ",".join(BANDS_BY_RES[res]), "", False, 0, 0, 0, 0, 0, "FAILED", "No scene files")

    datasets = [rasterio.open(p) for p in scene_files]
    try:
        first = datasets[0]
        same_grid = all(
            ds.width == first.width and ds.height == first.height and ds.transform == first.transform
            and crs_equal(ds.crs, first.crs) and ds.count == first.count
            for ds in datasets
        )
        if not same_grid:
            raise RuntimeError("DEM CRS/extent clip 后场景网格不一致，请检查 DEM 与 resolution 设置")

        print(f"[S2-MOSAIC] {res}: {len(datasets)} scenes -> windowed median")
        profile = first.profile.copy()
        bands = first.count
        profile.update(compress="deflate", predictor=2, tiled=True, blockxsize=256, blockysize=256,
                       BIGTIFF="YES", nodata=NODATA_FLOAT, dtype="float32")
        out.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(out, "w", **profile) as dst:
            for _, window in dst.block_windows(1):
                for b in range(1, bands + 1):
                    stack = np.stack([ds.read(b, window=window).astype("float32") for ds in datasets], axis=0)
                    stack[stack == NODATA_FLOAT] = np.nan
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", category=RuntimeWarning)
                        med = np.nanmedian(stack, axis=0)
                    med = np.where(np.isfinite(med), med, NODATA_FLOAT).astype("float32")
                    dst.write(med, b, window=window)
            for i in range(1, bands + 1):
                desc = first.descriptions[i - 1]
                if desc:
                    dst.set_band_description(i, desc)

        with rasterio.open(out) as ds:
            arr = ds.read()
            valid_all = np.all(arr != NODATA_FLOAT, axis=0)
            valid_any = np.any(arr != NODATA_FLOAT, axis=0)
            descs = ",".join([d or "" for d in ds.descriptions])
            return S2MosaicQC(res, descs, str(out), crs_equal(ds.crs, dst_crs), ds.width, ds.height,
                              float(np.mean(valid_all)), float(np.mean(valid_any)), len(datasets), "OK")
    except Exception as exc:
        return S2MosaicQC(res, ",".join(BANDS_BY_RES[res]), str(out), False, 0, 0, 0, 0, len(scene_files), "FAILED", str(exc))
    finally:
        for ds in datasets:
            ds.close()

# =============================================================================
# 9. QUICKLOOK COMPOSITES (S2 analogue of the S1 RGB visual)
# =============================================================================
def _stretch_uint8(band: np.ndarray, valid: np.ndarray, p_low=2.0, p_high=98.0) -> np.ndarray:
    out = np.zeros(band.shape, dtype="uint8")
    vals = band[valid]
    if vals.size == 0:
        return out
    lo, hi = np.nanpercentile(vals, [p_low, p_high])
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return out
    scaled = np.clip((band - lo) / (hi - lo), 0, 1) * 255.0
    out[valid] = scaled[valid].astype("uint8")
    return out


def _read_band_from_mosaic(path: Path, band_name: str):
    with rasterio.open(path) as ds:
        names = [d for d in ds.descriptions]
        if band_name not in names:
            return None, None
        idx = names.index(band_name) + 1
        return ds.read(idx).astype("float32"), ds.profile.copy()


def make_quicklooks(mosaic_paths: Dict[str, str]) -> List[str]:
    """True-colour (B04/B03/B02, 10 m) and alteration false-colour (B12/B11/B04, 20 m)."""
    made: List[str] = []
    combos = [
        ("s2_quicklook_truecolor_B432.tif", [("10m", "B04"), ("10m", "B03"), ("10m", "B02")]),
        ("s2_quicklook_alteration_B12_11_4.tif", [("20m", "B12"), ("20m", "B11"), ("20m", "B04")]),
    ]
    for out_name, triplet in combos:
        # B04 lives in 10m; for the alteration combo we need B04 resampled to 20m grid.
        chans = []
        ref_profile = None
        ok = True
        for res, band in triplet:
            src = mosaic_paths.get(res)
            if not src or not Path(src).exists():
                ok = False; break
            arr, prof = _read_band_from_mosaic(Path(src), band)
            if arr is None:
                # B04 not in 20m mosaic -> pull from 10m and downsample by block-mean to 20m.
                if band == "B04" and mosaic_paths.get("10m"):
                    a10, _ = _read_band_from_mosaic(Path(mosaic_paths["10m"]), "B04")
                    if a10 is None:
                        ok = False; break
                    a10 = np.where(a10 == NODATA_FLOAT, np.nan, a10)
                    h, w = a10.shape
                    a20 = a10[: h // 2 * 2, : w // 2 * 2].reshape(h // 2, 2, w // 2, 2)
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", category=RuntimeWarning)
                        arr = np.nanmean(a20, axis=(1, 3)).astype("float32")
                    arr = np.where(np.isfinite(arr), arr, NODATA_FLOAT)
                    if ref_profile is not None:
                        arr = arr[: ref_profile["height"], : ref_profile["width"]]
                else:
                    ok = False; break
            if ref_profile is None and prof is not None:
                ref_profile = prof
            chans.append(arr)
        if not ok or ref_profile is None or len(chans) != 3:
            print(f"[S2-QL] skip {out_name} (missing inputs)")
            continue
        shp = chans[0].shape
        chans = [c[: shp[0], : shp[1]] for c in chans]
        valid = np.all([c != NODATA_FLOAT for c in chans], axis=0) & np.all([np.isfinite(c) for c in chans], axis=0)
        rgb = [_stretch_uint8(c, valid) for c in chans]
        out_path = MOSAIC_DIR / out_name
        prof = ref_profile.copy()
        prof.update(count=3, dtype="uint8", nodata=0, photometric="RGB", compress="deflate",
                    predictor=1, tiled=True, blockxsize=256, blockysize=256, BIGTIFF="YES")
        with rasterio.open(out_path, "w", **prof) as dst:
            for i, c in enumerate(rgb, 1):
                dst.write(c, i)
        print(f"[S2-QL] wrote {out_path.name}")
        made.append(str(out_path))
    return made

# =============================================================================
# 10. ORCHESTRATION
# =============================================================================
def process_sentinel2(scene_zip_paths: Optional[List[Path]] = None) -> Tuple[List[S2SceneQC], List[S2MosaicQC]]:
    dst_crs, dem_bounds = get_dem_profile()

    # Use exactly the scenes downloaded this run; fall back to a RAW_DIR glob if run standalone.
    if scene_zip_paths:
        zips: List[Path] = []
        for p in scene_zip_paths:
            p = Path(p)
            if not p.exists():
                print(f"[S2] WARN selected product missing on disk, skipped: {p.name}")
                continue
            ok, reason = validate_s2_l2a_zip(p)
            if not ok:
                print(f"[S2] WARN selected product invalid ({reason}), skipped: {p.name}")
                continue
            zips.append(p)
        print(f"[S2] Processing the {len(zips)} product(s) selected/downloaded this run.")
    else:
        zips = sorted(RAW_DIR.glob("S2*.zip"))
        print(f"[S2] No explicit list -> RAW_DIR glob: {len(zips)} ZIPs.")

    safes = sorted(RAW_DIR.glob("S2*.SAFE")) if not scene_zip_paths else []
    if not zips and not safes:
        raise RuntimeError(f"未找到可处理的 Sentinel-2 ZIP/SAFE: {RAW_DIR}")

    scene_records: List[S2SceneQC] = []

    for zp in zips:
        try:
            safe = unzip_product(zp)
            for res in BANDS_BY_RES:
                print(f"[S2-PROCESS] {safe.name} | {res}")
                scene_records.append(process_scene_resolution(safe, res, dst_crs, dem_bounds))
            if DELETE_UNZIPPED_SAFE_AFTER_PROCESS:
                parent = safe.parent
                if parent.exists() and parent.is_dir() and parent != WORK_DIR:
                    shutil.rmtree(parent, ignore_errors=True)
        except Exception as exc:
            product = zp.stem
            for res in BANDS_BY_RES:
                scene_records.append(S2SceneQC(product, tile_from_name(product), sensing_date_from_name(product),
                                               res, 0, 1, 0, 0, 0, 0, False, "", "FAILED", str(exc)))

    for safe in safes:
        try:
            for res in BANDS_BY_RES:
                print(f"[S2-PROCESS] {safe.name} | {res}")
                scene_records.append(process_scene_resolution(safe, res, dst_crs, dem_bounds))
        except Exception as exc:
            product = safe.name.replace(".SAFE", "")
            for res in BANDS_BY_RES:
                scene_records.append(S2SceneQC(product, tile_from_name(product), sensing_date_from_name(product),
                                               res, 0, 1, 0, 0, 0, 0, False, "", "FAILED", str(exc)))

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    qc_csv = QC_DIR / f"sentinel2_scene_qc_{ts}.csv"
    with open(qc_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(S2SceneQC.__annotations__.keys()))
        writer.writeheader()
        for r in scene_records:
            writer.writerow(asdict(r))
    print("[S2] Scene QC saved:", qc_csv)

    mosaic_records: List[S2MosaicQC] = []
    mosaic_paths: Dict[str, str] = {}
    for res in BANDS_BY_RES:
        files = [Path(r.output_path) for r in scene_records
                 if r.status in ("OK", "SKIP_EXISTS") and r.resolution_group == res and r.output_path]
        rec = median_mosaic(res, files, dst_crs)
        mosaic_records.append(rec)
        if rec.status == "OK":
            mosaic_paths[res] = rec.output_path
        print(f"[S2] Mosaic {res}: {rec.status} | valid_all={rec.valid_ratio_all_bands:.2%} | {rec.output_path}")

    mosaic_csv = QC_DIR / f"sentinel2_mosaic_qc_{ts}.csv"
    with open(mosaic_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(S2MosaicQC.__annotations__.keys()))
        writer.writeheader()
        for r in mosaic_records:
            writer.writerow(asdict(r))
    print("[S2] Mosaic QC saved:", mosaic_csv)

    if MAKE_QUICKLOOK and mosaic_paths:
        try:
            ql = make_quicklooks(mosaic_paths)
            if ql:
                print("[S2] QuickLook composites (open in QGIS):")
                for p in ql:
                    print("   ", p)
        except Exception as exc:
            print(f"[S2] WARN QuickLook generation failed: {exc}")

    return scene_records, mosaic_records

# =============================================================================
# 11. MAIN
# =============================================================================
def main() -> None:
    ensure_dirs()
    print("=" * 90)
    print("Sentinel-2 L2A dry-season download + SCL cloud mask + BOA reflectance + DEM CRS clip + median mosaic + QC")
    print(f"Project:   {PROJECT_ROOT}")
    print(f"DEM:       {DEM_PATH}")
    print(f"Raw:       {RAW_DIR}")
    print(f"Processed: {PROC_DIR}")
    print(f"Quicklook: {MAKE_QUICKLOOK} | warp threads: {WARP_THREADS}")
    print("=" * 90)

    selected_paths: List[Path] = []
    if DOWNLOAD_ENABLED:
        download_records = download_sentinel2()
        selected_paths = [Path(r.local_path) for r in download_records
                          if r.status in ("DOWNLOADED", "SKIP_EXISTS") and r.local_path]
        ok = len(selected_paths)
        print(f"[S2] Download usable products this run: {ok}/{len(download_records)}")
    else:
        print("[S2] DOWNLOAD_ENABLED=False, skip download")

    if PROCESS_ENABLED:
        process_sentinel2(selected_paths if selected_paths else None)
    else:
        print("[S2] PROCESS_ENABLED=False, skip processing")

    print("=" * 90)
    print("DONE")
    print(f"  Raw ZIP:      {RAW_DIR}")
    print(f"  Scene stack:  {SCENE_DIR}")
    print(f"  Mosaics:      {MOSAIC_DIR}")
    print(f"  QC reports:   {QC_DIR}")
    print("=" * 90)


if __name__ == "__main__":
    main()