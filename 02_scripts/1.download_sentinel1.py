# -*- coding: utf-8 -*-
"""
01_sentinel1_download_preprocess_qc.py  (FIXED v4 - controlled SNAP runtime)
Sentinel-1 GRD IW VV+VH dry-season download + SNAP preprocessing + orbit-separated
median composite + DEM clipping + QC.

Fixes applied vs. previous version
-----------------------------------
1.  CDSE access token now auto-refreshes (token lives only ~10 min). A CDSEAuth
    manager stores the refresh_token, refreshes before expiry, and re-authenticates
    on 401/403. The token is fetched fresh before every download attempt.
2.  Download now follows HTTP redirects MANUALLY and re-sends the Authorization
    header on every hop. Python `requests` strips the auth header on cross-host
    redirects by default, which broke CDSE downloads (CDSE redirects to a storage
    node that still needs the Bearer token; curl uses --location-trusted for this).
3.  Scene footprint falls back to the `Footprint` WKT when `GeoFootprint` is
    missing, and scenes with no parsable geometry are KEPT (the OData spatial
    Intersects filter already guarantees overlap) instead of being silently
    dropped by the AOI-ratio filter.
4.  Orbit mosaic is now a real per-pixel MEDIAN composite (aligns every scene to
    the DEM grid, then nanmedian across scenes) instead of "last scene wins".
    This actually uses the multi-date redundancy and suppresses speckle/seams.
5.  External-DEM nodata for SNAP Terrain-Correction is read from the DEM itself
    instead of being hard-coded to 0.0.
6.  Output CRS is a configurable PROJECTED CRS (TARGET_CRS, default EPSG:32629 =
    UTM 29N for Sierra Leone; set None to auto-detect UTM from the AOI). The project
    DEM may stay geographic (EPSG:4326): SNAP accepts a geographic external DEM, and
    the output projection / clip extent are handled in UTM. PIXEL_SPACING_M is therefore
    always interpreted in metres.
7.  CRS equality is compared via rasterio CRS objects / EPSG codes, not fragile
    string comparison. SNAP mapProjection is passed an EPSG:xxxx code when possible.
8.  Optional 2FA: set CDSE_TOTP if your account has two-factor auth enabled.
9.  Output filenames are cleaned (the CDSE Name ends in .SAFE -> *.zip, not *.SAFE.zip).
10. Downloads resume from a partial .part file via HTTP Range when supported.
11. dB conversion is done block-by-block to avoid loading whole rasters in memory.
12. SNAP Read is pointed at the original .zip (S1TBX does not recognise an extracted
    .SAFE directory -> empty product). Terrain-Correction is given explicit
    <sourceBands>Sigma0_VV,Sigma0_VH</sourceBands> and <saveSelectedSourceBand>true</saveSelectedSourceBand>: in the eu.esa.sar (SNAP 11) build the
    geocoding operator does not auto-select bands in gpt/graph mode and otherwise fails
    with "Please select output band for terrain corrected image" even though the two
    Sigma0 bands are present. Upstream operators use no band/pol lists; the redundant
    Remove-GRD-Border-Noise node is dropped. Chain verified stage-by-stage with
    diag_snap_bands.py (Read->Calibration->Speckle all yield Sigma0_VV/VH).
13. find_zip_products() de-duplicates legacy "*.SAFE.zip" files (from the old script
    naming) against clean "*.zip", so each acquisition is processed only once.
14. Existing ZIP products are now validated before SKIP_EXISTS. A ZIP is accepted only
    when manifest.safe, measurement VV/VH TIFFs, annotation XMLs, and calibration XMLs
    are present. Corrupt / partial / wrong CDSE assets are deleted and re-downloaded.
15. Calibration, Speckle-Filter, and Terrain-Correction now use explicit VV/VH band
    selection to avoid SNAP graph-mode auto-selection failures.

Project root expected:
    D:\\mineral exploration

Main outputs:
    01_data/raw/sentinel1/*.zip
    01_data/processed/sentinel1/ascending/s1_ascending_vv_vh_db_10m_dem_crs_clip.tif
    01_data/processed/sentinel1/descending/s1_descending_vv_vh_db_10m_dem_crs_clip.tif
    04_reports/01_download_logs/sentinel1_inventory_*.csv
    04_reports/sentinel_qc/sentinel1_scene_qc_*.csv
    04_reports/sentinel_qc/sentinel1_mosaic_qc_*.json

Requirements:
    pip install requests geopandas shapely rasterio numpy
    ESA SNAP installed, and gpt available in PATH, or set SNAP_GPT env var.
    GDAL CLI available: gdalbuildvrt, gdalwarp.

Credentials:
    set CDSE_USERNAME and CDSE_PASSWORD environment variables (optionally CDSE_TOTP).
"""

from __future__ import annotations

# =============================================================================
# Windows / Conda geospatial environment bootstrap
# Must run before importing rasterio / geopandas / pyproj.
# =============================================================================
import os
from pathlib import Path

PROJECT_ROOT_DEFAULT = Path(r"D:\mineral exploration")
CONDA_ENV_DEFAULT = Path(r"C:\ProgramData\miniconda3\envs\sierraleone")
PROJ_DIR_DEFAULT = CONDA_ENV_DEFAULT / "Library" / "share" / "proj"
GDAL_DIR_DEFAULT = CONDA_ENV_DEFAULT / "Library" / "share" / "gdal"

if PROJ_DIR_DEFAULT.exists():
    os.environ.setdefault("PROJ_DATA", str(PROJ_DIR_DEFAULT))
    os.environ.setdefault("PROJ_LIB", str(PROJ_DIR_DEFAULT))
if GDAL_DIR_DEFAULT.exists():
    os.environ.setdefault("GDAL_DATA", str(GDAL_DIR_DEFAULT))


# Load project .env so CDSE_USERNAME / CDSE_PASSWORD / CDSE_TOTP / SNAP_GPT can be stored there.
def _load_env_file(env_path: Path) -> None:
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and v and k not in os.environ:
            os.environ[k] = v


_load_env_file(PROJECT_ROOT_DEFAULT / ".env")

try:
    import pyproj
    if PROJ_DIR_DEFAULT.exists():
        pyproj.datadir.set_data_dir(str(PROJ_DIR_DEFAULT))
except Exception as _exc:
    print(f"[WARN] pyproj data dir bootstrap failed: {_exc}")

import csv
import json
import re
import shutil
import subprocess
import sys
import time
import warnings
import zipfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass, asdict
from datetime import datetime
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import requests
import rasterio
from rasterio.crs import CRS as RioCRS
from rasterio.warp import transform_bounds
from shapely.geometry import Polygon, shape
from shapely import wkt as shapely_wkt

try:
    import geopandas as gpd  # optional; AOI is read from DEM by default
except Exception:
    gpd = None

# =============================================================================
# User configuration
# =============================================================================
PROJECT_ROOT = PROJECT_ROOT_DEFAULT
AOI_GEOJSON = PROJECT_ROOT / "01_data" / "processed" / "dem" / "dem_boundary.geojson"
DEM_PATH = PROJECT_ROOT / "01_data" / "processed" / "dem" / "dem_clip.tif"

RAW_DIR = PROJECT_ROOT / "01_data" / "raw" / "sentinel1"
PROC_DIR = PROJECT_ROOT / "01_data" / "processed" / "sentinel1"
LOG_DIR = PROJECT_ROOT / "04_reports" / "01_download_logs"
QC_DIR = PROJECT_ROOT / "04_reports" / "sentinel_qc"
WORK_DIR = PROJECT_ROOT / "03_processing" / "sentinel1_snap_work"

CDSE_TOKEN_URL = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
CDSE_ODATA_URL = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
DOWNLOAD_URL = "https://download.dataspace.copernicus.eu/odata/v1/Products({product_id})/$value"

# Kenema dry season windows. Extend if more temporal redundancy is needed.
DRY_SEASONS = [
    ("2023-11-01", "2024-05-31"),
    ("2024-11-01", "2025-05-31"),
    ("2025-11-01", "2026-05-29"),
]

# Product / coverage filters.
MAX_PRODUCTS_PER_SEASON = 160
MIN_SCENE_AOI_INTERSECTION_RATIO = 0.50   # scene must cover at least 50% of DEM bbox; final mosaic QC checks full coverage.
TARGET_ORBITS = {"ASCENDING", "DESCENDING"}  # both are useful; process separately.
MAX_PRODUCTS_PER_ORBIT_PER_SEASON = int(os.getenv("S1_MAX_PER_ORBIT_SEASON", "3"))  # default 3 scenes/season/orbit; was 12 and too slow for SNAP TC.

# Download settings.
DOWNLOAD_TIMEOUT = 180
CHUNK_SIZE = 1024 * 1024 * 8
RETRY = 4
MAX_REDIRECTS = 10
TOKEN_SAFETY_MARGIN_S = 60   # refresh this many seconds before nominal expiry.

# SNAP / preprocessing settings.
SNAP_GPT = os.getenv("SNAP_GPT", r"C:\Program Files\esa-snap\bin\gpt.exe" if Path(r"C:\Program Files\esa-snap\bin\gpt.exe").exists() else "gpt")
# High-end workstation (AMD EPYC 9654 / 768 GB RAM): use SNAP at full throttle.
# -q = compute threads (SNAP scales well up to ~physical cores for Terrain-Correction).
# -c = JAI tile cache; -J-Xmx / -J-Xms = JVM heap passed straight to gpt's launcher,
#      so we do NOT need to hand-edit gpt.vmoptions. Keep tile cache < Xmx.
GPT_PARALLELISM = os.getenv("SNAP_GPT_PARALLELISM", "48")   # was "4"; bump way up.
SNAP_TILE_CACHE = os.getenv("SNAP_TILE_CACHE", "96G")        # JAI tile cache size.
SNAP_JVM_XMX = os.getenv("SNAP_JVM_XMX", "256G")            # max JVM heap.
SNAP_JVM_XMS = os.getenv("SNAP_JVM_XMS", "32G")             # initial JVM heap (avoids early GC churn).
PIXEL_SPACING_M = 10.0       # retain Sentinel-1 nominal high-resolution spacing.
# With this hardware there is no reason to subsample: process EVERY downloaded scene.
# 0 = no cap. (The old default 9 + np.linspace picked an arbitrary subset of whatever
# ZIPs were on disk, which is why the processed scenes never matched the download list.)
MAX_SCENES_TO_PROCESS = int(os.getenv("S1_MAX_SCENES_TO_PROCESS", "0"))
SNAP_CMD_TIMEOUT_S = int(os.getenv("SNAP_CMD_TIMEOUT_S", "7200"))  # hard stop per SNAP command; 2h default.
KEEP_PRE_TC_INTERMEDIATE = os.getenv("S1_KEEP_PRE_TC", "1") == "1"  # reuse calibrated DIMAP on reruns.

# Skip scenes that are too recent to have a PRECISE orbit (POEORB) yet. POEORB is
# published ~3 weeks after acquisition; before that SNAP's "Sentinel Precise (Auto
# Download)" either stalls on step.esa.int or falls back, which is the main source of
# the apparent freeze on the newest scenes. For a dry-season backscatter composite the
# exact recent date is irrelevant, so excluding fresh scenes is both safe and correct.
MIN_SCENE_AGE_DAYS = int(os.getenv("S1_MIN_SCENE_AGE_DAYS", "25"))

# Output (target) projected CRS for ALL Sentinel-1 outputs. Must be projected (metres),
# because PIXEL_SPACING_M is in metres. The project DEM (dem_clip.tif) may stay in its
# native CRS (e.g. EPSG:4326); SNAP accepts a geographic external DEM and the OUTPUT
# projection is controlled here independently.
#   Kenema / Sierra Leone -> EPSG:32629 (WGS84 / UTM zone 29N).
# Set to None to auto-detect the UTM zone from the AOI centre.
TARGET_CRS: Optional[str] = "EPSG:32629"

SPECKLE_FILTER = True
DELETE_LINEAR_INTERMEDIATE = True
DELETE_ALIGNED_INTERMEDIATE = True  # delete per-scene grid-aligned tifs after median composite.
NODATA = -9999.0

# -----------------------------------------------------------------------------
# SAR mineral-interpretation products (derived from the final median mosaic).
# SAR does not measure mineral chemistry (that is EMIT/ASTER's job); it measures
# surface roughness, structure and moisture. These derived layers are what make the
# SAR mosaic usable for exploration: VH/VV ratio + GLCM texture separate rough
# pegmatite/gossan outcrops from smooth granite, the gradient layer enhances
# fault/fracture lineaments (Ta-Nb structural control), and the RGB composite is a
# ready-to-interpret image for QGIS. They also feed the report's Section 6 SAR
# features and the Section 8 deep-learning feature stack.
DERIVE_SAR_PRODUCTS = os.getenv("S1_DERIVE_PRODUCTS", "1") == "1"
GLCM_LEVELS = int(os.getenv("S1_GLCM_LEVELS", "16"))   # quantisation levels for GLCM.
GLCM_WINDOW = int(os.getenv("S1_GLCM_WINDOW", "9"))    # GLCM moving-window size (odd).

# =============================================================================
# Dataclasses
# =============================================================================
@dataclass
class ProductRecord:
    mission: str
    product_id: str
    name: str
    sensing_start: str
    orbit_direction: str
    relative_orbit: str
    polarisation: str
    product_type: str
    sensor_mode: str
    size_gb: float
    intersection_ratio: float
    local_path: str
    download_status: str
    error: str = ""


@dataclass
class SceneQC:
    product: str
    orbit_direction: str
    relative_orbit: str
    vv_db_min: float
    vv_db_max: float
    vv_db_mean: float
    vh_db_min: float
    vh_db_max: float
    vh_db_mean: float
    valid_ratio: float
    crs_match_dem: bool
    resolution_x: float
    resolution_y: float
    output_path: str
    process_status: str
    error: str = ""

# =============================================================================
# Utilities
# =============================================================================
def ensure_dirs() -> None:
    for p in [RAW_DIR, PROC_DIR, LOG_DIR, QC_DIR, WORK_DIR]:
        p.mkdir(parents=True, exist_ok=True)


def require_tools() -> None:
    missing = []
    if shutil.which(SNAP_GPT) is None and not Path(SNAP_GPT).exists():
        missing.append(f"SNAP gpt ({SNAP_GPT})")
    for tool in ["gdalbuildvrt", "gdalwarp"]:
        if shutil.which(tool) is None:
            missing.append(tool)
    if missing:
        raise RuntimeError("缺少外部工具: " + ", ".join(missing) + "。请安装 SNAP/GDAL 或配置 PATH/SNAP_GPT。")


def run_cmd(cmd: List[str], cwd: Optional[Path] = None, timeout_s: Optional[int] = None) -> None:
    """Run one external command synchronously.

    Important for SNAP: do NOT launch the next scene until this command exits.
    Output is streamed to the console so long Terrain-Correction steps do not look frozen.
    A timeout prevents one hung gpt/java process from blocking the whole workflow forever.
    """
    timeout_s = SNAP_CMD_TIMEOUT_S if timeout_s is None else timeout_s
    cmd_txt = " ".join(map(str, cmd))
    start = time.time()
    print("[CMD-START]", datetime.now().strftime("%Y-%m-%d %H:%M:%S"), cmd_txt, flush=True)
    try:
        p = subprocess.Popen(
            cmd,
            cwd=str(cwd) if cwd else None,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=1,
        )
        assert p.stdout is not None
        last_print = time.time()
        for line in p.stdout:
            # SNAP Terrain-Correction prints a "...10%...20%..." progress bar that does NOT
            # contain any of the old keywords, so the previous filter hid all progress and a
            # perfectly healthy (just slow) TC looked frozen for up to 5 minutes. Now we also
            # surface progress markers and drop the heartbeat to 30 s.
            s = line.rstrip()
            if s and ("Error" in s or "WARNING" in s or "Exception" in s or "Executing" in s
                      or "Writing" in s or "Terrain" in s or "%" in s or "done" in s.lower()):
                print(s, flush=True)
            now = time.time()
            if now - last_print >= 30:
                print(f"[CMD-RUNNING] elapsed={(now-start)/60:.1f} min: {Path(str(cmd[0])).name}", flush=True)
                last_print = now
        rc = p.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        try:
            p.kill()  # type: ignore[name-defined]
        except Exception:
            pass
        raise RuntimeError(f"Command timeout after {timeout_s}s: {cmd_txt}")
    elapsed = time.time() - start
    print(f"[CMD-END] rc={rc} elapsed={elapsed/60:.1f} min", flush=True)
    if rc != 0:
        raise RuntimeError(f"Command failed rc={rc}: {cmd_txt}")


def snap_gpt_cmd(graph_path: Path) -> List[str]:
    """Build a gpt invocation that uses the full machine.

    -q  compute parallelism (threads)
    -c  JAI tile cache size
    -J  passes a JVM option straight through to gpt's launcher, so we can raise the
        heap (-Xmx/-Xms) WITHOUT editing gpt.vmoptions. Large heap + large tile cache
        is what stops the GC churn that can also masquerade as a "hang".
    """
    return [
        SNAP_GPT, str(graph_path),
        "-q", str(GPT_PARALLELISM),
        "-c", str(SNAP_TILE_CACHE),
        f"-J-Xmx{SNAP_JVM_XMX}",
        f"-J-Xms{SNAP_JVM_XMS}",
    ]


def safe_float(value, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return default


def crs_equal(a, b) -> bool:
    """Robust CRS comparison via rasterio CRS objects (handles WKT vs EPSG vs PROJ)."""
    try:
        return RioCRS.from_user_input(a) == RioCRS.from_user_input(b)
    except Exception:
        return False

# =============================================================================
# AOI / DEM
# =============================================================================
def load_aoi_wkt() -> Tuple[str, object, float]:
    """
    Build the CDSE AOI from DEM bounds, transformed to EPSG:4326.
    More robust than reading dem_boundary.geojson with GeoPandas on Windows,
    because GeoPandas/pyogrio may fail when PROJ is not initialized early enough.
    """
    if not DEM_PATH.exists():
        raise RuntimeError(f"找不到 DEM: {DEM_PATH}")
    with rasterio.open(DEM_PATH) as ds:
        if ds.crs is None:
            raise RuntimeError(f"DEM 没有 CRS: {DEM_PATH}")
        left, bottom, right, top = transform_bounds(ds.crs, "EPSG:4326", *ds.bounds, densify_pts=21)
    poly = Polygon([(left, bottom), (right, bottom), (right, top), (left, top), (left, bottom)])
    print(f"[S1] AOI derived from DEM bounds in EPSG:4326: {left:.6f}, {bottom:.6f}, {right:.6f}, {top:.6f}")
    return poly.wkt, poly, poly.area


def dem_info_raw() -> Tuple[str, object, Optional[float]]:
    """Return (dem_crs_string, dem_bounds, dem_nodata) in the DEM's NATIVE CRS. No assertion."""
    if not DEM_PATH.exists():
        raise RuntimeError(f"找不到 DEM: {DEM_PATH}")
    with rasterio.open(DEM_PATH) as ds:
        if ds.crs is None:
            raise RuntimeError(f"DEM 没有 CRS: {DEM_PATH}")
        return ds.crs.to_string(), ds.bounds, ds.nodata


def _auto_utm_epsg(lon: float, lat: float) -> int:
    zone = int((lon + 180.0) / 6.0) + 1
    return (32600 if lat >= 0 else 32700) + zone


def resolve_target_crs() -> str:
    """Return the projected output CRS. Uses TARGET_CRS if set, else auto-detects UTM from AOI centre."""
    if TARGET_CRS:
        crs = RioCRS.from_user_input(TARGET_CRS)
        if not crs.is_projected:
            raise RuntimeError(f"TARGET_CRS 必须是投影坐标系(米)，当前={TARGET_CRS}")
        return f"EPSG:{crs.to_epsg()}" if crs.to_epsg() else TARGET_CRS
    # Auto-detect from DEM bounds centre in lon/lat.
    dem_crs, dem_bounds, _ = dem_info_raw()
    left, bottom, right, top = transform_bounds(dem_crs, "EPSG:4326", *dem_bounds, densify_pts=21)
    epsg = _auto_utm_epsg((left + right) / 2.0, (bottom + top) / 2.0)
    print(f"[S1] Auto-detected target UTM CRS: EPSG:{epsg}")
    return f"EPSG:{epsg}"


def target_grid() -> Tuple[str, object, Optional[float]]:
    """
    Resolve the projected output CRS and the output extent (DEM bounds transformed into
    that CRS, snapped to the PIXEL_SPACING_M grid). The DEM stays in its native CRS and is
    used as SNAP's external DEM; only the OUTPUT is projected to target_crs.
    Returns (target_crs, target_bounds_BoundingBox, dem_nodata).
    """
    import math
    from rasterio.coords import BoundingBox

    dem_crs, dem_bounds, dem_nodata = dem_info_raw()
    target_crs = resolve_target_crs()
    if crs_equal(dem_crs, target_crs):
        left, bottom, right, top = dem_bounds.left, dem_bounds.bottom, dem_bounds.right, dem_bounds.top
    else:
        left, bottom, right, top = transform_bounds(dem_crs, target_crs, *dem_bounds, densify_pts=21)
    # Snap extent outward to a clean PIXEL_SPACING_M grid.
    left = math.floor(left / PIXEL_SPACING_M) * PIXEL_SPACING_M
    bottom = math.floor(bottom / PIXEL_SPACING_M) * PIXEL_SPACING_M
    right = math.ceil(right / PIXEL_SPACING_M) * PIXEL_SPACING_M
    top = math.ceil(top / PIXEL_SPACING_M) * PIXEL_SPACING_M
    bounds = BoundingBox(left, bottom, right, top)
    print(f"[S1] DEM native CRS: {dem_crs}")
    print(f"[S1] Target output CRS: {target_crs}")
    print(f"[S1] Target extent (UTM, snapped to {PIXEL_SPACING_M} m): "
          f"{left:.1f}, {bottom:.1f}, {right:.1f}, {top:.1f}")
    return target_crs, bounds, dem_nodata


def snap_map_projection(dem_crs: str) -> str:
    """Prefer an EPSG:xxxx code for SNAP Terrain-Correction mapProjection; fall back to WKT."""
    try:
        epsg = RioCRS.from_user_input(dem_crs).to_epsg()
        if epsg:
            return f"EPSG:{epsg}"
    except Exception:
        pass
    return dem_crs

# =============================================================================
# CDSE authentication (token refresh-aware)
# =============================================================================
class CDSEAuth:
    """Holds the CDSE OIDC tokens and refreshes them before the 10-minute expiry."""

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
        username = os.getenv("CDSE_USERNAME")
        password = os.getenv("CDSE_PASSWORD")
        if not username or not password:
            raise RuntimeError("请设置环境变量 CDSE_USERNAME 和 CDSE_PASSWORD")
        data = {
            "client_id": "cdse-public",
            "username": username,
            "password": password,
            "grant_type": "password",
        }
        totp = os.getenv("CDSE_TOTP")
        if totp:
            data["totp"] = totp  # required only if the account has 2FA enabled.
        r = requests.post(CDSE_TOKEN_URL, data=data, timeout=60)
        if r.status_code >= 400:
            raise RuntimeError(f"CDSE 登录失败 HTTP {r.status_code}: {r.text[:300]}")
        self._store(r.json())
        print("[AUTH] CDSE password login OK.")

    def _refresh(self) -> None:
        data = {
            "client_id": "cdse-public",
            "grant_type": "refresh_token",
            "refresh_token": self.refresh_token,
        }
        r = requests.post(CDSE_TOKEN_URL, data=data, timeout=60)
        if r.status_code >= 400:
            raise RuntimeError(f"refresh failed HTTP {r.status_code}")
        self._store(r.json())
        print("[AUTH] CDSE token refreshed.")

    def token(self) -> str:
        """Return a valid access token, refreshing / re-logging in as needed."""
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
        """Force the next token() call to refresh / re-authenticate (used on 401/403)."""
        self.access_expiry = 0.0

# =============================================================================
# CDSE query
# =============================================================================
def odata_query(filter_expr: str, top: int = 100) -> List[dict]:
    params = {
        "$filter": filter_expr,
        "$top": str(top),
        "$orderby": "ContentDate/Start desc",
        "$expand": "Attributes",
    }
    results: List[dict] = []
    url = CDSE_ODATA_URL
    while url and len(results) < top:
        r = requests.get(url, params=params if url == CDSE_ODATA_URL else None, timeout=90)
        r.raise_for_status()
        payload = r.json()
        results.extend(payload.get("value", []))
        url = payload.get("@odata.nextLink")
        params = None
    return results[:top]


def attr_value(item: dict, names: Iterable[str], default: str = "") -> str:
    keys = {n.lower() for n in names}
    for a in item.get("Attributes", []):
        if a.get("Name", "").lower() in keys:
            val = a.get("Value", default)
            return "" if val is None else str(val)
    return default


def item_geometry(item: dict):
    """Geometry from GeoFootprint (GeoJSON); fall back to Footprint WKT if missing."""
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
    """Return scene∩AOI / AOI_area, or -1.0 when geometry is unknown (keep, don't drop)."""
    geom = item_geometry(item)
    if geom is None or aoi_area <= 0:
        return -1.0
    try:
        return float(geom.intersection(aoi_geom).area / aoi_area)
    except Exception:
        return -1.0


def is_target_s1(item: dict) -> bool:
    name = item.get("Name", "")
    # S1A_IW_GRDH_1SDV_... = IW, GRD high resolution, dual-pol VV+VH.
    # Exclude *_COG products so SNAP gets the original SAFE ZIP, not a derived COG.
    if "_COG" in name:
        return False
    return ("_IW_GRDH_" in name) and ("_1SDV_" in name)


def _content_start(item: dict) -> str:
    return item.get("ContentDate", {}).get("Start", "") or ""


def _acquisition_key(item: dict) -> Tuple[str, str, str, str]:
    name = item.get("Name", "")
    m = re.search(r"_1SDV_(\d{8}T\d{6})_(\d{8}T\d{6})_", name)
    t0 = m.group(1) if m else _content_start(item)
    orbit_direction = attr_value(item, ["orbitDirection", "orbit direction"], "UNKNOWN").upper()
    relative_orbit = attr_value(item, ["relativeOrbitNumber", "relative orbit number"], "")
    return (t0, orbit_direction, relative_orbit, name[:3])


def _select_best_items(items: List[dict], aoi_geom, aoi_area: float) -> List[dict]:
    """Remove same-acquisition duplicates and cap redundancy per dry-season/orbit."""
    best_by_key: Dict[Tuple[str, str, str, str], dict] = {}
    for it in items:
        key = _acquisition_key(it)
        old = best_by_key.get(key)
        if old is None:
            best_by_key[key] = it
            continue
        if safe_float(it.get("ContentLength", 0)) > safe_float(old.get("ContentLength", 0)):
            best_by_key[key] = it
    dedup = list(best_by_key.values())

    groups: Dict[Tuple[str, str], List[dict]] = {}
    for it in dedup:
        start = _content_start(it)[:10]
        season_id = "UNKNOWN"
        for season_start, season_end in DRY_SEASONS:
            if season_start <= start <= season_end:
                season_id = f"{season_start}_{season_end}"
                break
        orbit = attr_value(it, ["orbitDirection", "orbit direction"], "UNKNOWN").upper()
        groups.setdefault((season_id, orbit), []).append(it)

    selected: List[dict] = []
    for (season, orbit), group in sorted(groups.items()):
        if orbit not in TARGET_ORBITS:
            continue
        # Sort by AOI coverage (unknown geometry -> 0 priority) then date, both descending.
        group = sorted(
            group,
            key=lambda x: (max(intersection_ratio(x, aoi_geom, aoi_area), 0.0), _content_start(x)),
            reverse=True,
        )
        # Drop scenes too recent to have a published PRECISE orbit (POEORB ~3 weeks lag).
        if MIN_SCENE_AGE_DAYS > 0:
            now = datetime.now()
            def _age_days(it: dict) -> float:
                s = _content_start(it)[:10]
                try:
                    return (now - datetime.strptime(s, "%Y-%m-%d")).days
                except Exception:
                    return 9999.0  # unpar. date -> assume old enough, keep.
            before = len(group)
            group = [it for it in group if _age_days(it) >= MIN_SCENE_AGE_DAYS]
            dropped = before - len(group)
            if dropped:
                print(f"  skip {season} {orbit}: {dropped} scene(s) younger than "
                      f"{MIN_SCENE_AGE_DAYS} d (no precise orbit yet)")
        keep = group[:MAX_PRODUCTS_PER_ORBIT_PER_SEASON]
        print(f"  select {season} {orbit}: {len(keep)}/{len(group)} scenes")
        selected.extend(keep)
    selected = sorted(selected, key=lambda x: (attr_value(x, ["orbitDirection"], ""), _content_start(x)), reverse=True)
    return selected


def search_s1(aoi_wkt: str, aoi_geom, aoi_area: float) -> List[dict]:
    all_items: List[dict] = []
    for start, end in DRY_SEASONS:
        filt = (
            "Collection/Name eq 'SENTINEL-1' "
            f"and ContentDate/Start ge {start}T00:00:00.000Z "
            f"and ContentDate/Start le {end}T23:59:59.000Z "
            f"and OData.CSC.Intersects(area=geography'SRID=4326;{aoi_wkt}')"
        )
        print(f"[S1-SEARCH] Dry season {start} -> {end}")
        items = odata_query(filt, top=MAX_PRODUCTS_PER_SEASON)
        print(f"  raw candidates: {len(items)}")
        kept = 0
        no_geom = 0
        for item in items:
            if not is_target_s1(item):
                continue
            ratio = intersection_ratio(item, aoi_geom, aoi_area)
            if ratio < 0:
                # Geometry unknown: the OData Intersects filter already guarantees overlap, keep it.
                no_geom += 1
            elif ratio < MIN_SCENE_AOI_INTERSECTION_RATIO:
                continue
            all_items.append(item)
            kept += 1
        msg = f"  IW_GRDH_1SDV non-COG candidates after AOI filter: {kept}"
        if no_geom:
            msg += f" ({no_geom} kept without footprint geometry)"
        print(msg)
    selected = _select_best_items(all_items, aoi_geom, aoi_area)
    orbit_counts: Dict[str, int] = {}
    for it in selected:
        orbit = attr_value(it, ["orbitDirection", "orbit direction"], "UNKNOWN").upper()
        orbit_counts[orbit] = orbit_counts.get(orbit, 0) + 1
    print(f"[S1] Selected scenes by orbit: {orbit_counts}")
    if orbit_counts.get("DESCENDING", 0) == 0:
        print("[WARN] 本次 CDSE 查询没有筛到 DESCENDING。脚本会继续处理 ASCENDING；若研究需要双轨道，请降低 AOI 覆盖阈值或扩大时间范围。")
    return selected

# =============================================================================
# CDSE download (manual redirect handling + token refresh + resume)
# =============================================================================
def _product_zip_name(name: str) -> str:
    base = name
    if base.endswith(".SAFE"):
        base = base[:-5]
    if not base.lower().endswith(".zip"):
        base += ".zip"
    return base


def _follow_redirects_get(session: requests.Session, url: str, token: str,
                          range_start: int = 0) -> requests.Response:
    """GET that follows redirects manually, re-sending the Bearer (and Range) header each hop."""
    headers = {"Authorization": f"Bearer {token}"}
    if range_start > 0:
        headers["Range"] = f"bytes={range_start}-"
    cur = url
    for _ in range(MAX_REDIRECTS):
        r = session.get(cur, headers=headers, stream=True, allow_redirects=False, timeout=DOWNLOAD_TIMEOUT)
        if r.status_code in (301, 302, 303, 307, 308):
            loc = r.headers.get("Location")
            r.close()
            if not loc:
                raise RuntimeError("redirect without Location header")
            cur = loc
            continue
        return r
    raise RuntimeError("too many redirects")



def validate_s1_grd_zip(zip_path: Path) -> Tuple[bool, str]:
    """Validate that an existing Sentinel-1 GRD SAFE ZIP is complete enough for SNAP Calibration.

    The previous script skipped any local ZIP larger than 1 MB. That is unsafe: interrupted
    downloads or wrong assets can still be readable enough for SNAP Read to expose Intensity
    bands, while missing annotation/calibration XMLs. In that case SNAP Calibration fails with:
        "Unable to find calibration element in original product metadata".
    """
    if not zip_path.exists():
        return False, "missing"
    if zip_path.stat().st_size < 100 * 1024 * 1024:
        return False, f"too small ({zip_path.stat().st_size / 1024**2:.1f} MB)"
    try:
        with zipfile.ZipFile(zip_path, "r") as z:
            bad = z.testzip()
            if bad:
                return False, f"zip CRC failed at {bad}"
            names = [n.replace("\\", "/") for n in z.namelist()]
    except Exception as exc:
        return False, f"zip open failed: {exc}"

    lower = [n.lower() for n in names]
    has_manifest = any(n.endswith("manifest.safe") for n in lower)
    cal_xmls = [n for n in lower if "/annotation/calibration/calibration-" in n and n.endswith(".xml")]
    ann_xmls = [n for n in lower if "/annotation/" in n and n.endswith(".xml")]
    meas_vv = [n for n in lower if "/measurement/" in n and "-vv-" in n and n.endswith((".tiff", ".tif"))]
    meas_vh = [n for n in lower if "/measurement/" in n and "-vh-" in n and n.endswith((".tiff", ".tif"))]
    cal_vv = [n for n in cal_xmls if "-vv-" in n]
    cal_vh = [n for n in cal_xmls if "-vh-" in n]

    missing = []
    if not has_manifest:
        missing.append("manifest.safe")
    if not ann_xmls:
        missing.append("annotation/*.xml")
    if not meas_vv:
        missing.append("measurement VV tiff")
    if not meas_vh:
        missing.append("measurement VH tiff")
    if not cal_vv:
        missing.append("calibration VV xml")
    if not cal_vh:
        missing.append("calibration VH xml")
    if missing:
        return False, "missing " + ", ".join(missing)
    return True, f"OK manifest=1 calibration={len(cal_xmls)} measurement_vv={len(meas_vv)} measurement_vh={len(meas_vh)}"


def delete_bad_local_product(out_path: Path) -> None:
    """Remove a bad existing ZIP and its partial download so the product can be re-downloaded."""
    for p in [out_path, out_path.with_suffix(out_path.suffix + ".part")]:
        try:
            if p.exists():
                print(f"  [ZIP-VALIDATE] deleting invalid local file: {p}")
                p.unlink()
        except Exception as exc:
            print(f"  [ZIP-VALIDATE] failed to delete {p}: {exc}")

def download_product(auth: CDSEAuth, product_id: str, out_path: Path) -> Tuple[str, str]:
    if out_path.exists():
        ok, reason = validate_s1_grd_zip(out_path)
        if ok:
            print(f"  [ZIP-VALIDATE] existing ZIP OK: {reason}")
            return "SKIP_EXISTS", ""
        print(f"  [ZIP-VALIDATE] existing ZIP invalid -> re-download: {reason}")
        delete_bad_local_product(out_path)
    url = DOWNLOAD_URL.format(product_id=product_id)
    tmp = out_path.with_suffix(out_path.suffix + ".part")
    session = requests.Session()
    for attempt in range(1, RETRY + 1):
        r = None
        try:
            token = auth.token()  # always fresh (refreshes if near expiry).
            resume = tmp.stat().st_size if tmp.exists() else 0
            r = _follow_redirects_get(session, url, token, range_start=resume)

            if r.status_code in (401, 403):
                r.close()
                auth.invalidate()  # force re-auth on next attempt.
                raise RuntimeError(f"auth HTTP {r.status_code}")

            if resume > 0 and r.status_code == 206:
                mode = "ab"            # server honoured Range -> append.
            elif r.status_code == 200:
                mode = "wb"            # full body -> overwrite from scratch.
                resume = 0
            else:
                r.raise_for_status()
                raise RuntimeError(f"unexpected HTTP {r.status_code}")

            with open(tmp, mode) as f:
                for chunk in r.iter_content(chunk_size=CHUNK_SIZE):
                    if chunk:
                        f.write(chunk)
            r.close()

            if tmp.stat().st_size < 1024 * 1024:
                return "FAILED", "downloaded file is too small"
            tmp.replace(out_path)
            ok, reason = validate_s1_grd_zip(out_path)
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


def download_sentinel1() -> List[ProductRecord]:
    aoi_wkt, aoi_geom, aoi_area = load_aoi_wkt()
    print("[S1] AOI source: DEM bounds -> EPSG:4326")
    items = search_s1(aoi_wkt, aoi_geom, aoi_area)
    print(f"[S1] Target IW_GRDH_1SDV products after filters: {len(items)}")
    if not items:
        return []
    auth = CDSEAuth()
    records: List[ProductRecord] = []
    for i, item in enumerate(items, start=1):
        name = item.get("Name", "")
        pid = item.get("Id", "")
        out_path = RAW_DIR / _product_zip_name(name)
        orbit_direction = attr_value(item, ["orbitDirection", "orbit direction"], "UNKNOWN").upper()
        relative_orbit = attr_value(item, ["relativeOrbitNumber", "relative orbit number"], "")
        polarisation = attr_value(item, ["polarisationChannels", "polarisation", "polarization"], "VV VH")
        product_type = attr_value(item, ["productType"], "GRD")
        sensor_mode = attr_value(item, ["sensorMode", "operationalMode"], "IW")
        size_gb = safe_float(item.get("ContentLength", 0)) / 1024**3
        int_ratio = intersection_ratio(item, aoi_geom, aoi_area)
        ratio_txt = "n/a" if int_ratio < 0 else f"{int_ratio:.2%}"
        print(f"[{i}/{len(items)}] {name} | {orbit_direction} R{relative_orbit} | AOI={ratio_txt}")
        status, error = download_product(auth, pid, out_path)
        records.append(ProductRecord(
            mission="Sentinel-1",
            product_id=pid,
            name=name,
            sensing_start=item.get("ContentDate", {}).get("Start", ""),
            orbit_direction=orbit_direction,
            relative_orbit=relative_orbit,
            polarisation=polarisation,
            product_type=product_type,
            sensor_mode=sensor_mode,
            size_gb=size_gb,
            intersection_ratio=int_ratio,
            local_path=str(out_path),
            download_status=status,
            error=error,
        ))
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = LOG_DIR / f"sentinel1_inventory_{ts}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(ProductRecord.__annotations__.keys()))
        writer.writeheader()
        for rec in records:
            writer.writerow(asdict(rec))
    print("[S1] Download inventory saved:", csv_path)
    return records

# =============================================================================
# SNAP preprocessing
# =============================================================================
def find_zip_products() -> List[Path]:
    """List S1 zips, de-duplicating leftover '*.SAFE.zip' (old naming) vs clean '*.zip'.

    The original buggy script saved files as '<name>.SAFE.zip'. The current script saves
    '<name>.zip'. If both exist for the same acquisition, keep the clean one and skip the
    .SAFE.zip duplicate so each scene is processed once.
    """
    all_zips = sorted(RAW_DIR.glob("S1*.zip"))
    # Exclude leftover COG-format products (SNAP needs the original SAFE, not *_COG).
    all_zips = [p for p in all_zips if "_COG" not in p.name]
    by_key: Dict[str, Path] = {}
    for p in all_zips:
        stem = p.stem
        if stem.endswith(".SAFE"):
            stem = stem[:-5]  # canonical acquisition id (drop trailing .SAFE)
        cur = by_key.get(stem)
        if cur is None:
            by_key[stem] = p
            continue
        # Prefer the clean name (no '.SAFE' in filename); tiebreak on larger size.
        cur_safe = ".SAFE" in cur.name
        new_safe = ".SAFE" in p.name
        if cur_safe and not new_safe:
            by_key[stem] = p
        elif cur_safe == new_safe and p.stat().st_size > cur.stat().st_size:
            by_key[stem] = p
    deduped = sorted(by_key.values())
    if len(deduped) != len(all_zips):
        print(f"[S1] ZIP de-dup: {len(all_zips)} files on disk -> {len(deduped)} unique scenes "
              f"({len(all_zips) - len(deduped)} duplicate/legacy .SAFE.zip skipped).")
    return deduped


def read_manifest_orbit_from_zip(zip_path: Path) -> Tuple[str, str]:
    """Read orbit direction + relative orbit from the manifest.safe entry INSIDE the zip,
    without extracting the whole product."""
    orbit_dir = "UNKNOWN"
    rel_orbit = ""
    with zipfile.ZipFile(zip_path, "r") as z:
        manifest_entries = [n for n in z.namelist() if n.endswith("manifest.safe")]
        if not manifest_entries:
            return orbit_dir, rel_orbit
        text = z.read(manifest_entries[0]).decode("utf-8", errors="ignore")
    m = re.search(r"<s1:pass>(ASCENDING|DESCENDING)</s1:pass>", text)
    if m:
        orbit_dir = m.group(1)
    patterns = [
        r"relativeOrbitNumber[^>]*>(\d+)<",
        r"relativeOrbitNumber=\"(\d+)\"",
        r"<safe:relativeOrbitNumber>(\d+)</safe:relativeOrbitNumber>",
    ]
    for pat in patterns:
        m2 = re.search(pat, text)
        if m2:
            rel_orbit = m2.group(1)
            break
    return orbit_dir, rel_orbit



def list_beam_dimap_bands(dim_path: Path) -> List[str]:
    """Read band names from a BEAM-DIMAP .dim file written by SNAP."""
    if not dim_path.exists():
        data_dir = dim_path.with_suffix(".data")
        if data_dir.exists():
            return sorted(p.stem for p in data_dir.glob("*.img"))
        return []
    try:
        root = ET.parse(str(dim_path)).getroot()
        bands: List[str] = []
        for elem in root.iter():
            if elem.tag.endswith("BAND_NAME") and elem.text:
                bands.append(elem.text.strip())
        if bands:
            return bands
    except Exception:
        pass
    data_dir = dim_path.with_suffix(".data")
    if data_dir.exists():
        return sorted(p.stem for p in data_dir.glob("*.img"))
    return []


def choose_vv_vh_sigma_bands(bands: List[str]) -> Tuple[str, str]:
    """Choose exact VV/VH Sigma0 band names after Calibration/Speckle.

    SNAP versions differ: Speckle-Filter may preserve `Sigma0_VV`, or rename bands with
    filter suffixes. Therefore we inspect the written BEAM-DIMAP output and pass the exact
    names into Terrain-Correction.
    """
    def norm(x: str) -> str:
        return x.lower().replace("-", "_").replace(" ", "_")

    candidates = [(b, norm(b)) for b in bands]
    vv = [b for b, n in candidates if "sigma0" in n and (n.endswith("_vv") or "_vv_" in n or n == "sigma0_vv")]
    vh = [b for b, n in candidates if "sigma0" in n and (n.endswith("_vh") or "_vh_" in n or n == "sigma0_vh")]
    # Prefer plain calibrated names when present.
    vv = sorted(vv, key=lambda x: (norm(x) != "sigma0_vv", len(x)))
    vh = sorted(vh, key=lambda x: (norm(x) != "sigma0_vh", len(x)))
    if not vv or not vh:
        raise RuntimeError(f"Cannot find VV/VH Sigma0 bands in SNAP pre-TC output. Available bands={bands}")
    return vv[0], vh[0]


def make_snap_pre_tc_graph(source_path: Path, out_dim: Path) -> Path:
    """Stage-1 SNAP graph: Read -> Apply-Orbit -> ThermalNoise -> Calibration -> optional Speckle -> Write DIMAP.

    We intentionally write a BEAM-DIMAP intermediate before Terrain-Correction. This forces SNAP
    to materialize the Calibration/Speckle output and lets Python inspect the exact band names.
    It avoids the SNAP 11 graph-mode bug where Terrain-Correction receives no selected source bands
    when everything is chained in one graph.
    """
    graph_path = WORK_DIR / f"graph_pre_tc_{source_path.stem}.xml"
    speckle_node = """
  <node id=\"Speckle-Filter\">
    <operator>Speckle-Filter</operator>
    <sources><sourceProduct refid=\"Calibration\"/></sources>
    <parameters>
      <sourceBands>Sigma0_VV,Sigma0_VH</sourceBands>
      <filter>Refined Lee</filter>
      <filterSizeX>7</filterSizeX>
      <filterSizeY>7</filterSizeY>
    </parameters>
  </node>
""" if SPECKLE_FILTER else ""
    write_source = "Speckle-Filter" if SPECKLE_FILTER else "Calibration"
    xml = f"""<graph id=\"S1_GRD_pre_tc\">
  <version>1.0</version>
  <node id=\"Read\">
    <operator>Read</operator>
    <parameters><file>{source_path}</file></parameters>
  </node>
  <node id=\"Apply-Orbit-File\">
    <operator>Apply-Orbit-File</operator>
    <sources><sourceProduct refid=\"Read\"/></sources>
    <parameters>
      <orbitType>Sentinel Precise (Auto Download)</orbitType>
      <polyDegree>3</polyDegree>
      <continueOnFail>true</continueOnFail>
    </parameters>
  </node>
  <node id=\"ThermalNoiseRemoval\">
    <operator>ThermalNoiseRemoval</operator>
    <sources><sourceProduct refid=\"Apply-Orbit-File\"/></sources>
    <parameters>
      <selectedPolarisations>VV,VH</selectedPolarisations>
      <removeThermalNoise>true</removeThermalNoise>
    </parameters>
  </node>
  <node id=\"Calibration\">
    <operator>Calibration</operator>
    <sources><sourceProduct refid=\"ThermalNoiseRemoval\"/></sources>
    <parameters>
      <sourceBands>Intensity_VV,Intensity_VH</sourceBands>
      <selectedPolarisations>VV,VH</selectedPolarisations>
      <outputSigmaBand>true</outputSigmaBand>
      <outputImageScaleInDb>false</outputImageScaleInDb>
    </parameters>
  </node>
{speckle_node}
  <node id=\"Write\">
    <operator>Write</operator>
    <sources><sourceProduct refid=\"{write_source}\"/></sources>
    <parameters>
      <file>{out_dim}</file>
      <formatName>BEAM-DIMAP</formatName>
    </parameters>
  </node>
</graph>
"""
    graph_path.write_text(xml, encoding="utf-8")
    return graph_path


def make_snap_tc_graph(pre_tc_dim: Path, out_tif: Path, dem_path: Path, dem_crs: str,
                       dem_nodata: Optional[float], source_bands: Tuple[str, str]) -> Path:
    """Stage-2 SNAP graph: Read materialized Sigma0 DIMAP -> Terrain-Correction -> GeoTIFF."""
    graph_path = WORK_DIR / f"graph_tc_{pre_tc_dim.stem}.xml"
    map_proj = snap_map_projection(dem_crs)
    ext_dem_nodata = 0.0 if dem_nodata is None else float(dem_nodata)
    source_bands_txt = ",".join(source_bands)
    xml = f"""<graph id=\"S1_GRD_tc\">
  <version>1.0</version>
  <node id=\"Read\">
    <operator>Read</operator>
    <parameters><file>{pre_tc_dim}</file></parameters>
  </node>
  <node id=\"Terrain-Correction\">
    <operator>Terrain-Correction</operator>
    <sources><sourceProduct refid=\"Read\"/></sources>
    <parameters>
      <sourceBands>{source_bands_txt}</sourceBands>
      <demName>External DEM</demName>
      <externalDEMFile>{dem_path}</externalDEMFile>
      <externalDEMNoDataValue>{ext_dem_nodata}</externalDEMNoDataValue>
      <demResamplingMethod>BILINEAR_INTERPOLATION</demResamplingMethod>
      <imgResamplingMethod>BILINEAR_INTERPOLATION</imgResamplingMethod>
      <pixelSpacingInMeter>{PIXEL_SPACING_M}</pixelSpacingInMeter>
      <mapProjection>{map_proj}</mapProjection>
      <saveSelectedSourceBand>true</saveSelectedSourceBand>
      <nodataValueAtSea>false</nodataValueAtSea>
    </parameters>
  </node>
  <node id=\"Write\">
    <operator>Write</operator>
    <sources><sourceProduct refid=\"Terrain-Correction\"/></sources>
    <parameters>
      <file>{out_tif}</file>
      <formatName>GeoTIFF-BigTIFF</formatName>
    </parameters>
  </node>
</graph>
"""
    graph_path.write_text(xml, encoding="utf-8")
    return graph_path


def make_snap_graph(source_path: Path, out_tif: Path, dem_path: Path, dem_crs: str,
                    dem_nodata: Optional[float]) -> Path:
    """Deprecated one-piece graph kept only for compatibility; process_scene uses the two-stage graph."""
    pre_tc_dim = WORK_DIR / f"{source_path.stem}_pre_tc.dim"
    return make_snap_pre_tc_graph(source_path, pre_tc_dim)

def raster_stats_db(path: Path, dem_crs: str, product: str, orbit_dir: str, rel_orbit: str, status: str) -> SceneQC:
    with rasterio.open(path) as src:
        arr = src.read().astype("float32")
        valid = np.isfinite(arr) & (arr != NODATA)
        stats = []
        for b in range(min(2, arr.shape[0])):
            x = arr[b][valid[b]]
            if x.size == 0:
                stats.append((np.nan, np.nan, np.nan))
            else:
                stats.append((float(np.nanmin(x)), float(np.nanmax(x)), float(np.nanmean(x))))
        while len(stats) < 2:
            stats.append((np.nan, np.nan, np.nan))
        valid_ratio = float(np.mean(valid.any(axis=0)))
        crs_match = src.crs is not None and crs_equal(src.crs, dem_crs)
        res_x = float(abs(src.transform.a))
        res_y = float(abs(src.transform.e))
    return SceneQC(
        product=product,
        orbit_direction=orbit_dir,
        relative_orbit=rel_orbit,
        vv_db_min=stats[0][0], vv_db_max=stats[0][1], vv_db_mean=stats[0][2],
        vh_db_min=stats[1][0], vh_db_max=stats[1][1], vh_db_mean=stats[1][2],
        valid_ratio=valid_ratio,
        crs_match_dem=crs_match,
        resolution_x=res_x,
        resolution_y=res_y,
        output_path=str(path),
        process_status=status,
    )


def convert_linear_to_db(in_tif: Path, out_tif: Path, dem_crs: str, product: str, orbit_dir: str, rel_orbit: str) -> SceneQC:
    with rasterio.open(in_tif) as src:
        profile = src.profile.copy()
        profile.update(dtype="float32", nodata=NODATA, compress="deflate", predictor=2, tiled=True, BIGTIFF="YES")
        out_tif.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(out_tif, "w", **profile) as dst:
            for _, window in src.block_windows(1):
                arr = src.read(window=window).astype("float32")
                mask = np.isfinite(arr) & (arr > 0)
                db = np.full(arr.shape, NODATA, dtype="float32")
                db[mask] = 10.0 * np.log10(arr[mask])
                dst.write(db, window=window)
    return raster_stats_db(out_tif, dem_crs, product, orbit_dir, rel_orbit, "OK")



def extract_key_snap_error(log_text: str) -> str:
    for line in log_text.splitlines():
        if "Unable to find calibration element" in line:
            return "SNAP Calibration failed: missing calibration metadata in product ZIP"
        if "Please select output band" in line:
            return "SNAP Terrain-Correction failed: no selected/input source bands"
        if "Error:" in line:
            return line.strip()
    return ""


def process_scene(zip_path: Path, dem_crs: str, dem_nodata: Optional[float]) -> SceneQC:
    ok, reason = validate_s1_grd_zip(zip_path)
    if not ok:
        raise RuntimeError(f"Invalid Sentinel-1 ZIP before SNAP processing: {reason}. Delete/re-download this product.")
    print(f"  [ZIP-VALIDATE] process input OK: {reason}")
    orbit_dir, rel_orbit = read_manifest_orbit_from_zip(zip_path)
    if orbit_dir not in TARGET_ORBITS:
        raise RuntimeError(f"轨道方向不是目标轨道: {orbit_dir}")
    scene_name = zip_path.stem
    orbit_dir_safe = orbit_dir.lower()
    pre_tc_dim = WORK_DIR / f"{scene_name}_pre_tc.dim"
    pre_tc_data = pre_tc_dim.with_suffix(".data")
    out_linear = WORK_DIR / f"{scene_name}_sigma0_tc_linear.tif"
    out_db = PROC_DIR / orbit_dir_safe / "scenes" / f"{scene_name}_sigma0_vv_vh_db_10m.tif"

    if out_db.exists() and out_db.stat().st_size > 1024 * 1024:
        return raster_stats_db(out_db, dem_crs, scene_name, orbit_dir, rel_orbit, "SKIP_EXISTS")

    # Stage 1: materialize calibrated/speckle-filtered Sigma0 bands to BEAM-DIMAP.
    # This is deliberately separated from Terrain-Correction because SNAP 11 sometimes
    # fails to pass source bands correctly in a single chained graph.
    if not pre_tc_dim.exists() or not pre_tc_data.exists():
        pre_graph = make_snap_pre_tc_graph(zip_path, pre_tc_dim)
        run_cmd(snap_gpt_cmd(pre_graph))

    bands = list_beam_dimap_bands(pre_tc_dim)
    print(f"  [SNAP-BANDS] pre-TC bands: {bands}")
    vv_band, vh_band = choose_vv_vh_sigma_bands(bands)
    print(f"  [SNAP-BANDS] Terrain-Correction sourceBands: {vv_band},{vh_band}")

    # Stage 2: terrain-correct the materialized Sigma0 bands using their exact names.
    tc_graph = make_snap_tc_graph(pre_tc_dim, out_linear, DEM_PATH, dem_crs, dem_nodata, (vv_band, vh_band))
    run_cmd(snap_gpt_cmd(tc_graph))

    qc = convert_linear_to_db(out_linear, out_db, dem_crs, scene_name, orbit_dir, rel_orbit)

    if DELETE_LINEAR_INTERMEDIATE and out_linear.exists():
        try:
            out_linear.unlink()
        except Exception:
            pass
    # Keep pre-TC DIMAP only when debugging is needed. Normal run deletes it to save disk.
    if DELETE_LINEAR_INTERMEDIATE:
        try:
            if pre_tc_dim.exists():
                pre_tc_dim.unlink()
            if pre_tc_data.exists():
                shutil.rmtree(pre_tc_data, ignore_errors=True)
        except Exception:
            pass
    return qc

# =============================================================================
# Mosaic (per-pixel median composite) / QC
# =============================================================================
def _align_scene_to_grid(src_tif: Path, dst_tif: Path, dem_crs: str, dem_bounds) -> None:
    left, bottom, right, top = dem_bounds.left, dem_bounds.bottom, dem_bounds.right, dem_bounds.top
    dst_tif.parent.mkdir(parents=True, exist_ok=True)
    run_cmd([
        "gdalwarp", "-overwrite",
        "-t_srs", dem_crs,
        "-te", str(left), str(bottom), str(right), str(top),
        "-tr", str(PIXEL_SPACING_M), str(PIXEL_SPACING_M),
        "-r", "bilinear",
        "-srcnodata", str(NODATA), "-dstnodata", str(NODATA),
        "-multi", "-wo", "NUM_THREADS=ALL_CPUS",
        "-co", "COMPRESS=DEFLATE", "-co", "TILED=YES", "-co", "BIGTIFF=YES",
        str(src_tif), str(dst_tif),
    ])


def _median_composite(aligned_tifs: List[Path], out_tif: Path) -> None:
    """Per-pixel, per-band nanmedian across already grid-aligned scene tifs."""
    srcs = [rasterio.open(p) for p in aligned_tifs]
    try:
        profile = srcs[0].profile.copy()
        bands = srcs[0].count
        profile.update(dtype="float32", nodata=NODATA, compress="deflate",
                       predictor=2, tiled=True, BIGTIFF="YES")
        out_tif.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(out_tif, "w", **profile) as dst:
            for _, window in dst.block_windows(1):
                for b in range(1, bands + 1):
                    stack = np.stack(
                        [s.read(b, window=window).astype("float32") for s in srcs],
                        axis=0,
                    )
                    stack[(stack == NODATA) | (~np.isfinite(stack))] = np.nan
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", category=RuntimeWarning)
                        med = np.nanmedian(stack, axis=0)
                    med = np.where(np.isfinite(med), med, NODATA).astype("float32")
                    dst.write(med, b, window=window)
    finally:
        for s in srcs:
            s.close()


def mosaic_orbit(orbit: str, scene_paths: List[Path], dem_bounds, dem_crs: str) -> Dict[str, object]:
    out_dir = PROC_DIR / orbit.lower()
    out_dir.mkdir(parents=True, exist_ok=True)
    mosaic = out_dir / f"s1_{orbit.lower()}_vv_vh_db_10m_dem_crs_clip.tif"
    if not scene_paths:
        return {"orbit": orbit, "status": "NO_SCENES", "path": ""}

    align_dir = WORK_DIR / "mosaic_align" / orbit.lower()
    align_dir.mkdir(parents=True, exist_ok=True)
    aligned: List[Path] = []
    for sp in scene_paths:
        ap = align_dir / f"{Path(sp).stem}_aligned.tif"
        _align_scene_to_grid(Path(sp), ap, dem_crs, dem_bounds)
        aligned.append(ap)

    _median_composite(aligned, mosaic)

    if DELETE_ALIGNED_INTERMEDIATE:
        try:
            shutil.rmtree(align_dir, ignore_errors=True)
        except Exception:
            pass
    return {"orbit": orbit, "status": "OK", "path": str(mosaic), "scene_count": len(scene_paths)}


def qc_mosaic(path: Path, dem_crs: str, dem_bounds) -> Dict[str, object]:
    with rasterio.open(path) as src:
        arr = src.read()
        valid = np.isfinite(arr) & (arr != NODATA)
        valid_any = valid.any(axis=0)
        valid_all = valid.all(axis=0)
        return {
            "file": str(path),
            "crs": src.crs.to_string() if src.crs else None,
            "crs_match_dem": bool(src.crs and crs_equal(src.crs, dem_crs)),
            "resolution_x": float(abs(src.transform.a)),
            "resolution_y": float(abs(src.transform.e)),
            "band_count": int(src.count),
            "width": int(src.width),
            "height": int(src.height),
            "valid_any_band_ratio": float(np.mean(valid_any)),
            "valid_all_band_ratio": float(np.mean(valid_all)),
            "bounds": [float(x) for x in src.bounds],
            "dem_bounds": [float(dem_bounds.left), float(dem_bounds.bottom), float(dem_bounds.right), float(dem_bounds.top)],
            "extent_matches_dem_bounds_approximately": bool(
                abs(src.bounds.left - dem_bounds.left) <= PIXEL_SPACING_M * 2 and
                abs(src.bounds.right - dem_bounds.right) <= PIXEL_SPACING_M * 2 and
                abs(src.bounds.bottom - dem_bounds.bottom) <= PIXEL_SPACING_M * 2 and
                abs(src.bounds.top - dem_bounds.top) <= PIXEL_SPACING_M * 2
            ),
        }


def preprocess_and_qc(scene_zip_paths: Optional[List[Path]] = None) -> Tuple[List[SceneQC], List[Dict[str, object]]]:
    require_tools()
    out_crs, out_bounds, dem_nodata = target_grid()

    # CRITICAL FIX: process exactly the scenes that download_sentinel1() selected and
    # fetched this run. The old code ignored that list, re-globbed EVERY S1*.zip in
    # RAW_DIR (36 leftovers from previous runs with different DRY_SEASONS), then picked
    # 9 of them with np.linspace by filename order -> the processed scenes never matched
    # the download list and the median composite ran on an arbitrary, orbit-unbalanced
    # set. Now we honour the passed list; only fall back to a de-duplicated glob when the
    # function is run standalone (no list given).
    if scene_zip_paths:
        zips: List[Path] = []
        seen = set()
        for p in scene_zip_paths:
            p = Path(p)
            if not p.exists():
                print(f"[S1] WARN selected scene missing on disk, skipped: {p.name}")
                continue
            ok, reason = validate_s1_grd_zip(p)
            if not ok:
                print(f"[S1] WARN selected scene invalid ({reason}), skipped: {p.name}")
                continue
            if p.stem not in seen:
                seen.add(p.stem)
                zips.append(p)
        print(f"[S1] Processing the {len(zips)} scene(s) selected/downloaded this run.")
    else:
        zips = find_zip_products()
        print(f"[S1] No explicit scene list -> falling back to RAW_DIR glob: {len(zips)} ZIPs.")

    if not zips:
        raise RuntimeError(f"未找到可处理的 Sentinel-1 ZIP: {RAW_DIR}")
    print(f"[S1] DEM nodata: {dem_nodata}")
    # Optional hard cap (default 0 = no cap on this hardware). Kept only as an escape hatch.
    if MAX_SCENES_TO_PROCESS > 0 and len(zips) > MAX_SCENES_TO_PROCESS:
        print(f"[S1] Cap active: processing first {MAX_SCENES_TO_PROCESS}/{len(zips)} "
              f"(set S1_MAX_SCENES_TO_PROCESS=0 to process all).")
        zips = zips[:MAX_SCENES_TO_PROCESS]
    records: List[SceneQC] = []
    for i, zp in enumerate(zips, start=1):
        try:
            print(f"[S1-PROCESS] {i}/{len(zips)} {zp.name}")
            rec = process_scene(zp, out_crs, dem_nodata)
        except Exception as exc:
            rec = SceneQC(
                product=zp.stem, orbit_direction="UNKNOWN", relative_orbit="",
                vv_db_min=np.nan, vv_db_max=np.nan, vv_db_mean=np.nan,
                vh_db_min=np.nan, vh_db_max=np.nan, vh_db_mean=np.nan,
                valid_ratio=0.0, crs_match_dem=False, resolution_x=np.nan, resolution_y=np.nan,
                output_path="", process_status="FAILED", error=str(exc)
            )
            print("  FAILED:", exc)
        records.append(rec)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    scene_csv = QC_DIR / f"sentinel1_scene_qc_{ts}.csv"
    with open(scene_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(SceneQC.__annotations__.keys()))
        writer.writeheader()
        for r in records:
            writer.writerow(asdict(r))
    print("[S1] Scene QC saved:", scene_csv)

    orbit_paths: Dict[str, List[Path]] = {"ASCENDING": [], "DESCENDING": []}
    for r in records:
        if r.process_status in ("OK", "SKIP_EXISTS") and r.output_path:
            orbit_paths.setdefault(r.orbit_direction, []).append(Path(r.output_path))

    mosaic_results: List[Dict[str, object]] = []
    for orbit in ["ASCENDING", "DESCENDING"]:
        paths = orbit_paths.get(orbit, [])
        res = mosaic_orbit(orbit, paths, out_bounds, out_crs)
        mosaic_results.append(res)

    qc_rows: List[Dict[str, object]] = []
    for res in mosaic_results:
        if res.get("status") == "OK":
            mosaic_path = Path(str(res["path"]))
            row = qc_mosaic(mosaic_path, out_crs, out_bounds)
            row.update({"orbit": res["orbit"], "scene_count": res.get("scene_count", 0), "status": "OK"})
            if DERIVE_SAR_PRODUCTS:
                try:
                    derived = derive_sar_mineral_products(mosaic_path, str(res["orbit"]))
                    row["mineral_products"] = derived
                except Exception as exc:
                    print(f"[S1] WARN SAR mineral-product derivation failed: {exc}")
                    row["mineral_products_error"] = str(exc)
            qc_rows.append(row)
        else:
            qc_rows.append(res)
    qc_json = QC_DIR / f"sentinel1_mosaic_qc_{ts}.json"
    qc_json.write_text(json.dumps(qc_rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[S1] Mosaic QC saved:", qc_json)
    return records, qc_rows

# =============================================================================
# SAR mineral-interpretation products (derived from the final median mosaic)
# =============================================================================
def _percentile_stretch_to_uint8(band: np.ndarray, valid: np.ndarray,
                                 p_low: float = 2.0, p_high: float = 98.0) -> np.ndarray:
    out = np.zeros(band.shape, dtype="uint8")
    vals = band[valid]
    if vals.size == 0:
        return out
    lo, hi = np.nanpercentile(vals, [p_low, p_high])
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return out
    scaled = np.clip((band - lo) / (hi - lo), 0.0, 1.0) * 255.0
    out[valid] = scaled[valid].astype("uint8")
    return out


def _fast_glcm_textures(gray: np.ndarray, valid: np.ndarray,
                        levels: int, ks: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sliding-window GLCM texture (contrast, homogeneity, entropy) for a horizontal
    offset (dx=1). Vectorised O(levels^2) implementation (the only practical way to run
    GLCM over a full Sentinel-1 scene); trivial on this hardware."""
    from scipy.ndimage import uniform_filter

    vals = gray[valid]
    if vals.size == 0:
        z = np.full(gray.shape, NODATA, dtype="float32")
        return z, z.copy(), z.copy()
    vmin, vmax = np.nanpercentile(vals, [1.0, 99.0])
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
        vmin, vmax = float(np.nanmin(vals)), float(np.nanmax(vals)) + 1e-6

    gl = np.clip((gray - vmin) / (vmax - vmin) * (levels - 1), 0, levels - 1)
    gl = np.rint(np.where(valid, gl, 0)).astype(np.int16)
    gl2 = np.roll(gl, -1, axis=1)  # right neighbour

    h, w = gray.shape
    contrast = np.zeros((h, w), dtype="float32")
    homogeneity = np.zeros((h, w), dtype="float32")
    entropy = np.zeros((h, w), dtype="float32")
    eps = 1e-8
    for i in range(levels):
        mi = gl == i
        if not mi.any():
            continue
        for j in range(levels):
            pair = (mi & (gl2 == j)).astype("float32")
            if not pair.any():
                continue
            pij = uniform_filter(pair, size=ks, mode="nearest")
            d2 = float((i - j) ** 2)
            contrast += pij * d2
            homogeneity += pij / (1.0 + d2)
            nz = pij > 0
            entropy[nz] += -pij[nz] * np.log(pij[nz] + eps)

    for arr in (contrast, homogeneity, entropy):
        arr[~valid] = NODATA
    return contrast, homogeneity, entropy


def _write_single_band(ref_profile: dict, data: np.ndarray, out_path: Path,
                       dtype: str = "float32", nodata=NODATA) -> None:
    prof = ref_profile.copy()
    prof.update(count=1, dtype=dtype, nodata=nodata, compress="deflate",
                predictor=2 if dtype == "float32" else 1, tiled=True,
                blockxsize=256, blockysize=256, BIGTIFF="YES")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(out_path, "w", **prof) as dst:
        dst.write(data.astype(dtype), 1)


def derive_sar_mineral_products(mosaic_path: Path, orbit: str) -> Dict[str, str]:
    """From the 2-band (VV, VH dB) median mosaic, derive the layers an interpreter / ML
    model actually uses for mineral exploration:
      * VH/VV ratio (dB diff) - roughness / vegetation-penetration; gossan & pegmatite vs granite
      * GLCM contrast / homogeneity / entropy on VV - rough outcrop vs smooth granite texture
      * gradient magnitude on VV - fault/fracture LINEAMENT enhancement (Ta-Nb structural control)
      * RGB (R=VV, G=VH, B=VH/VV), 8-bit - ready-to-interpret image for QGIS / Google Earth
      * a stacked float32 feature file for the deep-learning feature stack (report Section 8)
    """
    from scipy.ndimage import sobel

    out_dir = mosaic_path.parent / "mineral_products"
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = orbit.lower()
    print(f"[S1] Deriving SAR mineral-interpretation products ({tag}) -> {out_dir}")

    with rasterio.open(mosaic_path) as src:
        profile = src.profile.copy()
        vv = src.read(1).astype("float32")
        vh = src.read(2).astype("float32") if src.count >= 2 else np.full_like(vv, NODATA)
    valid = np.isfinite(vv) & (vv != NODATA) & np.isfinite(vh) & (vh != NODATA)

    # 1) VH/VV ratio. Bands are already in dB, so the ratio is simply the dB difference.
    ratio = np.full(vv.shape, NODATA, dtype="float32")
    ratio[valid] = vh[valid] - vv[valid]
    ratio_path = out_dir / f"s1_{tag}_vhvv_ratio_db.tif"
    _write_single_band(profile, ratio, ratio_path)

    # 2) GLCM texture on VV.
    contrast, homogeneity, entropy = _fast_glcm_textures(vv, valid, GLCM_LEVELS, GLCM_WINDOW)
    contrast_path = out_dir / f"s1_{tag}_glcm_contrast.tif"
    homog_path = out_dir / f"s1_{tag}_glcm_homogeneity.tif"
    entropy_path = out_dir / f"s1_{tag}_glcm_entropy.tif"
    _write_single_band(profile, contrast, contrast_path)
    _write_single_band(profile, homogeneity, homog_path)
    _write_single_band(profile, entropy, entropy_path)

    # 3) Lineament / structure enhancement: gradient magnitude of VV.
    vv_filled = np.where(valid, vv, np.nan)
    vv_for_grad = np.where(np.isnan(vv_filled), float(np.nanmean(vv[valid])) if valid.any() else 0.0, vv_filled)
    gx = sobel(vv_for_grad, axis=1, mode="nearest")
    gy = sobel(vv_for_grad, axis=0, mode="nearest")
    grad = np.hypot(gx, gy).astype("float32")
    grad[~valid] = NODATA
    grad_path = out_dir / f"s1_{tag}_lineament_gradient.tif"
    _write_single_band(profile, grad, grad_path)

    # 4) Interpretable 8-bit RGB (R=VV, G=VH, B=VH/VV ratio).
    r = _percentile_stretch_to_uint8(vv, valid)
    g = _percentile_stretch_to_uint8(vh, valid)
    b = _percentile_stretch_to_uint8(ratio, valid)
    rgb_path = out_dir / f"s1_{tag}_rgb_vv_vh_ratio.tif"
    rgb_prof = profile.copy()
    rgb_prof.update(count=3, dtype="uint8", nodata=0, photometric="RGB",
                    compress="deflate", predictor=1, tiled=True,
                    blockxsize=256, blockysize=256, BIGTIFF="YES")
    with rasterio.open(rgb_path, "w", **rgb_prof) as dst:
        dst.write(r, 1); dst.write(g, 2); dst.write(b, 3)
        dst.set_band_description(1, "VV_dB"); dst.set_band_description(2, "VH_dB")
        dst.set_band_description(3, "VHVV_ratio")

    # 5) Stacked float32 feature file for the ML feature stack (report Section 8).
    feat_bands = [
        ("VV_dB", vv), ("VH_dB", vh), ("VHVV_ratio_dB", ratio),
        ("GLCM_contrast", contrast), ("GLCM_homogeneity", homogeneity),
        ("GLCM_entropy", entropy), ("VV_gradient", grad),
    ]
    feat_path = out_dir / f"s1_{tag}_sar_features_stack.tif"
    feat_prof = profile.copy()
    feat_prof.update(count=len(feat_bands), dtype="float32", nodata=NODATA,
                     compress="deflate", predictor=2, tiled=True,
                     blockxsize=256, blockysize=256, BIGTIFF="YES")
    with rasterio.open(feat_path, "w", **feat_prof) as dst:
        for i, (nm, arr) in enumerate(feat_bands, start=1):
            dst.write(arr.astype("float32"), i)
            dst.set_band_description(i, nm)

    print(f"[S1]   RGB (open this in QGIS): {rgb_path.name}")
    return {
        "vhvv_ratio": str(ratio_path),
        "glcm_contrast": str(contrast_path),
        "glcm_homogeneity": str(homog_path),
        "glcm_entropy": str(entropy_path),
        "lineament_gradient": str(grad_path),
        "rgb_visual": str(rgb_path),
        "feature_stack": str(feat_path),
    }


# =============================================================================
# Main
# =============================================================================
def main() -> None:
    ensure_dirs()
    print("=" * 80)
    print("Sentinel-1 dry-season download + SNAP preprocess + orbit median composite + DEM clip + QC")
    print("Project:", PROJECT_ROOT)
    print("DEM:", DEM_PATH)
    print("Raw:", RAW_DIR)
    print("Processed:", PROC_DIR)
    print("PROJ_DATA:", os.environ.get("PROJ_DATA"))
    print("GDAL_DATA:", os.environ.get("GDAL_DATA"))
    print("SNAP_GPT:", SNAP_GPT)
    print("GPT_PARALLELISM:", GPT_PARALLELISM, "| TILE_CACHE:", SNAP_TILE_CACHE,
          "| JVM_XMX:", SNAP_JVM_XMX, "| JVM_XMS:", SNAP_JVM_XMS)
    print("MAX_PRODUCTS_PER_ORBIT_PER_SEASON:", MAX_PRODUCTS_PER_ORBIT_PER_SEASON)
    print("MAX_SCENES_TO_PROCESS:", MAX_SCENES_TO_PROCESS, "(0 = all)")
    print("MIN_SCENE_AGE_DAYS:", MIN_SCENE_AGE_DAYS)
    print("DERIVE_SAR_PRODUCTS:", DERIVE_SAR_PRODUCTS)
    print("SNAP_CMD_TIMEOUT_S:", SNAP_CMD_TIMEOUT_S)
    print("=" * 80)

    download_records = download_sentinel1()
    ok_downloads = sum(1 for r in download_records if r.download_status in ("DOWNLOADED", "SKIP_EXISTS"))
    print(f"[S1] Download usable products this run: {ok_downloads}/{len(download_records)}")

    # Hand the EXACT downloaded/selected scenes to the processor (this is the fix for the
    # download-vs-process mismatch). Only usable products are forwarded.
    selected_paths = [
        Path(r.local_path) for r in download_records
        if r.download_status in ("DOWNLOADED", "SKIP_EXISTS") and r.local_path
    ]
    scene_qc, mosaic_qc = preprocess_and_qc(selected_paths)
    ok_scenes = sum(1 for r in scene_qc if r.process_status in ("OK", "SKIP_EXISTS"))
    print(f"[S1] Processed usable scenes: {ok_scenes}/{len(scene_qc)}")
    print("[S1] Final mosaic QC summary:")
    for row in mosaic_qc:
        print("  ", row)
    print("[S1] Done.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted by user.")
        sys.exit(130)