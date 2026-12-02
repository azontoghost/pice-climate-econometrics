"""
Open Data Fetcher & Provenance Registry (`pice fetch-data`).
Supports streaming HTTP downloads via `requests` (with `urllib` fallback),
Zenodo REST API file resolution for Kummu et al. (2025), SHA-256 verification,
and Copernicus CDS API script generation for ERA5 hourly t2m & d2m.
"""

import hashlib
from pathlib import Path
import shutil
import tempfile
from typing import Dict, List
import urllib.request
import zipfile


DATA_REGISTRY: List[Dict[str, str]] = [
    {
        "key": "ipcc_ar6_erf",
        "filename": "ipcc_ar6_erf.csv",
        "description": "IPCC AR6 Historical Effective Radiative Forcing (Solar + Volcanic)",
        "url": "https://raw.githubusercontent.com/IPCC-WG1/Chapter-7/main/data_output/AR6_ERF_1750-2019.csv",
        "license": "CC-BY 4.0",
        "method": "http",
    },
    {
        "key": "kummu_gdp",
        "filename": "kummu_2025_gdp_pc_1990_2022.tif",
        "description": "Kummu et al. (2025) Gridded Global GDP per capita PPP v3.0 (5 arc-min)",
        "url": "https://zenodo.org/api/records/13943886",
        "license": "CC-BY 4.0",
        "method": "zenodo_api",
    },
    {
        "key": "gdl_shdi",
        "filename": "gdl_shdi_v8.csv",
        "description": "Global Data Lab Subnational HDI (SHDI v8)",
        "url": "https://globaldatalab.org/shdi/download_files/",
        "license": "Open Academic",
        "method": "portal",
    },
    {
        "key": "worldpop",
        "filename": "worldpop_2020_1km.tif",
        "description": "WorldPop Global Unconstrained Population 2020 (1 km)",
        "url": "https://data.worldpop.org/GIS/Population/Global_2000_2020/2020/0_Mosaicked/ppp_2020_1km_Aggregated.tif",
        "license": "CC-BY 4.0",
        "method": "http",
    },
    {
        "key": "gadm_admin1",
        "filename": "gadm_admin1.gpkg",
        "description": "GADM v4.1 Global Level-1 Administrative Boundaries",
        "url": "https://geodata.ucdavis.edu/gadm/gadm4.1/gadm_410-levels.zip",
        "license": "Academic Use",
        "method": "http",
    },
    {
        "key": "era5_hourly",
        "filename": "era5/download_era5_cds.py",
        "description": "ECMWF ERA5 Hourly Single Levels (t2m, d2m) via Copernicus CDS API",
        "url": "https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels",
        "license": "CC-BY 4.0",
        "method": "cdsapi_template",
    },
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _stream_download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        import requests
        with requests.get(url, stream=True, timeout=60) as r:
            r.raise_for_status()
            with open(dest, "wb") as f:
                for chunk in r.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
    except ImportError:
        urllib.request.urlretrieve(url, dest)


def _download_zenodo_gdp(api_url: str, dest: Path) -> str:
    import json
    try:
        import requests
        resp = requests.get(api_url, timeout=30)
        resp.raise_for_status()
        meta = resp.json()
    except ImportError:
        with urllib.request.urlopen(api_url, timeout=30) as r:
            meta = json.loads(r.read().decode("utf-8"))

    files = meta.get("files", [])
    tif_files = [f for f in files if f.get("key", "").lower().endswith(".tif") and "pc" in f.get("key", "").lower()]
    if not tif_files:
        tif_files = [f for f in files if f.get("key", "").lower().endswith(".tif")]
    if not tif_files:
        return f"manual_download_required ({api_url})"
    dl_url = tif_files[0]["links"]["self"]
    _stream_download(dl_url, dest)
    return "downloaded_zenodo"


def write_era5_cds_template(out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    script = '''"""Generated CDS API download template for ERA5 hourly t2m & d2m (1990-2022)."""
import cdsapi

c = cdsapi.Client()
for year in range(1990, 2023):
    c.retrieve(
        "reanalysis-era5-single-levels",
        {
            "product_type": ["reanalysis"],
            "variable": ["2m_temperature", "2m_dewpoint_temperature"],
            "year": [str(year)],
            "month": [f"{m:02d}" for m in range(1, 13)],
            "day": [f"{d:02d}" for d in range(1, 32)],
            "time": [f"{h:02d}:00" for h in range(24)],
            "data_format": "netcdf",
        },
        f"era5_hourly_{year}.nc",
    )
'''
    out_path.write_text(script, encoding="utf-8")


def fetch_data(
    raw_dir: str | Path = "data/raw",
    manifest_only: bool = True,
    keys: List[str] | None = None,
) -> List[Dict[str, str]]:
    """Inspect dataset manifest or download open-access datasets into `raw_dir`."""
    raw_path = Path(raw_dir)
    raw_path.mkdir(parents=True, exist_ok=True)
    selected = [item for item in DATA_REGISTRY if keys is None or item["key"] in keys]

    results = []
    for item in selected:
        dest = raw_path / item["filename"]
        status = "present" if dest.exists() else "missing"
        checksum = sha256_file(dest) if dest.exists() else "---"

        if not manifest_only and not dest.exists():
            if item["method"] == "cdsapi_template":
                write_era5_cds_template(dest)
                status = "generated_template"
                checksum = sha256_file(dest)
            elif item["method"] == "http":
                if item["key"] == "gadm_admin1" and item["url"].lower().endswith(".zip"):
                    with tempfile.TemporaryDirectory() as tmpdir:
                        zip_dest = Path(tmpdir) / "gadm_download.zip"
                        _stream_download(item["url"], zip_dest)
                        with zipfile.ZipFile(zip_dest, "r") as zf:
                            gpkg_members = [m for m in zf.namelist() if m.lower().endswith(".gpkg")]
                            if not gpkg_members:
                                raise FileNotFoundError(f"No .gpkg found in {item['url']}")
                            extracted = Path(zf.extract(gpkg_members[0], tmpdir))
                            dest.parent.mkdir(parents=True, exist_ok=True)
                            shutil.move(str(extracted), str(dest))
                    status = "downloaded_extracted"
                    checksum = sha256_file(dest)
                else:
                    _stream_download(item["url"], dest)
                    status = "downloaded"
                    checksum = sha256_file(dest)
            elif item["method"] == "zenodo_api":
                status = _download_zenodo_gdp(item["url"], dest)
                if dest.exists():
                    checksum = sha256_file(dest)
            else:
                status = f"manual_download_required ({item['url']})"

        results.append({
            "key": item["key"],
            "filename": item["filename"],
            "license": item["license"],
            "status": status,
            "sha256": checksum[:16] if checksum != "---" else "---",
            "url": item["url"],
        })
    return results
