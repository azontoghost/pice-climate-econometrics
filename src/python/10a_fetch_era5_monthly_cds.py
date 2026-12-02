"""
src/python/10a_fetch_era5_monthly_cds.py
Fetch true gridded Copernicus ERA5 monthly mean 2m temperature & 2m dewpoint temperature
(1990-2022) via ~/.cdsapirc (`reanalysis-era5-single-levels-monthly-means`), compute/verify
SHA-256 checksum, and update data/empirical/data_provenance.json.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    import cdsapi

    out_nc = REPO_ROOT / "data" / "raw" / "era5" / "era5_monthly_1990_2022.nc"
    out_nc.parent.mkdir(parents=True, exist_ok=True)
    prov_path = REPO_ROOT / "data" / "empirical" / "data_provenance.json"

    if out_nc.exists() and out_nc.stat().st_size > 1_000_000:
        print(f"[10a_cds] Existing ERA5 monthly NetCDF found -> {out_nc} ({out_nc.stat().st_size:,} bytes)")
    else:
        print("[10a_cds] Submitting Copernicus CDS request for ERA5 monthly means (1990-2022 t2m & d2m)...")
        client = cdsapi.Client(quiet=False, wait_until_complete=True, delete=True)
        request = {
            "product_type": ["monthly_averaged_reanalysis"],
            "variable": ["2m_temperature", "2m_dewpoint_temperature"],
            "year": [str(y) for y in range(1990, 2023)],
            "month": [f"{m:02d}" for m in range(1, 13)],
            "time": ["00:00"],
            "data_format": "netcdf",
            "download_format": "unarchived",
        }
        client.retrieve("reanalysis-era5-single-levels-monthly-means", request, str(out_nc))
        print(f"[10a_cds] Downloaded ERA5 monthly NetCDF -> {out_nc} ({out_nc.stat().st_size:,} bytes)")

    prov = json.loads(prov_path.read_text(encoding="utf-8")) if prov_path.exists() else {"files": {}}
    prov["updated_utc"] = datetime.now(timezone.utc).isoformat()
    prov["files"]["copernicus_era5_monthly_1990_2022"] = {
        "path": str(out_nc.relative_to(REPO_ROOT)).replace("\\", "/"),
        "description": "Copernicus C3S ERA5 Monthly Mean Single Levels (2m_temperature, 2m_dewpoint_temperature, 1990-2022)",
        "bytes": int(out_nc.stat().st_size),
        "sha256": sha256_file(out_nc),
    }
    prov_path.write_text(json.dumps(prov, indent=2), encoding="utf-8")
    print(f"[10a_cds] Updated provenance -> {prov_path}")


if __name__ == "__main__":
    main()
