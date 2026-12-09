"""Download raw files from the Kenneth R. French Data Library."""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import requests

from ff_momentum_replication.paths import DATA_RAW, ROOT

BASE_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"

FRENCH_FILES = {
    "ff3": "F-F_Research_Data_Factors_CSV.zip",
    "ff5": "F-F_Research_Data_5_Factors_2x3_CSV.zip",
    "umd": "F-F_Momentum_Factor_CSV.zip",
    "mom10": "10_Portfolios_Prior_12_2_CSV.zip",
}

MANIFEST = DATA_RAW / "manifest.json"


def download_french(
    name: str,
    dest_dir: Path = DATA_RAW,
    overwrite: bool = False,
    timeout: int = 60,
) -> Path:
    """Download one French Data Library zip file and return its local path."""
    filename = FRENCH_FILES[name]
    dest = dest_dir / filename
    if dest.exists() and not overwrite:
        return dest

    dest_dir.mkdir(parents=True, exist_ok=True)
    resp = requests.get(BASE_URL + filename, timeout=timeout)
    resp.raise_for_status()
    if not resp.content.startswith(b"PK"):
        raise ValueError(f"{filename}: response is not a zip archive")

    dest.write_bytes(resp.content)
    return dest


def download_all(overwrite: bool = False) -> dict[str, Path]:
    """Download all French files and write a manifest with timestamps and checksums."""
    paths = {name: download_french(name, overwrite=overwrite) for name in FRENCH_FILES}

    manifest = {
        "source": BASE_URL,
        "files": {
            name: {
                "file": path.name,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "downloaded_utc": datetime.fromtimestamp(
                    path.stat().st_mtime, tz=timezone.utc
                ).isoformat(timespec="seconds"),
            }
            for name, path in paths.items()
        },
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2))
    return paths


if __name__ == "__main__":
    for name, path in download_all().items():
        print(f"{name:6s} {path.relative_to(ROOT)}  {path.stat().st_size:,} bytes")