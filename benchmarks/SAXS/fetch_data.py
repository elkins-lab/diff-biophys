#!/usr/bin/env python3
"""Download the structures (RCSB PDB, SASBDB) and the measured data (SASBDB).

Usage:
    python fetch_data.py
"""

import sys
import urllib.request
from pathlib import Path

BENCH_DIR = Path(__file__).parent
SASBDB = "https://www.sasbdb.org/media"

DOWNLOADS = {
    "1UBQ.pdb": "https://files.rcsb.org/download/1UBQ.pdb",
    "1AKI.pdb": "https://files.rcsb.org/download/1AKI.pdb",
    "7RSA.pdb": "https://files.rcsb.org/download/7RSA.pdb",
    "2DFC.pdb": "https://files.rcsb.org/download/2DFC.pdb",
    "SASDFP8.pdb": f"{SASBDB}/pdb_file/SASDFP8_fit2_model1.pdb",
    "SASDBT4.pdb": f"{SASBDB}/pdb_file/SASDBT4_fit1_model1.pdb",
    **{
        f"{entry}.dat": f"{SASBDB}/intensities_files/{entry}.dat"
        for entry in ("SASDAQ2", "SASDPT4", "SASDFP8", "SASDBT4", "SASDPP4", "SASDPS4")
    },
}


def main() -> None:
    for filename, url in DOWNLOADS.items():
        dest = BENCH_DIR / filename
        if dest.exists():
            print(f"  {filename} already exists, skipping.")
            continue
        try:
            urllib.request.urlretrieve(url, dest)
        except OSError as error:
            sys.exit(f"  {filename} FAILED: {error}")
        print(f"  {filename} ({dest.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
