"""Build word counts from the SRAF cleaned 10-X archives (Stage One parse) for the fidelity variants.

    python scripts/build_text_counts.py            # every archive present in data/raw/sraf/cleaned/
    python scripts/build_text_counts.py 2011-2015  # one archive

Writes data/raw/sraf/derived/text_counts_<years>_<first>_<last>.csv.gz (out of git), date range from
config phase2.text_range. run_all.py does the same on demand.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mgrsent import text  # noqa: E402

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    for y in (sys.argv[1:] or text.ARCHIVES):
        text.build(ROOT / "data" / "raw" / "sraf", y, cfg)
