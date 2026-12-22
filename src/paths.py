"""Locations used by every script: repository root, CARRADA crops, output folder."""
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.abspath(os.environ.get("OUTPUT_DIR") or os.path.join(ROOT, "outputs"))


def crops():
    p = os.environ.get("CARRADA_CROPS") or os.path.join(ROOT, "data", "carrada_ra_crops.npz")
    if not os.path.isfile(p):
        raise SystemExit(f"CARRADA crops not found: {p}. Build them with scripts/build_carrada_target_crops.py "
                         "or set the environment variable CARRADA_CROPS (see README.md).")
    return p
