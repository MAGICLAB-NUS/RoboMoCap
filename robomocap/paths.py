"""Paths, set with environment variables (defaults relative to the repository root).

ROBOMOCAP_DATA     downloaded HF release (input): actions/, calibration/, metadata/
ROBOMOCAP_WORK     intermediate per-session files, same session paths as the release
ROBOMOCAP_OUT      rebuilt release (output of robomocap.scripts.build_release)
ROBOMOCAP_MODELS   body models: smplx/SMPLX_{NEUTRAL,MALE,FEMALE}.npz (not redistributable, download yourself)
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKG = Path(__file__).resolve().parent
DATA = Path(os.environ.get("ROBOMOCAP_DATA", ROOT / "data" / "dataset"))
WORK = Path(os.environ.get("ROBOMOCAP_WORK", ROOT / "data" / "work"))
OUT = Path(os.environ.get("ROBOMOCAP_OUT", ROOT / "data" / "release"))
MODELS = Path(os.environ.get("ROBOMOCAP_MODELS", ROOT / "checkpoints" / "body_models"))
CONFIG = PKG / "data"

# One BLAS thread per worker process; process pools otherwise oversubscribe the CPU badly.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
