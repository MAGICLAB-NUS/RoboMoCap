"""Recording-level train / val / test split shipped with the repository (splits/splits.json)."""
import json
from pathlib import Path

from fmf.reconstruction.common import ROOT

SPLITS = ROOT / "splits" / "splits.json"
PARTS = ("train", "val", "test")


def load_split(path=SPLITS):
    """{"train": [...], "val": [...], "test": [...]}: session keys of each part."""
    sp = json.loads(Path(path).read_text())
    return {part: list(sp[part]) for part in PARTS}
