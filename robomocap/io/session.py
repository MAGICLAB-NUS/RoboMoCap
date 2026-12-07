"""One recording in the HF release layout, as input to the pipeline.

    actions/<family>/<primitive>/session_NNN/
        raw/manifest.json            vendor manifest (dataset_path = original session name)
        raw/mocap/<Body0|Body1|Tracker0|Object>.{csv,trc,bvh}
        raw/sensors/<robocap|robowrist>_<imu|mag>_<side>.db
        raw/audio.wav
        videos/head_<view>.mp4, wrist_<side>.mp4, third_person.mp4
    calibration/<device>/            headset calibration (Kalibr results.zip, mocap_extrinsic.yaml)
    metadata/participants.jsonl, metadata/session_map.csv

A session is addressed by its release path (``rel``). ``source`` is the original
``<date>/<primitive>/<session>`` name, the key of every per-session table in robomocap/data.
"""

from __future__ import annotations

import csv
import fnmatch
import json
import re
from functools import lru_cache
from pathlib import Path

LFS_MAGIC = b"version https://git-lfs"
HEAD_VIEWS = ("left", "right", "left_front", "right_front", "left_eye", "right_eye")


def file_state(p: Path | None) -> tuple[str, int]:
    """(state, size): ok | pointer | empty | missing. Pointers report the LFS size."""
    if p is None or not p.is_file():
        return "missing", 0
    size = p.stat().st_size
    if size == 0:
        return "empty", 0
    if size < 1024:
        head = p.read_bytes()
        if head.startswith(LFS_MAGIC):
            m = re.search(rb"\nsize (\d+)", head)
            real = int(m.group(1)) if m else 0
            return ("empty" if real == 0 else "pointer"), real
    return "ok", size


class Session:
    def __init__(self, root: Path, rel: str):
        self.root = Path(root)
        self.rel = rel.strip("/")
        self.dir = self.root / self.rel
        self.primitive = self.dir.parent.name
        self.family = self.dir.parent.parent.name
        mf = self.dir / "raw" / "manifest.json"
        self.manifest = json.loads(mf.read_text()) if file_state(mf)[0] == "ok" else {}
        dp = str(self.manifest.get("dataset_path", "")).removeprefix("EgoMotionActions/")
        self.source = dp or source_of(self.root).get(self.rel, self.rel)
        parts = self.source.split("/")
        self.batch = parts[0] if len(parts) == 3 else ""
        self.session_id = parts[-1]

    # ---- files
    def mocap(self, name: str) -> Path | None:
        p = self.dir / "raw" / "mocap" / name
        return p if p.is_file() else None

    def sensor(self, name: str) -> Path | None:
        p = self.dir / "raw" / "sensors" / f"{name}.db"
        return p if p.is_file() else None

    def video(self, name: str) -> Path | None:
        p = self.dir / "videos" / f"{name}.mp4"
        return p if p.is_file() else None

    def main_body(self) -> str:
        """Body0, or Body1 for a single-person take exported under Body1 (no Body0, not an HH take)."""
        if self.mocap("Body0.csv") or self.primitive.startswith("HH"):
            return "Body0"
        return "Body1" if self.mocap("Body1.csv") else "Body0"

    def object_files(self) -> list[Path]:
        """Rigid-body exports of tracked objects (raw/mocap/<Object>.csv)."""
        skip = {"Body0", "Body1", "Tracker0"}
        return [p for p in sorted((self.dir / "raw" / "mocap").glob("*.csv")) if p.stem not in skip]

    def device(self) -> str | None:
        return (self.manifest.get("device_ids") or {}).get("main")

    def participant(self, known: set[str] | None = None) -> tuple[str | None, str | None]:
        """(participant, source): manifest, then the corrections table."""
        from .participants import override_for
        who = (self.manifest.get("mocap_capture") or {}).get("participant")
        src = "manifest" if who else None
        ov = override_for(self.source)
        if ov:
            who, src = ov["participant"], "override"
        if who and known is not None and who.lower() not in known:
            return None, None
        return (who.lower() if who else None), src

    def required_files(self) -> dict[str, Path | None]:
        """Role -> path (None if absent). Role names follow the original pipeline."""
        body = self.main_body()
        req: dict[str, Path | None] = {
            "manifest": self.dir / "raw" / "manifest.json",
            "imu_head_left": self.sensor("robocap_imu_left"),
            "imu_head_right": self.sensor("robocap_imu_right"),
            "mag_head": self.sensor("robocap_mag_middle"),
            "mocap_body_csv": self.mocap(f"{body}.csv"),
            "mocap_body_trc": self.mocap(f"{body}.trc"),
            "mocap_body_bvh": self.mocap(f"{body}.bvh"),
            "mocap_tracker_csv": self.mocap("Tracker0.csv"),
            "mocap_tracker_trc": self.mocap("Tracker0.trc"),
            "video_third_person": self.video("third_person"),
        }
        for v in HEAD_VIEWS:
            req[f"video_{v}"] = self.video(f"head_{v}")
        for side in ("left", "right"):
            req[f"wrist_{side}_video"] = self.video(f"wrist_{side}")
            req[f"wrist_{side}_imu"] = self.sensor(f"robowrist_imu_{side}")
            req[f"wrist_{side}_mag"] = self.sensor(f"robowrist_mag_{side}")
        return req


@lru_cache(None)
def source_of(root: Path) -> dict[str, str]:
    """release path -> original session name, from metadata/session_map.csv."""
    p = Path(root) / "metadata" / "session_map.csv"
    if not p.is_file():
        return {}
    with p.open() as fh:
        return {r["release_path"]: r["source_session"] for r in csv.DictReader(fh)}


def discover(root: Path, patterns: list[str] | None = None) -> list[str]:
    """Release paths of sessions with a raw/ folder. Patterns match the release path or the original name."""
    root = Path(root)
    rels = sorted(str(p.parent.relative_to(root)) for p in root.glob("actions/*/*/session_*/raw"))
    if not patterns:
        return rels
    src = source_of(root)
    pats = [p.strip("/") for p in patterns]

    def hit(rel: str) -> bool:
        names = (rel, src.get(rel, ""))
        return any(fnmatch.fnmatch(n, p) or fnmatch.fnmatch(n, p + "/*") for n in names if n for p in pats)
    return [r for r in rels if hit(r)]


def participants(root: Path) -> dict[str, dict]:
    p = Path(root) / "metadata" / "participants.jsonl"
    if not p.is_file():
        return {}
    rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    return {str(r.get("participant", "")).lower(): r for r in rows}
