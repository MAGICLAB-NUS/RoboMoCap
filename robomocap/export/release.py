"""Write the release folder (Hugging Face layout) from <work> + the input release.

Large files are linked: raw/, videos/, calibration/ and objects/ from the input release (hardlink on the same
filesystem, else symlink, or --copy); motion/camera/scene files from <work>. Small files are new: merged npz
(IMU, mag, rig, frame timestamps), cleaned meta.json, annotations.json and the metadata/ tables.

    <out>/
      metadata/  sessions.parquet  session_map.csv  participants.jsonl  primitives.json
                 collection_sites.json  splits/{train,val,test}.txt  definitions/
      calibration/  objects/
      actions/<family>/<primitive>/session_NNN/
          meta.json  [annotations.json]
          motions/  smplx.npz  markers.npz  skeleton.npz  head_rig.npz
                    [smplx_body1.npz markers_body1.npz skeleton_body1.npz]  (HH takes)
                    [hands_mano.npz] [objects.npz object_markers.npz objects.json]
          sensors/  head_imu.npz  wrist_imu.npz  head_mag.npz  wrist_mag.npz
          cameras/  poses.npz  [slam.npz gsi_online_calibration.json]
          videos/   head_*.mp4  wrist_*.mp4  third_person.mp4  frame_timestamps.npz
          scene/    views.npz  infer.json
          raw/      manifest.json  audio.wav  mocap/<Body0|Tracker0|Object>.{bvh,csv,trc}  sensors/*.db

Session paths, numbering (session_map.csv) and splits are taken from the input release. A build report is
written next to the output folder (<out>_build.json).

    python -m robomocap.scripts.build_release --dry-run 'actions/*/P01/*'
    python -m robomocap.scripts.build_release --jobs 16
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import json
import os
import re
import shutil
import sys
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

from .. import paths
import numpy as np

from ..io.session import discover, source_of

FAMILIES = {  # prefix -> (folder, display name)
    "P": ("locomotion_primitives", "Locomotion Primitives"),
    "L": ("locomotion_primitives", "Locomotion Primitives"),  # early name for P (20260901-02)
    "D": ("locomotion_posture_dynamics", "Locomotion Posture and Dynamics"),
    "LM": ("locomanipulation", "LocoManipulation"),
    "SM": ("static_manipulation", "Static Manipulation"),
    "LH": ("long_horizon_composite", "Long-Horizon Composite"),
    "DR": ("dynamic_recovery", "Dynamic and Recovery"),
    "HH": ("human_human_locomanipulation", "Human-Human LocoManipulation"),
    "EC": ("environment_coupled_wholebody", "Environment-Coupled Whole-Body"),
}

LINKS = {  # <work> file -> release path
    "smplx.npz": "motions/smplx.npz",
    "smplx_body1.npz": "motions/smplx_body1.npz",
    "markers.npz": "motions/markers.npz",
    "skeleton.npz": "motions/skeleton.npz",
    "markers_body1.npz": "motions/markers_body1.npz",
    "skeleton_body1.npz": "motions/skeleton_body1.npz",
    "gsi_hand/hands_mano.npz": "motions/hands_mano.npz",
    "gsi_hand/slam.npz": "cameras/slam.npz",
    "gsi_hand/gsi/calibration/online_calibration.json": "cameras/gsi_online_calibration.json",
    "cameras_zup.npz": "cameras/poses.npz",
    "mag_head.npz": "sensors/head_mag.npz",
    "scene/views.npz": "scene/views.npz",
    "scene/infer.json": "scene/infer.json",
    "objects.npz": "motions/objects.npz",
    "object_markers.npz": "motions/object_markers.npz",
    "objects.json": "motions/objects.json",
}
VIDEO_STREAMS = {  # <work> video_<stream>.npz -> release video name
    "left": "head_left", "right": "head_right", "left_front": "head_left_front", "right_front": "head_right_front",
    "left_eye": "head_left_eye", "right_eye": "head_right_eye", "wrist_left": "wrist_left",
    "wrist_right": "wrist_right", "third_person": "third_person",
}
MERGES = {  # release path -> {key prefix: <work> file}
    "motions/head_rig.npz": {"rig": "rig_zup.npz", "tracker": "tracker0_zup.npz"},
    "sensors/head_imu.npz": {"left": "imu_head_left.npz", "right": "imu_head_right.npz"},
    "sensors/wrist_imu.npz": {"left": "imu_wrist_left.npz", "right": "imu_wrist_right.npz"},
    "sensors/wrist_mag.npz": {"left": "mag_wrist_left.npz", "right": "mag_wrist_right.npz"},
    "videos/frame_timestamps.npz": {name: f"video_{s}.npz" for s, name in VIDEO_STREAMS.items()},
}
REQUIRED = ("motions/smplx.npz", "motions/markers.npz", "motions/skeleton.npz", "cameras/poses.npz",
            "videos/head_left.mp4")
MOCAP_QC = ("skeleton_valid", "marker_visible", "relabelled_frames")  # from mocap_export_index.json
META_DROP = {"source", "backup", "video_mode", "report"}


@lru_cache(None)
def instructions(data: str) -> dict:
    """primitive -> participant instruction, from the input metadata/primitives.json."""
    p = Path(data) / "metadata" / "primitives.json"
    return {r["primitive"]: r.get("instruction") for r in json.loads(p.read_text())["primitives"]} if p.is_file() else {}


def instruction(data: str, primitive: str) -> str | None:
    """Participant instruction of a primitive ID; early L ids are the later P ids."""
    ins = instructions(data)
    if primitive in ins:
        return ins[primitive]
    return ins.get("P" + primitive[1:]) if re.fullmatch(r"L\d+", primitive) else None


def release_annotations(data: str, src_ann: Path, meta: dict, primitive: str) -> dict | None:
    """Input annotations.json with t_start / t_end recomputed on this run's time base (video t_start)."""
    if not src_ann.is_file():
        return None
    a = json.loads(src_ann.read_text())
    vids = sub(meta, "streams").get("videos") or {}
    t0 = {}
    for s in a.get("segments", []):
        v = s.get("video")
        s["video_t_start"] = t0[s["id"]] = (vids.get(v) or {}).get("t_start") if v else None
    for e in a.get("episodes", []):
        off = t0.get(e.get("segment"))
        e["t_start"] = round(e["start_s"] + off, 4) if off is not None else None
        e["t_end"] = round(e["end_s"] + off, 4) if off is not None else None
        e["instruction"] = instruction(data, e.get("action") or "")
    a["instruction"] = instruction(data, primitive)
    return a


def family_of(primitive: str) -> str | None:
    m = re.match(r"[A-Z]+", primitive)
    return m.group() if m and m.group() in FAMILIES else None


def sub(meta: dict, key: str) -> dict:
    v = meta.get(key)
    return v if isinstance(v, dict) else {}


# ---------------------------------------------------------------- file ops

def place(src: Path, dst: Path, mode: str) -> None:
    """hardlink (fallback symlink across filesystems), symlink or copy; idempotent."""
    src = Path(os.path.realpath(src))
    if dst.exists() or dst.is_symlink():
        if dst.exists() and os.path.samefile(src, dst) and (mode != "copy" or not dst.is_symlink()):
            return
        dst.unlink()
    dst.parent.mkdir(parents=True, exist_ok=True)
    if mode == "copy":
        shutil.copy2(src, dst)
        return
    if mode == "link":
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    os.symlink(src, dst)


def merge_npz(parts: dict, dst: Path) -> None:
    newest = max(p.stat().st_mtime for p in parts.values())
    if dst.is_file() and not dst.is_symlink() and dst.stat().st_mtime >= newest:
        return
    out = {}
    for prefix, p in parts.items():
        with np.load(p, allow_pickle=False) as z:
            out.update({f"{prefix}_{k}": z[k] for k in z.files})
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp.npz")
    np.savez_compressed(tmp, **out)
    os.replace(tmp, dst)


def is_lfs_pointer(p: Path) -> bool:
    if p.stat().st_size > 1024:
        return False
    with p.open("rb") as f:
        return f.read(40).startswith(b"version https://git-lfs")


def clean_meta(o):
    if isinstance(o, dict):
        return {k: clean_meta(v) for k, v in o.items() if k not in META_DROP}
    if isinstance(o, list):
        return [clean_meta(v) for v in o]
    if isinstance(o, str) and o.startswith("/"):
        return None
    return o


# ---------------------------------------------------------------- per session

def plan_session(data: Path, work: Path, rel: str) -> tuple[list, list]:
    """Ops (kind, src, dst) for one session, dst relative to the session folder, plus issues."""
    src, isrc = work / rel, data / rel
    ops, issues = [], []
    for f, dst in LINKS.items():
        if (src / f).is_file():
            ops.append(("link", src / f, dst))
    for p in sorted((isrc / "videos").glob("*.mp4")):
        ops.append(("link", p, f"videos/{p.name}"))
    for dst, parts in MERGES.items():
        have = {k: src / f for k, f in parts.items() if (src / f).is_file()}
        if have:
            ops.append(("merge", have, dst))
    if not (isrc / "raw").is_dir():
        issues.append("input raw/ folder missing")
    for p in sorted((isrc / "raw").rglob("*")):
        if p.is_file():
            ops.append(("link", p, p.relative_to(isrc).as_posix()))
    pointers = [o for o in ops if o[0] == "link" and is_lfs_pointer(o[1])]
    issues += [f"LFS pointer, not fetched: {d}" for _, _, d in pointers]
    ops = [o for o in ops if o not in pointers]
    return ops, issues


def row_for(meta: dict, rel: str, files: set, src: Path, data: Path) -> dict:
    source = meta.get("source_session") or source_of(data).get(rel) or rel
    parts = source.split("/")
    prim = rel.split("/")[-2]
    fam = family_of(prim)
    oj = src / "objects.json"
    objs = [i["name"] for i in json.loads(oj.read_text())["instances"]] if oj.is_file() else []
    tb, al = sub(meta, "time_base"), sub(meta, "alignment")
    return dict(
        release_path=rel, family=FAMILIES[fam][0] if fam else rel.split("/")[1], family_prefix=fam, primitive=prim,
        source_session=source, source_session_id=parts[-1], batch=parts[0] if len(parts) == 3 else "",
        participant=meta.get("participant"),
        gender=sub(meta, "smplx").get("gender"), duration_s=tb.get("duration_s"),
        mocap_rate_hz=tb.get("mocap_rate_hz"), sync_peak_corr=al.get("peak_corr"),
        device=sub(meta, "calibration").get("device"),
        n_people=2 if "motions/skeleton_body1.npz" in files else 1,
        objects=sorted(o if isinstance(o, str) else str(o.get("name", o)) for o in objs),
        has_smplx="motions/smplx.npz" in files, has_hands="motions/hands_mano.npz" in files,
        has_slam="cameras/slam.npz" in files,
        has_object_poses="motions/objects.npz" in files,
        has_scene="scene/views.npz" in files, has_audio="raw/audio.wav" in files,
        videos=sorted(Path(f).stem for f in files if f.endswith(".mp4")),
        flags=[str(f) for f in meta.get("flags", [])],
        sanity=sub(meta, "sanity").get("verdict"),
    )


def build_session(task: dict) -> dict:
    data, work, out, rel, mode = Path(task["data"]), Path(task["work"]), Path(task["out"]), task["rel"], task["mode"]
    src = work / rel
    meta = json.loads((src / "meta.json").read_text())
    ops, issues = plan_session(data, work, rel)
    prim = rel.split("/")[-2]
    ann = release_annotations(str(data), data / rel / "annotations.json", meta, prim)
    files = {o[2] for o in ops} | {"meta.json"} | ({"annotations.json"} if ann else set())
    missing = [f for f in REQUIRED if f not in files]
    row = row_for(meta, rel, files, src, data)
    row.update(n_files=len(files), missing=missing, issues=issues, has_annotation=ann is not None,
               n_episodes=len(ann.get("episodes", [])) if ann else 0)
    if instruction(str(data), prim) is None:
        issues.append(f"no participant instruction for {prim}")
    if task["dry_run"]:
        row["ops"] = [(k, str(s) if k == "link" else {p: str(v) for p, v in s.items()}, d) for k, s, d in ops]
        return row
    dst = out / rel
    for kind, s, d in ops:
        if kind == "link":
            place(s, dst / d, mode)
        else:
            merge_npz(s, dst / d)
    for p in sorted(dst.rglob("*"), reverse=True):  # drop files no longer in the plan
        rp = p.relative_to(dst).as_posix()
        if (p.is_file() or p.is_symlink()) and rp not in files:
            p.unlink()
        elif p.is_dir() and not any(p.iterdir()):
            p.rmdir()
    m = clean_meta(meta)
    m["release"] = {k: row[k] for k in ("release_path", "family", "primitive", "source_session")}
    m["task"] = {"primitive": prim, "instruction": instruction(str(data), prim)}
    if (src / "objects.json").is_file():
        m["objects"] = [{k: i[k] for k in ("name", "object_type", "source", "pose_frame")}
                        for i in json.loads((src / "objects.json").read_text())["instances"]]
    (dst / "meta.json").write_text(json.dumps(m, indent=1) + "\n")
    if ann:
        (dst / "annotations.json").write_text(json.dumps(ann, indent=1, ensure_ascii=False) + "\n")
    return row


# ---------------------------------------------------------------- dataset-level

def load_sessions(data: Path, work: Path, patterns: list[str]) -> tuple[list[str], list[dict]]:
    rels, skipped = [], []
    for rel in discover(data, patterns):
        if not family_of(rel.split("/")[-2]):
            skipped.append({"release_path": rel, "reason": "unknown family prefix"})
        elif not (work / rel / "meta.json").is_file():
            skipped.append({"release_path": rel, "reason": "not processed (no meta.json in work)"})
        elif not any((work / rel / f).is_file() for f in ("smplx.npz", "markers.npz")):
            skipped.append({"release_path": rel, "reason": "no motion data (no smplx, no markers)"})
        else:
            rels.append(rel)
    return sorted(rels), skipped


def input_splits(data: Path) -> dict[str, str]:
    out = {}
    for k in ("train", "val", "test"):
        p = data / "metadata" / "splits" / f"{k}.txt"
        if p.is_file():
            out.update({ln.strip(): k for ln in p.read_text().splitlines() if ln.strip()})
    return out


def write_metadata(out: Path, data: Path, work: Path, rows: list[dict], mode: str) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    md = out / "metadata"
    (md / "splits").mkdir(parents=True, exist_ok=True)
    sp = input_splits(data)
    qc_path = work / "mocap_export_index.json"
    qc = {r["session"]: r.get("body0", {}) for r in json.loads(qc_path.read_text())["sessions"]} if qc_path.is_file() else {}
    for r in rows:
        r["split"] = sp.get(r["release_path"], "excluded")  # input splits; sessions in none are excluded
        r.update({k: qc.get(r["release_path"], {}).get(k) for k in MOCAP_QC})
    rows = sorted(rows, key=lambda r: r["release_path"])
    keep = [k for k in rows[0] if k not in ("issues", "missing", "n_files", "ops")]
    pq.write_table(pa.Table.from_pylist([{k: r[k] for k in keep} for r in rows]), md / "sessions.parquet")
    for k in ("train", "val", "test"):
        (md / "splits" / f"{k}.txt").write_text("".join(f"{r['release_path']}\n" for r in rows if r["split"] == k))
    src = source_of(data)
    built = {r["release_path"] for r in rows}
    with (md / "session_map.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["release_path", "source_session"])
        w.writerows((rp, src[rp]) for rp in sorted(src) if rp in built)
    prims: dict[str, dict] = {}
    for r in rows:
        p = prims.setdefault(r["primitive"], dict(primitive=r["primitive"], family=r["family"],
                                                  instruction=instruction(str(data), r["primitive"]), sessions=0, hours=0.0))
        p["sessions"] += 1
        p["hours"] += (r["duration_s"] or 0) / 3600
    for p in prims.values():
        p["hours"] = round(p["hours"], 3)
    (md / "primitives.json").write_text(json.dumps({
        "families": [dict(prefix=k, folder=f, name=n) for k, (f, n) in FAMILIES.items()],
        "primitives": sorted(prims.values(), key=lambda p: p["primitive"])}, indent=1) + "\n")
    for f in ("participants.jsonl", "collection_sites.json"):
        if (data / "metadata" / f).is_file():
            place(data / "metadata" / f, md / f, mode)
    defs = md / "definitions"
    defs.mkdir(parents=True, exist_ok=True)
    for name in ("skeleton", "markers"):  # written by robomocap.export.mocap, else the input's
        p = work / f"{name}_def.json"
        p = p if p.is_file() else data / "metadata" / "definitions" / f"{name}.json"
        if p.is_file():
            place(p, defs / f"{name}.json", mode)
    (defs / "conventions.md").write_text(CONVENTIONS)
    (defs / "objects.md").write_text(OBJECTS_MD)


def link_tree(src: Path, dst: Path, mode: str) -> int:
    n = 0
    for p in sorted(src.rglob("*")):
        if p.is_file() and not is_lfs_pointer(p):
            place(p, dst / p.relative_to(src), mode)
            n += 1
    return n


def write_assets(out: Path, data: Path, work: Path, mode: str) -> dict:
    n_obj = link_tree(data / "objects", out / "objects", mode)
    for p in sorted((work / "objects").glob("*/markers.json")):  # robomocap.export.objects calibrate
        place(p, out / "objects" / p.parent.name / "markers.json", "copy")
    n_cal = link_tree(data / "calibration", out / "calibration", mode)
    return {"objects_files": n_obj, "calibration_files": n_cal}


OBJECTS_MD = """# Object poses

Per session, `motions/objects.npz` holds every object instance on the body grid (same `t` / `frame_index` as
`smplx.npz` and `markers.npz`, 120 Hz), in the world frame (canonical Z-up metres).

| key | shape | meaning |
|---|---|---|
| `names` | (n,) | instance: `BigBox0`, `LittleBox3`, `Table0`; vision instances `<Object>#1`, `#2`, ... |
| `object_type` | (n,) | object type; meshes and scans in `objects/<Object>/` |
| `mesh` | (n,) | mesh path from the release root (`objects/BigBox/bigbox.ply`), empty without a mesh pose |
| `pose_frame` | (n,) | `mesh`: pose of the scanned mesh. `rigid_body`: Nokov rigid-body frame (no mesh, e.g. Table, or no marker calibration for that object copy) |
| `source` | (n,) | `mocap` (object markers) or `vision` (sessions without object markers) |
| `T_world_obj` | (n, T, 4, 4) | pose_frame -> world; NaN where not valid |
| `valid` | (n, T) | usable pose |
| `quality` | (n, T) | 1 mocap verified (>= 3 markers agree with the pose), 2 mocap unverified (< 3 markers seen, none contradicts), 3 vision tracked, 4 vision rest fit, 5 vision bridged (moved with the hand or previous pose kept) |
| `motion` | (n, T) | 0 unknown, 1 resting, 2 moving (centre speed over 0.1 s > 0.05 m/s, dilated 0.25 s) |
| `held_by` | (n, T) | 0 none, 1 left, 2 right, 3 both hands (carries detected from the hand markers) |
| `T_rb_obj` | (n, 4, 4) | mocap mesh instances: Nokov rigid-body frame -> mesh frame |
| `calib_rms_mm` | (n,) | marker-to-mesh calibration residual |

Mesh poses from mocap: each physical object copy has its marker positions in the mesh frame
(`objects/<Object>/markers.json`, fitted at rest, upright on the floor), matched to the session's marker layout.
`T_world_obj = T_world_rb @ T_rb_obj`. Copies whose marker layout has no reliable calibration ship in the
rigid-body frame only (`pose_frame = rigid_body`): position, orientation and motion are measured, but the mesh is
not aligned. In this release that includes the `LittleBox1` marker layout (markers on a tilted plane, no unique
upright fit), `BigBox2` (too few rest windows), all `OpenBox` and `LowStep` copies, and objects without a mesh
(`Table`, `Desk`, `HighRack`).

`motions/object_markers.npz` (mocap sessions): raw object marker trajectories in the world frame, `markers_m`
(n, T, k, 3) with NaN where unseen, `marker_names`, `template_m` (markers in the rigid-body frame) and `consistent`
(marker agrees with the pose). The vendor files are in `raw/mocap/<Object>.{csv,trc}` (millimetres, Y-up).

`motions/objects.json`: per instance source, calibration, valid / verified / moving percentages; `absent` lists
mocap rigid bodies with under 1 s of valid pose (defined in the capture software but the object was not in the
take), which are left out of the npz files; and how the
session's object list was decided (object markers, or for sessions without them the objects recorded in other
takes of the same primitive, with hand separation deciding BigBox vs LittleBox where those takes differ).

Vision poses (sessions without object markers) come from model-based tracking in the head front stereo pair,
anchored at fitted rest poses, at 30 Hz interpolated onto the body grid. Treat quality 5 as a guess.
"""

CONVENTIONS = """# Conventions

- World frame: Z-up, metres, levelled per Nokov capture block; z = 0 at the Nokov origin.
  Per-session details in `meta.json` under `canonical`.
- Time: seconds, t = 0 at the first solved Body0 frame. Every stream keeps its own `t`; nothing is resampled.
- Quaternions: xyzw, global orientation in the world frame.
- Poses: 4x4 homogeneous `T_world_<x>` maps points from frame <x> into the world frame.
- `valid` masks mark frames with a usable value; invalid frames may hold NaN.
- Merged npz files prefix keys by source: `left_`, `right_`, `rig_`, `tracker_`, or the video name
  (`head_left_t`, `wrist_right_frame_index`, ...).
- Objects: `motions/objects.npz` (all object instances on the body grid), see `objects.md`.
- Hands: `motions/smplx.npz` carries finger articulation from GSI hand tracking on the mocap body wrist
  (`hand_observed`, `hand_quality_deg`). `motions/hands_mano.npz` is the hand tracking alone at 30 Hz: native MANO
  per side (flat_hand_mean=True, axis-angle), 21 joints in the world and in the left_front OpenCV camera frame, placed
  with the mocap head pose; `usable` and `body_consistent` (wrist within 100 mm / 30 deg of SMPL-X) masks. Its
  `convention` key has the details.
- SLAM: `cameras/slam.npz` is GSI's visual-inertial SLAM of the left_front camera as delivered (`T_slam_cam`) and
  rigidly aligned to the world (`T_world_slam`, `T_world_cam`), with ATE against the mocap head in `metrics_json`.
- `raw/` holds vendor files unchanged: Nokov exports (bvh/csv/trc, millimetres, Y-up) and device sqlite (.db).
"""



def run(args) -> int:
    data, work, out = args.data.resolve(), args.work.resolve(), args.out.resolve()
    report_path = out.with_name(out.name + "_build.json")
    rels, skipped = load_sessions(data, work, args.patterns)
    if args.limit:
        rels = rels[:: max(1, len(rels) // args.limit)][: args.limit]
    mode = "copy" if args.copy else "symlink" if args.symlink else "link"
    print(f"{len(rels)} releasable, {len(skipped)} skipped -> {out} (files: {mode})")
    tasks = [dict(data=str(data), work=str(work), out=str(out), rel=r, mode=mode, dry_run=args.dry_run) for r in rels]
    rows = []
    with cf.ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futs = {pool.submit(build_session, t): t for t in tasks}
        for i, f in enumerate(cf.as_completed(futs), 1):
            t = futs[f]
            try:
                r = f.result()
            except Exception as e:  # noqa: BLE001
                r = {"release_path": t["rel"], "source_session": "", "error": f"{type(e).__name__}: {e}"}
            rows.append(r)
            note = r.get("error") or "; ".join(r.get("issues", []) + [f"missing {m}" for m in r.get("missing", [])])
            print(f"  [{i}/{len(tasks)}] {r['release_path']:52} {r.get('n_files', ''):>3} files  {note}")

    if args.dry_run:
        for r in sorted(rows, key=lambda r: r["release_path"])[:2]:
            print(f"\n{r['release_path']}  ({r.get('source_session')})")
            for kind, s, d in r.get("ops", []):
                srcs = [s] if kind == "link" else list(s.values())
                print(f"  {kind:5} {d:36} <- {', '.join(Path(x).name for x in srcs)}")
        return 0

    prev = json.loads(report_path.read_text())["sessions"] if report_path.is_file() else {}
    prev.update({r["release_path"]: r for r in rows})
    ok = [r for r in prev.values() if "error" not in r]
    assets = write_assets(out, data, work, mode)
    if ok:
        write_metadata(out, data, work, [dict(r) for r in ok], mode)
    report_path.write_text(json.dumps({
        "generated_at_utc": datetime.now(timezone.utc).isoformat(), "generated_by": "robomocap.scripts.build_release",
        "release": str(out), "input": str(data), "assets": assets, "skipped": skipped, "sessions": prev}, indent=1) + "\n")
    errs = [r for r in prev.values() if "error" in r]
    miss = [r for r in ok if r["missing"]]
    print(f"\n{len(ok)} sessions in release ({sum(r['duration_s'] or 0 for r in ok) / 3600:.1f} h), "
          f"{len(errs)} error(s), {len(miss)} missing a required stream, {len(skipped)} skipped; "
          f"{sum(r['n_files'] for r in ok)} session files\nreport: {report_path}")
    return 1 if errs else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("patterns", nargs="*", help="release paths or original <date>/<primitive>/<session>, wildcards ok")
    ap.add_argument("--data", type=Path, default=paths.DATA, help="input release")
    ap.add_argument("--work", type=Path, default=paths.WORK)
    ap.add_argument("--out", type=Path, default=paths.OUT)
    ap.add_argument("--limit", type=int, help="first N sessions (spread over primitives)")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--dry-run", action="store_true", help="print the plan, write nothing")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--copy", action="store_true", help="copy large files instead of linking")
    g.add_argument("--symlink", action="store_true", help="symlink instead of hardlink")
    return run(ap.parse_args())


if __name__ == "__main__":
    sys.exit(main())
