"""Optional: vision 6DoF tracking of scanned objects on a head stereo pair (WAPR + SAM2 + Fast-FoundationStereo).

For sessions without mocap rigid bodies of an object. Wraps robomocap/objects/vision/ (ported object_tracking/
tools), run as subprocesses with cwd there, in the WAPR environment (see robomocap/objects/README.md).

Objects: --object (carried, picked up with both hands) and/or --pushed (pushed by a handle, e.g. a trolley) with
--on-pushed "<scan>:<count>" (identical objects riding on it for the whole take). Names as in the release
objects/index.json (an object such as LittleBox, or any track spelling it lists: LittleBox3, bigbox1).

Stages (default: stereo,markers,track,finalize); needs sync, rig (rig_tracker.json), canonical and smplx:
    stereo    stereo_offset.py: per-session eye-stereo disparity offset from the mocap hand markers
              -> <work>/<session>/objects/stereo_calib.json (skipped if present, --force to redo)
    markers   an object with objects/<Object>/poses_mocap.npz (verified mocap poses) is not vision-tracked
              unless --force-vision
    track     carried: track_carries.py (carries from the mocap hands, one WAPR track per carry)
              pushed:  track_pushed.py (pose from the hands on the handle, riders placed once with WAPR)
    finalize  carried: finalize_boxes.py: set-down snapping, box identity -> poses_vision.npz, carries_final.json

Outputs in <work>/<session>/objects/<Object>/: carry_XX/object_track.npz, boxes.npz, carries.json,
poses_vision.npz (T_world_obj [n_box, n_frame, 4, 4] object -> Nokov raw world, Y-up metres; state 0 unknown,
1 resting, 2 carried; one entry per left_eye video frame), carries_final.json.

    python -m robomocap.objects.track actions/locomanipulation/LM47/session_012 --object LittleBox
    python -m robomocap.objects.track <session> --pushed PlatformTrolly --on-pushed BigBox:2
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from .. import paths
from ..io.session import discover

VISION = Path(__file__).resolve().parent / "vision"
STAGES = ("stereo", "markers", "track", "finalize")


def resolve_object(data: Path, name: str) -> tuple[str, Path]:
    """(Object, mesh .ply) from the release objects/index.json; accepts object names, track spellings
    (LittleBox3, bigbox1) and legacy scan names with instance lists ('Box[0, 1, 2]')."""
    idx_p = data / "objects" / "index.json"
    if not idx_p.is_file():
        raise SystemExit(f"no {idx_p}: download the release objects/ folder")
    idx = json.loads(idx_p.read_text())
    key = re.sub(r"\[.*|\.objcap$", "", name).strip()
    low = {k.lower(): k for k in list(idx["objects"]) + list(idx["tracks"])}
    k = low.get(key.lower())
    obj = k if k in idx["objects"] else idx["tracks"].get(k) if k else None
    if not obj:
        raise SystemExit(f"object {name!r} not in {idx_p} ({', '.join(sorted(idx['objects']))})")
    obj = idx["objects"][obj].get("alias_of", obj)
    return obj, data / "objects" / idx["objects"][obj]["mesh_ply"]


def object_count(session: Path, obj: str) -> int | None:
    """Objects of this kind (object_manifest.json if present): recorded rigid bodies, else declared entries."""
    f = session / "object_manifest.json"
    if not f.is_file():
        return None
    entries = [o for o in json.loads(f.read_text())["objects"] if o.get("object") == obj]
    recorded = [o for o in entries if o["source"] == "mocap"]
    return len(recorded) or len([o for o in entries if "doubtful" not in o]) or None


def run(cmd: list, data: Path) -> None:
    cmd = [str(c) for c in cmd]
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=VISION, check=True, env=dict(os.environ, ROBOMOCAP_DATA=str(data)))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session", help="release path or original <date>/<primitive>/<session> (one session)")
    ap.add_argument("--data", type=Path, default=paths.DATA)
    ap.add_argument("--work", type=Path, default=paths.WORK)
    ap.add_argument("--object", help="carried object, e.g. LittleBox, Tray")
    ap.add_argument("--pushed", help="pushed scan (handle at the mesh's -x end), e.g. PlatformTrolly")
    ap.add_argument("--on-pushed", help="'<scan>:<count>' identical objects riding on the pushed one")
    ap.add_argument("--stages", default=",".join(STAGES))
    ap.add_argument("--force-vision", action="store_true", help="track objects that already have poses_mocap.npz")
    ap.add_argument("--out", type=Path, help="carried object output, default <session>/objects/<Object>")
    ap.add_argument("--force", action="store_true", help="re-estimate the stereo offset")
    ap.add_argument("--resume", action="store_true", help="track: reuse finished carry_XX tracks")
    ap.add_argument("--video", action="store_true", help="track: write carry_XX/overlay.mp4")
    ap.add_argument("--pair", default="left_eye,right_eye", help="head stereo pair, e.g. left_front,right_front")
    ap.add_argument("--track-args", default="", help="extra args for track_carries.py / track_pushed.py")
    ap.add_argument("--finalize-args", default="", help="extra args for finalize_boxes.py (e.g. --handover)")
    ap.add_argument("--n-objects", type=int, help="carried object count (default: object_manifest.json if present)")
    a = ap.parse_args()

    data, work = a.data.resolve(), a.work.resolve()
    rels = discover(data, [a.session])
    if len(rels) != 1:
        raise SystemExit(f"{a.session!r} matches {len(rels)} sessions; give exactly one")
    session = work / rels[0]
    for f in ("meta.json", "rig_tracker.json", "mocap_zup.npz"):
        if not (session / f).is_file():
            raise SystemExit(f"missing {session / f}: run sync, rig and canonical first")
    stages = a.stages.split(",")
    if bad := set(stages) - set(STAGES):
        raise SystemExit(f"unknown stages {bad}; choose from {STAGES}")
    if a.on_pushed and not a.pushed:
        raise SystemExit("--on-pushed needs --pushed")
    meshes = {}
    for role, scan in (("carried", a.object), ("pushed", a.pushed), ("rider", (a.on_pushed or "").rsplit(":", 1)[0] or None)):
        if scan:
            meshes[role] = resolve_object(data, scan)
    if not meshes and set(stages) - {"stereo", "markers"}:
        raise SystemExit("give --object and/or --pushed")
    print(f"session {session}", flush=True)
    for role, (obj, mesh) in meshes.items():
        print(f"{role:8} {obj} -> {mesh}", flush=True)
        if not mesh.is_file():
            raise SystemExit(f"missing {mesh}")

    mocap_done = set()
    if "markers" in stages and not a.force_vision:
        mocap_done = {o for o, _ in meshes.values() if (session / "objects" / o / "poses_mocap.npz").is_file()}
        for o in sorted(mocap_done):
            print(f"markers: {o} has verified mocap poses (objects/{o}/poses_mocap.npz); not vision-tracked", flush=True)
    skip = lambda role: meshes[role][0] in mocap_done and (role != "pushed" or "rider" not in meshes or meshes["rider"][0] in mocap_done)
    py = sys.executable
    cal = session / "objects" / ("stereo_calib.json" if a.pair.startswith("left_eye,") else f"stereo_calib_{a.pair.split(',')[0]}.json")
    if "stereo" in stages and (a.force or not cal.is_file()):
        run([py, VISION / "stereo_offset.py", session, "--pair", a.pair], data)
    if "track" in stages and "carried" in meshes and not skip("carried"):
        name, mesh = meshes["carried"]
        out = (a.out or session / "objects" / name).resolve()
        run([py, VISION / "track_carries.py", session, "--mesh", mesh, "--out", out, "--pair", a.pair]
            + (["--resume"] if a.resume else []) + (["--video"] if a.video else []) + a.track_args.split(), data)
    if "track" in stages and "pushed" in meshes and not skip("pushed"):
        cmd = [py, VISION / "track_pushed.py", session, "--mesh", meshes["pushed"][1], "--out", session / "objects",
               "--pair", a.pair]
        if "rider" in meshes:
            cmd += ["--rider-mesh", meshes["rider"][1], "--riders", a.on_pushed.rsplit(":", 1)[1]]
        run(cmd + a.track_args.split(), data)
    if "finalize" in stages and "carried" in meshes and not skip("carried"):
        name, mesh = meshes["carried"]
        out = (a.out or session / "objects" / name).resolve()
        n = a.n_objects or object_count(session, name)
        print(f"finalize: {name} count {n} ({'given' if a.n_objects else 'object_manifest.json' if n else 'unknown: greedy identities'})",
              flush=True)
        run([py, VISION / "finalize_boxes.py", session, "--mesh", mesh, "--out", out]
            + (["--n-objects", str(n)] if n else []) + a.finalize_args.split(), data)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
