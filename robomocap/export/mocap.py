"""Export the optical mocap layer (labelled markers + Nokov skeleton) for the public release.

Stage after robomocap.calib.canonical (and robomocap.fit relabel where applied). Reads
<work>/<session>/mocap_zup.npz (and mocap_body1_zup.npz for HH takes), writes per session

    markers{,_body1}.npz   t, frame_index, marker_names, markers_m (F, M, 3), visible (F, M),
                           relabelled (F, M): In/Out swap undone or edge NaN'd by relabel_marker_swaps.py
    skeleton{,_body1}.npz  t, frame_index, joint_names, parents, positions_m (F, J, 3),
                           quaternions_xyzw (F, J, 4) global, valid (F,), offsets_m (J, 3) rest bone offsets

and at the export root markers_def.json, skeleton_def.json, mocap_export_index.json. Everything is in the canonical
frame of meta['canonical'] (Z-up metres, levelled per capture block) on the session timebase (t = 0 at
the first solved Body0 frame), i.e. the same frame and clock as smplx.npz and cameras_zup.npz.

Usage:
    python -m robomocap.export.mocap --jobs 8                # into <work>/<session>/
    python -m robomocap.export.mocap --out /tmp/x 'actions/*/P01/*'
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from .. import paths
import numpy as np
from scipy.spatial.transform import Rotation

from ..io.session import discover

# Nokov joint -> nearest SMPL-X joint. Nominal: joint centres are placed differently by the two models.
SMPLX_OF = {
    "Hips": "pelvis", "Spine": "spine1", "Spine1": None, "Spine2": "spine2", "Spine3": "spine3",
    "Neck": "neck", "Head": "head",
    "LeftShoulder": "left_collar", "LeftArm": "left_shoulder", "LeftForeArm": "left_elbow", "LeftHand": "left_wrist",
    "RightShoulder": "right_collar", "RightArm": "right_shoulder", "RightForeArm": "right_elbow", "RightHand": "right_wrist",
    "LeftUpLeg": "left_hip", "LeftLeg": "left_knee", "LeftFoot": "left_ankle", "LeftToeBase": "left_foot",
    "RightUpLeg": "right_hip", "RightLeg": "right_knee", "RightFoot": "right_ankle", "RightToeBase": "right_foot",
}
# Marker -> body segment it is attached to (side prefix L/R stripped).
MARKER_SEGMENT = {
    "HeadTop": "Head", "HeadFront": "Head", "HeadBack": "Head", "C7": "Neck", "T10": "Spine2", "CLAV": "Spine3",
    "STRN": "Spine3", "ShoulderFront": "Shoulder", "ShoulderBack": "Shoulder", "UArmHigh": "Arm", "Elbow": "Arm",
    "ElbowIn": "Arm", "Forearm": "ForeArm", "WristIn": "ForeArm", "WristOut": "ForeArm", "HandIn": "Hand",
    "HandOut": "Hand", "WaistLFront": "Hips", "WaistLSide": "Hips", "WaistLBack": "Hips", "WaistRFront": "Hips",
    "WaistRSide": "Hips", "WaistRBack": "Hips", "Thigh": "UpLeg", "Knee": "Leg", "KneeIn": "Leg", "Shin": "Leg",
    "AnkleOut": "Foot", "Heel": "Foot", "MT5": "Foot", "MT1": "Foot", "Toe": "ToeBase",
}
SIDE = {"L": "Left", "R": "Right"}
SIDED = {"Shoulder", "Arm", "ForeArm", "Hand", "UpLeg", "Leg", "Foot", "ToeBase"}
RELABELLED = ("HandIn", "HandOut", "WristIn", "WristOut")


def marker_segment(name: str) -> str | None:
    if name in MARKER_SEGMENT:
        return MARKER_SEGMENT[name]
    side, rest = name[:1], name[1:]
    seg = MARKER_SEGMENT.get(rest)
    if not seg or side not in SIDE:
        return None
    return f"{SIDE[side]}{seg}" if seg in SIDED else seg


def rest_offsets(pos: np.ndarray, quat: np.ndarray, parents: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Child position in the parent segment frame, median over valid frames (the BVH OFFSETs, in metres)."""
    off = np.zeros((len(parents), 3), np.float32)
    for j, p in enumerate(parents):
        if p < 0:
            continue
        ok = valid & np.isfinite(quat[:, p]).all(1) & np.isfinite(pos[:, [j, p]]).all((1, 2))
        if ok.any():
            d = Rotation.from_quat(quat[ok, p]).inv().apply(pos[ok, j] - pos[ok, p])
            off[j] = np.median(d, axis=0)
    return off


def relabel_mask(meta: dict, t: np.ndarray, names: list[str]) -> np.ndarray:
    """(F, M) frames where relabel_marker_swaps.py swapped back or NaN'd a marker."""
    out = np.zeros((len(t), len(names)), bool)
    rep = meta.get("marker_relabel") or {}
    m = rep.get("margin_s", 0.0)
    for side, s in (rep.get("sides") or {}).items():
        pre = "L" if side == "left" else "R"
        cols = [names.index(pre + n) for n in RELABELLED if pre + n in names]
        for st in s.get("stretches", []):
            if st.get("applied"):
                span = (t >= t[0] + st["t0"] - m) & (t <= t[0] + st["t1"] + m)
                out[np.ix_(span, cols)] = True
    return out


def export_body(src: Path, dst: Path, suffix: str, meta: dict, prov: dict) -> dict:
    z = np.load(src)
    t, fi = z["t"], z["frame_index"]
    names, parents = [str(n) for n in z["segment_names"]], z["parents"].astype(np.int64)
    pos, quat, valid = z["positions_m"], z["quaternions_xyzw"], z["valid"]
    np.savez_compressed(dst / f"skeleton{suffix}.npz", t=t, frame_index=fi, joint_names=np.array(names),
                        parents=parents, positions_m=pos, quaternions_xyzw=quat, valid=valid,
                        offsets_m=rest_offsets(pos, quat, parents, valid), **prov)
    row = {"frames": int(len(t)), "joints": len(names), "skeleton_valid": round(float(valid.mean()), 4)}
    if "markers_m" in z.files:
        mk = z["markers_m"]
        mn = [str(n) for n in z["marker_names"]]
        vis = np.isfinite(mk).all(-1)
        rel = relabel_mask(meta, t, mn) if not suffix else np.zeros_like(vis)
        np.savez_compressed(dst / f"markers{suffix}.npz", t=t, frame_index=z["markers_frame_index"],
                            marker_names=np.array(mn), markers_m=mk, visible=vis, relabelled=rel, **prov)
        row.update(markers=len(mn), marker_visible=round(float(vis.mean()), 4), relabelled_frames=int(rel.any(1).sum()))
    return row


def export_session(proc_dir: str, out_dir: str, rel: str) -> dict:
    proc_dir = Path(proc_dir)
    meta = json.loads((proc_dir / "meta.json").read_text())
    can = meta.get("canonical")
    if not can or not (proc_dir / "mocap_zup.npz").is_file():
        return {"session": rel, "status": "skipped", "reason": "not canonicalised"}
    dst = Path(out_dir) / rel
    dst.mkdir(parents=True, exist_ok=True)
    prov = dict(frame=np.array(can["frame"]), R_canon_nokov=np.array(can["R_canon_nokov"]),
                capture_block=np.array(can["block"]), mocap_rate_hz=np.array(meta["time_base"]["mocap_rate_hz"]))
    row = {"session": rel, "status": "ok", "duration_s": round(meta["time_base"]["duration_s"], 3),
           "body0": export_body(proc_dir / "mocap_zup.npz", dst, "", meta, prov)}
    if (proc_dir / "mocap_body1_zup.npz").is_file():
        row["body1"] = export_body(proc_dir / "mocap_body1_zup.npz", dst, "_body1", meta, prov)
    return row


def write_defs(out: Path, sample: Path) -> None:
    z = np.load(sample)
    joints, parents = [str(n) for n in z["segment_names"]], z["parents"].tolist()
    (out / "skeleton_def.json").write_text(json.dumps({
        "source": "Nokov solved skeleton (vendor export, BVH/CSV Body0)",
        "rotation": "quaternions_xyzw are global segment orientations in the canonical frame",
        "note": "a few early sessions (20260903) carry an extra Spine4 joint; per-session joint_names are authoritative",
        "joints": [{"name": n, "parent": joints[p] if p >= 0 else None, "smplx": SMPLX_OF.get(n)}
                   for n, p in zip(joints, parents)]}, indent=2) + "\n")
    markers = [str(n) for n in z["marker_names"]]
    (out / "markers_def.json").write_text(json.dumps({
        "source": "Nokov labelled markers (vendor export, TRC Body0)",
        "markers": [{"name": n, "segment": marker_segment(n)} for n in markers]}, indent=2) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("patterns", nargs="*")
    ap.add_argument("--data", type=Path, default=paths.DATA)
    ap.add_argument("--work", type=Path, default=paths.WORK)
    ap.add_argument("--out", type=Path, help="default: --work (files next to mocap_zup.npz)")
    ap.add_argument("--jobs", type=int, default=6)
    args = ap.parse_args()
    data, proc = args.data.resolve(), args.work.resolve()
    out = (args.out or args.work).resolve()
    sessions = [proc / r for r in discover(data, args.patterns) if (proc / r / "meta.json").is_file()]
    print(f"{len(sessions)} session(s) -> {out}")
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    with cf.ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futs = {pool.submit(export_session, str(p), str(out), str(p.relative_to(proc))): p for p in sessions}
        for i, f in enumerate(cf.as_completed(futs), 1):
            try:
                r = f.result()
            except Exception as e:  # noqa: BLE001
                r = {"session": str(futs[f].relative_to(proc)), "status": "error", "reason": f"{type(e).__name__}: {e}"}
            rows.append(r)
            b = r.get("body0", {})
            print(f"  [{i}/{len(sessions)}] {r['session']:60} {r['status']:7} "
                  f"{b.get('frames', '')} fr  vis {b.get('marker_visible', '')}  {r.get('reason', '')}")
    ok = [r for r in rows if r["status"] == "ok"]
    sample = next((proc / r["session"] / "mocap_zup.npz" for r in ok
                   if "marker_names" in np.load(proc / r["session"] / "mocap_zup.npz").files), None)
    if sample:  # sessions with a broken marker TRC have a skeleton only
        write_defs(out, sample)
    # Merge with an existing index so per-session runs accumulate.
    ip = out / "mocap_export_index.json"
    old = {r["session"]: r for r in json.loads(ip.read_text())["sessions"]} if ip.is_file() else {}
    old.update({r["session"]: r for r in rows})
    ip.write_text(json.dumps({"generated_at_utc": datetime.now(timezone.utc).isoformat(),
                              "generated_by": "robomocap.export.mocap",
                              "sessions": sorted(old.values(), key=lambda r: r["session"])}, indent=1) + "\n")
    print(f"\n{len(ok)} exported, {sum(r['status'] == 'skipped' for r in rows)} skipped, "
          f"{sum(r['status'] == 'error' for r in rows)} error(s); "
          f"{sum(r['duration_s'] for r in ok) / 3600:.1f} h")
    return 0


if __name__ == "__main__":
    sys.exit(main())
