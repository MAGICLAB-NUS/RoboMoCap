"""Put every stream of a session on one time base: release raw/ -> <work>/<session>/.

Time is the only thing changed; space stays in the Nokov convention (Y-up mm, rotation to Z-up in meta.json).

* mocap time from the frame index (the Nokov Timestamp column runs ~400 ppm fast)
* rig-to-mocap offset from head-gyro vs Tracker0 angular speed (clipped at 800 deg/s), refined per 20 s
  window; a rate term only when the windows show significant drift (> 3 ms over the take and > 3 SE)
* camera frames: device start tag + PTS + Kalibr timeshift_cam_imu of the headset; where a video has a PTS
  gap, optical flow vs gyro decides whether PTS or nominal frame_index / fps is right
* accelerometer m/s^2 (8192 LSB/g), gyroscope rad/s (65.536 LSB/dps); magnetometer kept as raw counts
* videos are not copied: meta.json points at the release videos/

t = 0 is the first solved Body0 frame. Every stream has its own t array; nothing is resampled.
A solved Body1 (HH takes) is written as mocap_body1.npz on Body0's frames.

    python -m robomocap.sync.run 'actions/locomotion_primitives/P01/*' --jobs 4
    python -m robomocap.sync.run 20260915/P36 --force          # original session names work too
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from .. import paths
import numpy as np

from ..io.calibration import device_info
from ..io.nokov_csv import read_body_csv
from ..io.sensors import ACCEL_LSB_PER_G, CLIP_RAD_S, G, GYRO_LSB_PER_DPS, db_vectors
from ..io.session import Session, discover, file_state, participants
from ..io.trc import read_trc
from ..io.video import ffprobe_json
from .align import CORR_FAIL, estimate_alignment, smoothed_rotations, video_frame_times

SCHEMA_VERSION = 1
Y_UP_TO_Z_UP = [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]]
# Nokov exports labelled 90 Hz that were captured at 120 Hz (2026-09-03, 09-04, 09-24 pm, 09-25 am). Applied
# only when alignment at the fixed rate beats the declared one; alignment then uses smoothed rotations.
RATE_FIX = {90.0: 120.0}
RATE_FIX_SMOOTH_FRAMES = 3.0


def write_body1(s: Session, out: Path, keep: np.ndarray, k0: int, rate: float, flags: list) -> dict | None:
    """Second person (HH takes): Body1 on Body0's frames -> mocap_body1.npz. Most Body1 files are header-only."""
    if s.main_body() == "Body1":  # Body1 is the only person, already written as mocap.npz
        (out / "mocap_body1.npz").unlink(missing_ok=True)
        return None
    p1c, p1t = s.mocap("Body1.csv"), s.mocap("Body1.trc")
    s1 = t1 = None
    if p1c is not None and p1c.stat().st_size > 10_000:
        try:
            s1 = read_body_csv(str(p1c))
            t1 = read_trc(str(p1t)) if p1t is not None else None
        except (ValueError, IndexError, KeyError) as e:
            flags.append(f"Body1 unreadable: {e}")
            s1 = None
    if s1 is None or t1 is None or s1.valid[keep[keep < s1.n_frames]].sum() < 100:
        if p1c is not None and p1c.stat().st_size > 10_000:
            flags.append("Body1 present but not solved or no Body1.trc; skipped")
        (out / "mocap_body1.npz").unlink(missing_ok=True)
        return None
    k1 = keep[(keep < s1.n_frames) & (keep < t1.n_frames)]
    np.savez_compressed(out / "mocap_body1.npz", t=(k1 - k0) / rate, frame_index=k1,
                        segment_names=np.array(s1.segment_names), parents=s1.parents,
                        positions_mm=s1.positions[k1].astype(np.float32),
                        quaternions_xyzw=s1.quaternions[k1].astype(np.float32), valid=s1.valid[k1],
                        source_timestamp_ms=s1.timestamps[k1], marker_names=np.array(t1.marker_names),
                        markers_mm=t1.positions[k1].astype(np.float32), markers_frame_index=k1)
    return {"file": "mocap_body1.npz", "frames": int(len(k1)), "solved_fraction": round(float(s1.valid[k1].mean()), 4),
            "note": "second person (no ego cameras), Body1 of the same take, same time base as mocap.npz"}


def process_session(data_root: str, rel: str, work_root: str, force: bool = False) -> dict:
    data_root, work_root = Path(data_root), Path(work_root)
    s = Session(data_root, rel)
    out = work_root / rel
    res = {"session": rel, "status": "skipped", "reason": ""}
    t0 = time.time()
    if (out / "meta.json").exists() and not force:
        return res | {"status": "exists", "reason": "already synced (use --force)"}

    req = s.required_files()
    states = {r: file_state(p)[0] for r, p in req.items()}
    bad = [f"{r}: {states[r]}" for r in ("mocap_body_csv", "mocap_tracker_csv") if states[r] != "ok"]
    if "ok" not in (states["imu_head_right"], states["imu_head_left"]):
        bad.append(f"head IMU: {states['imu_head_right']}")
    if bad:
        return res | {"reason": "; ".join(bad)}

    dev = s.device()
    calib = device_info(data_root / "calibration", str(dev))
    if not calib.get("cams") or not (data_root / "calibration" / str(dev) / "camera_calibration_server.json").is_file():
        return res | {"reason": f"missing calibration: calibration/{dev} ({calib.get('status')}; needs camera_calibration_server.json)"}

    try:
        seg = read_body_csv(str(req["mocap_body_csv"]))
        tk = read_body_csv(str(req["mocap_tracker_csv"]))
    except (ValueError, IndexError, KeyError) as e:
        return res | {"reason": f"mocap unreadable: {e}"}
    if not seg.valid.any() or tk.valid.sum() < 100:
        return res | {"reason": "Body0 or Tracker0 has no solved frames"}

    gyro_role = "imu_head_right" if states["imu_head_right"] == "ok" else "imu_head_left"
    tg_abs, wg_raw = db_vectors(req[gyro_role], "gyro_data")
    if len(tg_abs) < 1000:
        return res | {"reason": f"{gyro_role} has {len(tg_abs)} gyro samples"}
    g0 = float(tg_abs[0])
    wg = np.deg2rad(wg_raw / GYRO_LSB_PER_DPS)
    w_head = np.clip(np.linalg.norm(wg, axis=1), 0, CLIP_RAD_S)
    al = estimate_alignment(tg_abs - g0, w_head, tk)
    rate_fix = None
    if seg.rate in RATE_FIX and tk.rate == seg.rate:
        # Always compare: a wrong rate can still pass the threshold on a spurious lag.
        declared, fixed = seg.rate, RATE_FIX[seg.rate]
        tk.rate = fixed
        al_fix = estimate_alignment(tg_abs - g0, w_head, smoothed_rotations(tk, RATE_FIX_SMOOTH_FRAMES))
        if al_fix["peak_corr"] >= CORR_FAIL and al_fix["peak_corr"] > al["peak_corr"]:
            rate_fix = {"declared_hz": declared, "used_hz": fixed, "alignment_smoothing_sigma_frames": RATE_FIX_SMOOTH_FRAMES,
                        "peak_corr_at_declared_rate": round(float(al["peak_corr"]), 4),
                        "note": "Nokov header rate wrong (captured at 120 Hz); marker noise elevated in this block"}
            seg.rate, al = fixed, al_fix
        else:
            tk.rate = declared
    if al["peak_corr"] < CORR_FAIL:
        return res | {"reason": f"gyro/Tracker0 correlation {al['peak_corr']:.2f} too low to sync"}

    k0 = int(np.argmax(seg.valid))
    rate = seg.rate

    def dev_to_t(t_dev: np.ndarray) -> np.ndarray:
        rig = np.asarray(t_dev, float) - g0
        return rig + al["offset_s"] + al["rate"] * rig - k0 / rate

    out.mkdir(parents=True, exist_ok=True)
    flags = [f"mocap rate corrected {rate_fix['declared_hz']:g} -> {rate_fix['used_hz']:g} Hz (header wrong)"] if rate_fix else []
    if s.main_body() == "Body1":
        flags.append("single person exported as Body1 (no Body0); used as the main body")

    # --- mocap ---
    n = seg.n_frames
    keep = np.arange(k0, n)
    t_mocap = (keep - k0) / rate
    trc = None
    if states.get("mocap_body_trc") == "ok":
        try:
            trc = read_trc(str(req["mocap_body_trc"]))
        except ValueError as e:
            flags.append(f"Body0.trc unreadable: {e}")
    mocap = dict(t=t_mocap, frame_index=keep, segment_names=np.array(seg.segment_names), parents=seg.parents,
                 positions_mm=seg.positions[keep].astype(np.float32), quaternions_xyzw=seg.quaternions[keep].astype(np.float32),
                 valid=seg.valid[keep], source_timestamp_ms=seg.timestamps[keep])
    if trc is not None:
        if trc.n_frames != n:
            flags.append(f"Body0.trc has {trc.n_frames} frames vs Body0.csv {n}")
        m = min(trc.n_frames, n)
        kk = keep[keep < m]
        mocap.update(marker_names=np.array(trc.marker_names), markers_mm=trc.positions[kk].astype(np.float32),
                     markers_frame_index=kk)
    np.savez_compressed(out / "mocap.npz", **mocap)
    body1 = write_body1(s, out, keep, k0, rate, flags)

    kt = np.arange(k0, tk.n_frames)
    np.savez_compressed(out / "tracker0.npz", t=(kt - k0) / rate, frame_index=kt,
                        position_mm=tk.positions[kt, 0].astype(np.float32),
                        quaternion_xyzw=tk.quaternions[kt, 0].astype(np.float32), valid=tk.valid[kt])

    # --- IMU and magnetometer ---
    sensors = {}
    for name, role in (("imu_head_right", "imu_head_right"), ("imu_head_left", "imu_head_left"),
                       ("imu_wrist_right", "wrist_right_imu"), ("imu_wrist_left", "wrist_left_imu")):
        if states.get(role) != "ok":
            continue
        ta, acc = db_vectors(req[role], "acc_data")
        tgy, gy = db_vectors(req[role], "gyro_data")
        if len(ta) < 2 or len(tgy) < 2:
            flags.append(f"{role} empty")
            continue
        np.savez_compressed(out / f"{name}.npz", t_acc=dev_to_t(ta), acc_m_s2=(acc * G / ACCEL_LSB_PER_G).astype(np.float32),
                            t_gyro=dev_to_t(tgy), gyro_rad_s=np.deg2rad(gy / GYRO_LSB_PER_DPS).astype(np.float32))
        sensors[name] = {"n_acc": len(ta), "n_gyro": len(tgy), "t_start": float(dev_to_t(ta[:1])[0]),
                         "t_end": float(dev_to_t(ta[-1:])[0])}
    for name, role in (("mag_head", "mag_head"), ("mag_wrist_right", "wrist_right_mag"), ("mag_wrist_left", "wrist_left_mag")):
        if states.get(role) != "ok":
            continue
        tm, mm = db_vectors(req[role], "mag_data", "mag_x,mag_y,mag_z")
        if len(tm) < 2:
            flags.append(f"{role} empty")
            continue
        np.savez_compressed(out / f"{name}.npz", t=dev_to_t(tm), mag_counts=mm.astype(np.int32))
        sensors[name] = {"n": len(tm), "t_start": float(dev_to_t(tm[:1])[0]), "t_end": float(dev_to_t(tm[-1:])[0])}

    # --- videos ---
    cams = calib.get("cams", {})
    head_gyro = (tg_abs, np.linalg.norm(wg, axis=1))
    wrist_gyro = {}
    for side in ("left", "right"):
        role = f"wrist_{side}_imu"
        if states.get(role) == "ok":
            t_w, w_w = db_vectors(req[role], "gyro_data")
            if len(t_w) > 1000:
                wrist_gyro[side] = (t_w, np.linalg.norm(np.deg2rad(w_w / GYRO_LSB_PER_DPS), axis=1))
    videos = {}
    for role, p in req.items():
        if not p or p.suffix != ".mp4" or role == "video_third_person":
            continue
        if states.get(role) != "ok":
            if states.get(role) != "missing":
                flags.append(f"{role} {states.get(role)}")
            continue
        cam = role.removeprefix("video_") if role.startswith("video_") else role.replace("_video", "")
        ts = (cams.get(cam) or {}).get("timeshift_s") if role.startswith("video_") else None
        gyro = head_gyro if role.startswith("video_") else wrist_gyro.get(role.split("_")[1])
        rec = video_frame_times(p, gyro, ts)
        if rec is None:
            flags.append(f"{role}: no device start tag or PTS")
            continue
        t_dev = rec.pop("t_device")
        t = dev_to_t(t_dev)
        np.savez_compressed(out / f"video_{cam}.npz", frame_index=np.arange(len(t)), t=t, t_device=t_dev)
        videos[cam] = rec | {"file": str(p.relative_to(s.dir)), "t_start": float(t[0]), "t_end": float(t[-1]),
                             "clock": "device", "calibrated": ts is not None}

    third = req.get("video_third_person")
    if third and states.get("video_third_person") == "ok":
        info = ffprobe_json(third, "-select_streams", "v:0", "-count_packets", "-show_entries",
                            "stream=r_frame_rate,nb_read_packets")
        st = (info or {}).get("streams") or [{}]
        num, den = (st[0].get("r_frame_rate") or "30/1").split("/")
        fps = float(num) / float(den)
        nf = int(st[0].get("nb_read_packets") or 0)
        if nf:
            t = np.arange(nf) / fps - k0 / rate
            np.savez_compressed(out / "video_third_person.npz", frame_index=np.arange(nf), t=t)
            videos["third_person"] = {"file": str(third.relative_to(s.dir)), "frames": nf, "fps": fps,
                                      "clock": "nokov (frame index)", "t_start": float(t[0]), "t_end": float(t[-1])}

    who, who_src = s.participant(set(participants(data_root)) or None)
    meta = {
        "schema_version": SCHEMA_VERSION,
        "session": rel, "source_session": s.source, "session_id": s.session_id, "primitive": s.primitive, "batch": s.batch,
        "participant": who, "participant_source": who_src,
        "device_ids": s.manifest.get("device_ids"),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(), "generated_by": "robomocap.sync.run",
        "time_base": {
            "definition": "t = 0 at the first solved Body0 frame; seconds; each stream has its own t, nothing resampled",
            "mocap_rate_hz": rate, "mocap_rate_fix": rate_fix, "first_solved_frame": k0, "duration_s": float(t_mocap[-1]),
            "mocap_time": "frame_index / rate (Nokov Timestamp column is not a clock; kept as source_timestamp_ms)",
        },
        "alignment": {
            "reference_imu": gyro_role, "model": al["model"],
            "mocap_rel_s": "rig_rel + offset_s + rate * rig_rel, rig_rel = device_time - reference_imu_first_sample",
            "offset_s": round(al["offset_s"], 6), "rate": al["rate"], "global_lag_s": round(al["global_lag_s"], 4),
            "peak_corr": round(al["peak_corr"], 4), "reference_imu_first_sample_s": g0,
            "windows": al.get("windows"),
        },
        "units": {
            "mocap": "millimetres, Nokov world, Y-up (unchanged)", "y_up_to_z_up": Y_UP_TO_Z_UP,
            "acc": "m/s^2 (8192 LSB/g)", "gyro": "rad/s (65.536 LSB/dps)",
            "mag": "raw counts, scale unconfirmed", "quaternions": "xyzw, Nokov global",
        },
        "calibration": {"device": dev, "status": calib.get("status"), "date": calib.get("date")},
        "streams": {"sensors": sensors, "videos": videos, **({"mocap_body1": body1} if body1 else {})},
        "flags": flags,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=float) + "\n")
    return res | {"status": "processed", "reason": "", "seconds": round(time.time() - t0, 1),
                  "offset_s": meta["alignment"]["offset_s"], "peak_corr": meta["alignment"]["peak_corr"],
                  "model": al["model"], "flags": flags}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("patterns", nargs="*", help="release paths or original <date>/<primitive>/<session>, wildcards ok")
    ap.add_argument("--data", type=Path, default=paths.DATA)
    ap.add_argument("--work", type=Path, default=paths.WORK)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    data, work = args.data.resolve(), args.work.resolve()
    rels = discover(data, args.patterns)
    if not rels:
        sys.exit(f"no sessions with raw/ match under {data}")
    print(f"{len(rels)} session(s) -> {work}")
    counts = Counter()
    with cf.ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futs = {pool.submit(process_session, str(data), r, str(work), args.force): r for r in rels}
        for i, f in enumerate(cf.as_completed(futs), 1):
            try:
                r = f.result()
            except Exception as e:  # keep going; record the crash
                r = {"session": futs[f], "status": "error", "reason": f"{type(e).__name__}: {e}"}
            counts[r["status"]] += 1
            if r["status"] == "processed":
                print(f"  [{i}/{len(rels)}] {r['session']:52} ok  offset {r['offset_s']:+.4f}s r={r['peak_corr']:.3f} "
                      f"{r['seconds']}s{'  flags: ' + '; '.join(r['flags']) if r['flags'] else ''}", flush=True)
            else:
                print(f"  [{i}/{len(rels)}] {r['session']:52} {r['status'].upper()}: {r['reason']}", flush=True)
    print(f"done: {dict(counts)}")
    return 1 if counts.get("error") else 0


if __name__ == "__main__":
    raise SystemExit(main())
