"""Per-session blocker check before the pipeline runs on a release session.

Blockers (the session cannot be processed):
* required streams missing or empty: raw/manifest.json, Body csv, Tracker0 csv, a head IMU
* calibration/<device>/ without camera_calibration_server.json, mocap_extrinsic.yaml or a valid Kalibr results.zip
* Body or Tracker0 with too few solved frames
* head-gyro vs Tracker0 angular-speed correlation below CORR_FAIL (cannot be synced)
* participant without a gender in metadata/participants.jsonl (the SMPL-X fit needs it)
Warnings: optional streams missing (Body trc, eye/front videos, wrist sensors), low correlation, rate fix needed.

    python -m robomocap.qc.sanity 'actions/*/P01/*' --report sanity.json      # exit 1 if any session is blocked
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import sys
from pathlib import Path

from .. import paths
import numpy as np

from ..io.calibration import device_info
from ..io.nokov_csv import read_body_csv
from ..io.sensors import CLIP_RAD_S, GYRO_LSB_PER_DPS, db_vectors
from ..io.session import Session, discover, file_state, participants
from ..sync.align import CORR_FAIL, estimate_alignment

CORR_WARN = 0.60
MIN_TRACKER_SOLVED = 100
REQUIRED = ("manifest", "mocap_body_csv", "mocap_tracker_csv")
OPTIONAL = ("mocap_body_trc", "video_left_eye", "video_right_eye", "video_left_front", "video_right_front",
            "wrist_left_imu", "wrist_right_imu")
RATE_FIX = {90.0: 120.0}  # as robomocap.sync.run


def check_session(data_root: str, rel: str, gender_of: dict) -> dict:
    s = Session(Path(data_root), rel)
    blockers, warnings, metrics = [], [], {}
    req = s.required_files()
    states = {r: file_state(p)[0] for r, p in req.items()}
    for r in REQUIRED:
        if states[r] != "ok":
            blockers.append(f"{r}: {states[r]}")
    if "ok" not in (states["imu_head_right"], states["imu_head_left"]):
        blockers.append(f"head IMU: right {states['imu_head_right']}, left {states['imu_head_left']}")
    for r in OPTIONAL:
        if states.get(r) != "ok":
            warnings.append(f"{r}: {states.get(r)}")

    dev = s.device()
    cal = Path(data_root) / "calibration" / str(dev)
    for f in ("camera_calibration_server.json", "mocap_extrinsic.yaml"):
        if not (cal / f).is_file():
            blockers.append(f"missing calibration/{dev}/{f}")
    info = device_info(Path(data_root) / "calibration", str(dev))
    metrics["calibration_status"] = info.get("status")
    if info.get("status") not in ("ok",):
        (warnings if info.get("cams") else blockers).append(f"calibration/{dev}: {info.get('status')}")

    who, _ = s.participant()
    metrics["participant"] = who
    if not (s.manifest.get("participant_gender") or gender_of.get(str(who).lower())):
        blockers.append(f"no gender for participant {who!r} in metadata/participants.jsonl")

    if states["mocap_body_csv"] == "ok" and states["mocap_tracker_csv"] == "ok":
        try:
            seg = read_body_csv(str(req["mocap_body_csv"]))
            tk = read_body_csv(str(req["mocap_tracker_csv"]))
        except (ValueError, IndexError, KeyError) as e:
            blockers.append(f"mocap unreadable: {e}")
            seg = tk = None
        if seg is not None:
            metrics.update(body_solved=round(float(seg.valid.mean()), 4), tracker_solved=int(tk.valid.sum()),
                           mocap_rate_hz=seg.rate)
            if not seg.valid.any():
                blockers.append("Body has no solved frames")
            if tk.valid.sum() < MIN_TRACKER_SOLVED:
                blockers.append(f"Tracker0 has {int(tk.valid.sum())} solved frames")
            role = "imu_head_right" if states["imu_head_right"] == "ok" else "imu_head_left"
            if not blockers and states[role] == "ok":
                tg, wg = db_vectors(req[role], "gyro_data")
                if len(tg) < 1000:
                    blockers.append(f"{role} has {len(tg)} gyro samples")
                else:
                    w = np.clip(np.linalg.norm(np.deg2rad(wg / GYRO_LSB_PER_DPS), axis=1), 0, CLIP_RAD_S)
                    al = estimate_alignment(tg - tg[0], w, tk)
                    peak = al["peak_corr"]
                    if peak < CORR_FAIL and tk.rate in RATE_FIX:  # header-rate fix, as the sync stage tries
                        tk.rate = RATE_FIX[tk.rate]
                        al2 = estimate_alignment(tg - tg[0], w, tk)
                        if al2["peak_corr"] > peak:
                            warnings.append(f"Nokov rate {seg.rate:g} Hz in header, aligns at {tk.rate:g} Hz")
                            al, peak = al2, al2["peak_corr"]
                    metrics.update(peak_corr=round(peak, 4), lag_s=round(al["global_lag_s"], 4),
                                   drift_ms=(al.get("windows") or {}).get("drift_ms_over_take"))
                    if peak < CORR_FAIL:
                        blockers.append(f"gyro/Tracker0 correlation {peak:.2f} < {CORR_FAIL}: cannot sync")
                    elif peak < CORR_WARN:
                        warnings.append(f"gyro/Tracker0 correlation {peak:.2f}")
    return {"session": rel, "source_session": s.source, "device": dev, "ok": not blockers,
            "blockers": blockers, "warnings": warnings, "metrics": metrics}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("patterns", nargs="*", help="release paths or original <date>/<primitive>/<session>, wildcards ok")
    ap.add_argument("--data", type=Path, default=paths.DATA)
    ap.add_argument("--report", type=Path, help="write the per-session results as JSON")
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    data = args.data.resolve()
    rels = discover(data, args.patterns)
    if not rels:
        sys.exit(f"no sessions with raw/ match under {data}")
    gender_of = {k: v.get("gender") for k, v in participants(data).items()}
    rows = []
    with cf.ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futs = {pool.submit(check_session, str(data), r, gender_of): r for r in rels}
        for f in cf.as_completed(futs):
            try:
                r = f.result()
            except Exception as e:  # noqa: BLE001
                r = {"session": futs[f], "ok": False, "blockers": [f"{type(e).__name__}: {e}"], "warnings": [], "metrics": {}}
            rows.append(r)
            print(f"  {r['session']:52} {'ok' if r['ok'] else 'BLOCKED'}  peak {r['metrics'].get('peak_corr')}"
                  + "".join(f"\n      BLOCKER {b}" for b in r["blockers"]), flush=True)
    rows.sort(key=lambda r: r["session"])
    if args.report:
        args.report.write_text(json.dumps({"sessions": rows}, indent=1, default=float) + "\n")
    bad = sum(not r["ok"] for r in rows)
    print(f"{len(rows) - bad} ok, {bad} blocked" + (f"; report {args.report}" if args.report else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
