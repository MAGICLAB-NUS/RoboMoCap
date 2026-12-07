"""Per-session disparity offset of a head stereo pair (default eye pair), from the mocap hand markers.

The eye-pair stereo depth was found too long by a session-dependent factor (session39 ~5%, session5 ~15%,
session76 ~21%), growing with depth: a constant disparity offset, i.e. a small relative rotation of the two eye
cameras since calibration. Hand markers give the true depth: each visible marker is projected into the rectified
left image with the mocap camera pose, and the stereo depth there (20th percentile of a 9x9 window, the near side)
is compared with the marker depth. offset = median(fB / z_mocap - fB / z_stereo); corrected z = fB / (disp + offset).
Frames within --carry-margin-s of a detected carry are skipped (a held object in front of the hands is the nearest
surface there). Hand markers are a weak depth reference (marker on the back of the hand vs the nearest visible
surface): for the front pair they implied -10.7 to -13.4 px, yet stereo on carried boxes with verified mocap meshes
was within 1-3 cm with no offset (2026-10-22, LM28 / LM67), and applying it caused ~26 cm object errors. So the
offset is applied only when small (|offset| <= --max-offset-px) and consistent between the two halves of the take
(<= --max-halves-px); otherwise 0 is written with the reason.

Writes <session>/objects/stereo_calib.json, read by track_session.Tracker.

Usage: python stereo_offset.py <processed_session_dir> [--step 30]
"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

import track_session as ts

MARKERS = ("LHandOut", "RHandOut", "LHandIn", "RHandIn", "LWristOut", "RWristOut")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session", type=Path)
    ap.add_argument("--step", type=int, default=30, help="video frame spacing")
    ap.add_argument("--pair", default="left_eye,right_eye")
    ap.add_argument("--depth-range", type=float, nargs=2, default=(0.25, 1.2))
    ap.add_argument("--max-mad-px", type=float, default=3.0, help="warn above this spread")
    ap.add_argument("--max-offset-px", type=float, default=3.0)
    ap.add_argument("--max-halves-px", type=float, default=1.5)
    ap.add_argument("--carry-margin-s", type=float, default=0.5, help="skip frames this close to a carry; <0 keeps all")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    S = a.session.resolve()
    left, right = a.pair.split(",")
    carries = []
    if a.carry_margin_s >= 0:
        from carries import Hands, model_carries
        hands = Hands(S)
        carries = model_carries(hands, 0.40, gate=hands.carries(0.40, 1.5, 0.3))
    busy = lambda t: any(c[0] - a.carry_margin_s <= t <= c[1] + a.carry_margin_s for c in carries)  # noqa: E731
    rig = ts.StereoRig(device=ts.session_device(S), left=left, right=right, scale=0.5)
    K = rig.K_rect
    T_tc, _ = ts.rig_T_tracker0_cam(S, left)
    Twt = ts.tracker_interp(S)
    Tcr = rig.T_left_rect()
    rd = ts.PairReader(S, left, right)
    sd = ts.StereoDepth(device=a.device)
    m = np.load(S / "mocap.npz")
    names, X, tm = list(m["marker_names"]), m["markers_mm"] / 1000.0, m["t"]
    mk = [names.index(n) for n in MARKERS if n in names]
    fB = float(K[0, 0] * rig.baseline)
    rows = []
    for i in range(0, len(rd.tl), a.step):
        tt = float(rd.tl[i])
        if busy(tt):
            continue
        Tw = Twt(tt)
        pr = rd.get(i) if Tw is not None else None
        if pr is None:
            continue
        Tinv = np.linalg.inv(Tw @ T_tc @ Tcr)
        k = int(np.clip(np.searchsorted(tm, tt), 0, len(tm) - 1))
        q = X[k, mk] @ Tinv[:3, :3].T + Tinv[:3, 3]
        q = q[np.isfinite(q).all(1) & (q[:, 2] > a.depth_range[0]) & (q[:, 2] < a.depth_range[1])]
        if not len(q):
            continue
        uv = (q @ K.T)[:, :2] / q[:, 2:]
        H, W = rig.size[1], rig.size[0]
        inside = (uv[:, 0] >= 10) & (uv[:, 0] < W - 10) & (uv[:, 1] >= 10) & (uv[:, 1] < H - 10)
        if not inside.any():
            continue
        l, r = rig.rectify(*pr)
        z, _ = sd.depth(rig, cv2.cvtColor(l, cv2.COLOR_BGR2RGB), cv2.cvtColor(r, cv2.COLOR_BGR2RGB), max_depth_m=10.0)
        for (u, v), zq in zip(uv[inside].astype(int), q[inside, 2]):
            w = z[v - 4:v + 5, u - 4:u + 5]
            w = w[w > 0]
            if len(w) >= 10:
                rows.append((i, float(zq), float(np.percentile(w, 20))))
    if len(rows) < 30:
        raise SystemExit(f"only {len(rows)} hand-marker samples; cannot estimate the offset")
    r = np.array(rows)
    dd = fB / r[:, 1] - fB / r[:, 2]
    off = float(np.median(dd))
    mad = float(np.median(np.abs(dd - off)))
    half = len(dd) // 2
    halves = [float(np.median(dd[:half])), float(np.median(dd[half:]))]
    rejected = None
    if abs(off) > a.max_offset_px:
        rejected = f"|offset| {abs(off):.2f} px > {a.max_offset_px}"
    elif abs(halves[0] - halves[1]) > a.max_halves_px:
        rejected = f"halves differ by {abs(halves[0] - halves[1]):.2f} px > {a.max_halves_px}"
    measured = off
    if rejected:
        off = 0.0
    zc = fB / (fB / r[:, 2] + off)
    res = dict(session=str(S), pair=a.pair, disp_offset_px=round(off, 3), measured_offset_px=round(measured, 3),
               rejected=rejected, mad_px=round(mad, 3), samples=len(r), halves_px=[round(h, 3) for h in halves],
               depth_ratio_before=round(float(np.median(r[:, 2] / r[:, 1])), 4),
               abs_err_mm_before=round(float(np.median(np.abs(r[:, 2] - r[:, 1]))) * 1000, 1),
               abs_err_mm_after=round(float(np.median(np.abs(zc - r[:, 1]))) * 1000, 1),
               fB_px_m=round(fB, 3), created_utc=datetime.now(timezone.utc).isoformat(), stereo_backend=sd.backend,
               carries_excluded=len(carries), carry_margin_s=a.carry_margin_s)
    out = ts.stereo_calib_path(S, (left, right))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k not in ("session", "created_utc")}))
    if mad > a.max_mad_px:
        print(f"WARNING: offset spread {mad:.2f} px > {a.max_mad_px}: hands rarely in view or moving fast")
    print("wrote", out)


if __name__ == "__main__":
    main()
