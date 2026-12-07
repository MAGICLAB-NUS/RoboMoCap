"""Track a pushed object (e.g. a platform trolley) from the mocap hands, plus objects riding on it.

Pushed object: while both hands hold its handle bar, it stands on the floor and its pose has 3 DoF, all given by the
hands: heading perpendicular to the hand line (away from the body), handle bar at the hand midpoint. Frames whose
grip is unreliable (hands at different heights, separation outside --sep-range, hands off the bar height) are
dropped, heading is smoothed, and when the handle is released the object stays at its last pose.
WAPR alone fails on a mostly occluded, thin-structured trolley (tilts of 10-60 deg), so it is not used for it.

Riders (e.g. boxes on the platform): a constant pose relative to the pushed object, estimated with WAPR on keyframes
(eye stereo) from priors on the platform, gated (upright, base on the platform, inside it), clustered into --riders
instances; each cluster median is snapped upright onto the platform top.

Mesh frames are Z-up with the base at z = 0 (convert_usdz.py); the pushed mesh's handle bar is at --bar (x, y, z).
Outputs (same layout as finalize_boxes.py, Nokov raw world Y-up metres, index = left_eye video frame):
    <out>/<pushed name>/poses_vision.npz  state 2 while held, 1 at rest
    <out>/<rider name>/poses_vision.npz   state 1 (riding)
    (<name> = the mesh folder name, e.g. PlatformTrolly)
    <out>/pushed.json                     grip statistics, rider relative poses

Usage:
    python track_pushed.py <session> --mesh <3dobjs>/PlatformTrolly/platformtrolly.ply \
        --rider-mesh <3dobjs>/BigBox/bigbox.ply --riders 2 --out <session>/objects
"""
import argparse
import json
from pathlib import Path

import numpy as np
import trimesh
from scipy.ndimage import median_filter

from carries import Hands

UP = np.array([0.0, 1.0, 0.0])  # Nokov raw frame is Y-up


def planar_T(x, z, yaw):
    """Object pose on the floor (Y-up world): mesh z -> world up, mesh x -> heading yaw (about world up)."""
    xw = np.array([np.cos(yaw), 0.0, -np.sin(yaw)])
    yw = np.cross(UP, xw)
    T = np.eye(4)
    T[:3, :3] = np.c_[xw, yw, UP]
    T[:3, 3] = [x, 0.0, z]
    return T


def heading(T):
    return float(np.arctan2(-T[2, 0], T[0, 0]))


def hand_poses(hands, t, bar, a):
    """Per video frame: (x, z, yaw) of the pushed object from the hands, and the grip mask."""
    L = np.array([hands.at(float(ti))["L"] for ti in t])
    R = np.array([hands.at(float(ti))["R"] for ti in t])
    y = L - R
    y[:, 1] = 0
    ny = np.linalg.norm(y, axis=1)
    y /= np.where(ny > 0, ny, 1)[:, None]
    x = np.cross(y, UP)
    yaw = np.arctan2(-x[:, 2], x[:, 0])
    m = (L + R) / 2
    # origin = hand midpoint - R @ bar (horizontal part); R columns x, y, up
    org = m - x * bar[0] - y * bar[1]
    sep = np.linalg.norm(L - R, axis=1)
    hy = m[:, 1]
    grip_h = np.nanmedian(hy)
    ok = (np.isfinite(L).all(1) & np.isfinite(R).all(1) & (np.abs(L[:, 1] - R[:, 1]) < a.max_dh_m)
          & (sep > a.sep_range[0]) & (sep < a.sep_range[1]) & (np.abs(hy - grip_h) < a.max_dgrip_m))
    k = int(a.smooth_s * 30) | 1
    ok = median_filter(ok.astype(np.uint8), size=k).astype(bool) & ok
    yaw_u = np.unwrap(np.where(ok, yaw, np.nan)[ok]) if ok.any() else yaw[:0]
    yaw_s = yaw.copy()
    if ok.any():
        yaw_s[ok] = median_filter(yaw_u, size=k, mode="nearest")
    return np.c_[org[:, 0], org[:, 2], yaw_s], ok, dict(grip_height_m=round(float(grip_h), 3),
                                                       grip_fraction=round(float(ok.mean()), 3))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session", type=Path)
    ap.add_argument("--mesh", type=Path, required=True, help="pushed object mesh")
    ap.add_argument("--out", type=Path, required=True, help="parent dir; writes <out>/<mesh folder>/poses_vision.npz")
    ap.add_argument("--bar", type=float, nargs=3, help="handle bar centre in the mesh frame (default: top of the mesh "
                                                         "at its -x end)")
    ap.add_argument("--rider-mesh", type=Path)
    ap.add_argument("--pair", default="left_eye,right_eye", help="head stereo pair for the riders")
    ap.add_argument("--riders", type=int, default=0, help="number of identical objects riding on it")
    ap.add_argument("--platform-z", type=float, help="platform top in the mesh frame (default: from the mesh)")
    ap.add_argument("--sep-range", type=float, nargs=2, default=(0.12, 0.50))
    ap.add_argument("--max-dh-m", type=float, default=0.06, help="max height difference between the hands")
    ap.add_argument("--max-dgrip-m", type=float, default=0.07, help="max hand height deviation from the grip height")
    ap.add_argument("--smooth-s", type=float, default=0.3)
    ap.add_argument("--key-step", type=int, default=10, help="rider keyframe spacing (video frames)")
    ap.add_argument("--max-tilt-deg", type=float, default=8.0)
    ap.add_argument("--max-base-m", type=float, default=0.04)
    ap.add_argument("--max-jump-m", type=float, default=0.15, help="rider-based trolley estimate vs prior")
    ap.add_argument("--refine-step", type=int, default=3, help="frame spacing of the rider pass")
    ap.add_argument("--grip-smooth-s", type=float, default=1.5)
    a = ap.parse_args()

    raw = trimesh.load(a.mesh, force="mesh", process=False)
    v = np.asarray(raw.vertices)
    if a.bar is None:
        top = v[v[:, 2] > v[:, 2].max() - 0.03]
        a.bar = [float(np.median(top[:, 0])), 0.0, float(np.median(top[:, 2]))]
        if a.bar[0] > 0:
            raise SystemExit(f"handle top is at +x ({a.bar}); pass --bar explicitly")
    if a.platform_z is None:  # densest height in the lower half of the mesh, top of that layer
        lo = v[(v[:, 2] < v[:, 2].max() / 2) & (np.abs(v[:, 0]) < 0.3 * np.ptp(v[:, 0]))][:, 2]
        hist, edges = np.histogram(lo, bins=40)
        k = int(np.argmax(hist))
        a.platform_z = float(np.percentile(lo[(lo >= edges[k]) & (lo <= edges[k + 3])], 95))
    bar = np.array(a.bar)
    name = a.mesh.parent.name
    tl = np.load(a.session / "video_left_eye.npz")["t"]
    N = len(tl)
    hands = Hands(a.session)
    xzy, ok, info = hand_poses(hands, tl, bar, a)
    print(f"bar {np.round(bar, 3).tolist()} platform z {a.platform_z:.3f}  {info}", flush=True)

    T = np.full((N, 4, 4), np.nan)
    state = np.zeros(N, np.int8)
    first = int(np.argmax(ok)) if ok.any() else None
    if first is None:
        raise SystemExit("hands never hold the handle (check --sep-range / --max-dh-m)")
    last = None
    for i in range(N):
        if ok[i]:
            last = planar_T(*xzy[i])
            T[i], state[i] = last, 2
        elif last is not None:
            T[i], state[i] = last, 1
    T[:first], state[:first] = planar_T(*xzy[first]), 1  # at rest where it is first gripped
    note = ("T_world_obj: object (mesh frame, metres) -> Nokov raw world (Y-up, metres); "
            "index = left_eye video frame (t in video_left_eye.npz)")
    report = dict(session=str(a.session), mesh=str(a.mesh), bar=bar.tolist(), platform_z=a.platform_z, **info)

    if a.riders and a.rider_mesh:
        report["riders"], rel_T, tk = estimate_riders(a, T, ok, tl, N)
        src, gi = refine_with_riders(a, tk, T, ok, rel_T)
        report["gap_frames"] = {k: int((src == v).sum()) for k, v in (("riders", 1), ("interpolated", 2), ("held", 3))}
        report["grip_offset_samples"] = int(len(gi))
        print("gap frames", report["gap_frames"], "grip offset samples", len(gi), flush=True)
        Tr = np.stack([np.einsum("nij,jk->nik", T, Rk) for Rk in rel_T])
        st = np.where(np.isfinite(T).all((1, 2)), 1, 0).astype(np.int8)
        (a.out / a.rider_mesh.parent.name).mkdir(parents=True, exist_ok=True)
        np.savez_compressed(a.out / a.rider_mesh.parent.name / "poses_vision.npz", T_world_obj=Tr, state=np.stack([st] * a.riders),
                            t=tl, frame=np.arange(N), mesh=str(a.rider_mesh),
                            state_note="0 unknown, 1 resting (riding)", frame_note=note)
    # pushed (2) when it moves, at rest (1) otherwise
    xz = T[:, [0, 2], 3]
    spd = np.r_[0, np.linalg.norm(np.diff(xz, axis=0), axis=1)] * 30
    state = np.where(median_filter(np.nan_to_num(spd), size=15) > 0.05, 2, 1).astype(np.int8)
    (a.out / name).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out / name / "poses_vision.npz", T_world_obj=T[None], state=state[None], t=tl, frame=np.arange(N),
                        mesh=str(a.mesh), state_note="0 unknown, 1 resting, 2 pushed", frame_note=note)
    (a.out / "pushed.json").write_text(json.dumps(report, indent=2) + "\n")
    print("wrote", a.out / name / "poses_vision.npz", flush=True)


def planar_params(T):
    return np.array([T[0, 3], T[2, 3], heading(T)])


def rider_trolley(a, tk, i, prior, rel_T):
    """Trolley pose at frame i from the riders (WAPR from the prior), planar params or None."""
    import track_session as ts

    Twr = tk.T_world_rect(i)
    fr = tk.frame(i) if Twr is not None else None
    if fr is None:
        return None
    rgb, z = fr
    Ti = np.linalg.inv(Twr)
    inst = []
    for k, Rk in enumerate(rel_T):
        pr = (Ti @ prior @ Rk).astype(np.float32)
        if pr[2, 3] > 0.15:
            inst.append({"track_id": k, "mesh": tk.mesh, "diameter_m": tk.diameter_m, "pose_4x4": pr, "center_pose_4x4": pr})
    if not inst:
        return None
    est = []
    for r in ts.track_many_categories_many_instances(tk.est, rgb, z, tk.K, inst):
        Tp = Twr @ np.asarray(r["pose_4x4"], float) @ np.linalg.inv(rel_T[int(r["track_id"])])
        tilt = np.degrees(np.arccos(np.clip(Tp[1, 2], -1, 1)))  # trolley up (mesh z) vs world up
        jump = np.linalg.norm(Tp[[0, 2], 3] - prior[[0, 2], 3])
        if tilt < a.max_tilt_deg and abs(Tp[1, 3]) < a.max_base_m and r["between_group"] < 0 and jump < a.max_jump_m:
            est.append(planar_params(Tp))
    if not est:
        return None
    e_ = np.array(est)
    return np.array([e_[:, 0].mean(), e_[:, 1].mean(), float(np.angle(np.exp(1j * e_[:, 2]).mean()))])


def refine_with_riders(a, tk, T, ok, rel_T):
    """Riders (visible, well-textured) correct the hand-based pose.
    Pass over every --refine-step frame, tracked forward: rider-based trolley pose E. Where the grip is good, the grip
    offset G = inv(H) @ E (trolley frame: dx, dy, dyaw) is median-smoothed over --grip-smooth-s and applied to H;
    where it is not, E is used directly, interpolated between anchors, else held.
    Returns per-frame source: 0 hands (+ grip offset), 1 riders, 2 interpolated, 3 held."""
    import track_session as ts

    N = len(T)
    H = T.copy()
    first = int(np.argmax(ok))
    tk.reader = ts.PairReader(tk.session, *tk.pair)  # forward-only reader: restart for this pass
    E = np.full((N, 3), np.nan)
    prior = H[first]
    g = np.zeros(3)  # current grip offset (trolley frame)
    for i in range(first, N, a.refine_step):
        if ok[i]:
            prior = compose_offset(H[i], g)
        e = rider_trolley(a, tk, i, prior, rel_T)
        if e is None:
            continue
        E[i] = e
        prior = planar_T(*e)
        if ok[i]:
            g = offset_of(H[i], prior)
    # grip offsets at good frames with a rider estimate, smoothed in time
    gi = np.flatnonzero(ok & np.isfinite(E[:, 0]))
    src = np.zeros(N, np.int8)
    if len(gi) >= 5:
        G = np.array([offset_of(H[i], planar_T(*E[i])) for i in gi])
        w = max(3, int(a.grip_smooth_s * 30 / a.refine_step)) | 1
        G = np.c_[median_filter(G[:, 0], size=w, mode="nearest"), median_filter(G[:, 1], size=w, mode="nearest"),
                  median_filter(G[:, 2], size=w, mode="nearest")]
        Gf = np.c_[[np.interp(np.arange(N), gi, G[:, c]) for c in range(3)]].T
        for i in np.flatnonzero(ok):
            T[i] = compose_offset(H[i], Gf[i])
    gaps = np.flatnonzero(np.diff(np.r_[0, (~ok).astype(int), 0]))
    for s, e in zip(gaps[::2], gaps[1::2]):
        if s < first:
            continue
        for i in range(s, e):
            if np.isfinite(E[i, 0]):
                T[i], src[i] = planar_T(*E[i]), 1
        anchors = [s - 1] + [i for i in range(s, e) if src[i] == 1] + ([e] if e < N else [])
        pa = np.array([planar_params(T[i]) for i in anchors])
        pa[:, 2] = np.unwrap(pa[:, 2])
        for i in range(s, e):
            if src[i] == 1:
                continue
            if i > anchors[-1]:
                T[i], src[i] = T[anchors[-1]], 3
                continue
            T[i], src[i] = planar_T(*[np.interp(i, anchors, pa[:, c]) for c in range(3)]), 2
    return src, gi


def offset_of(Hm, Tm):
    """Planar offset (dx, dy in the hand-pose frame, dyaw) with Tm = Hm @ offset."""
    D = np.linalg.inv(Hm) @ Tm
    return np.array([D[0, 3], D[1, 3], float(np.arctan2(D[1, 0], D[0, 0]))])


def compose_offset(Hm, g):
    c, s_ = np.cos(g[2]), np.sin(g[2])
    D = np.eye(4)
    D[:2, :2] = [[c, -s_], [s_, c]]
    D[0, 3], D[1, 3] = g[0], g[1]
    return Hm @ D


def estimate_riders(a, T, ok, tl, N):
    import track_session as ts

    rm = trimesh.load(a.rider_mesh, force="mesh", process=False)
    lo, hi = rm.bounds
    ext = hi - lo
    tk = ts.Tracker(a.session, a.rider_mesh, tuple(a.pair.split(",")))
    pv = np.asarray(trimesh.load(a.mesh, force="mesh", process=False).vertices)
    px, py = (pv[:, 0].min(), pv[:, 0].max()), (pv[:, 1].min(), pv[:, 1].max())
    # Priors: riders spread along the platform length, long side along either axis.
    xs = np.linspace(px[0] + 0.6 * min(ext[:2]), px[1] - 0.6 * min(ext[:2]), max(a.riders, 2))
    priors = []
    for xc in xs:
        for yaw in (0.0, np.pi / 2):
            P = np.eye(4)
            P[:3, :3] = trimesh.transformations.rotation_matrix(yaw, [0, 0, 1])[:3, :3]
            P[:3, 3] = [xc, 0.0, a.platform_z - lo[2]]
            priors.append(P)
    rel, scores, seen = [], [], []
    for i in range(0, N, a.key_step):
        if not ok[i]:
            continue
        Twr = tk.T_world_rect(i)
        if Twr is None:
            continue
        fr = tk.frame(i)
        if fr is None:
            continue
        rgb, z = fr
        Trect_push = np.linalg.inv(Twr) @ T[i]
        inst = []
        for k, P in enumerate(priors):
            pr = (Trect_push @ P).astype(np.float32)
            if pr[2, 3] < 0.15:
                continue
            inst.append({"track_id": k, "mesh": tk.mesh, "diameter_m": tk.diameter_m, "pose_4x4": pr, "center_pose_4x4": pr})
        if not inst:
            continue
        for r in ts.track_many_categories_many_instances(tk.est, rgb, z, tk.K, inst):
            Rl = np.linalg.inv(T[i]) @ Twr @ np.asarray(r["pose_4x4"], float)  # rider in the pushed-object frame
            tilt = np.degrees(np.arccos(np.clip(Rl[2, 2], -1, 1)))  # rider up vs platform up
            base = Rl[2, 3] + lo[2] - a.platform_z
            c = Rl[:3, :3] @ ((lo + hi) / 2) + Rl[:3, 3]
            inside = px[0] < c[0] < px[1] and py[0] < c[1] < py[1]
            seen.append((tilt, base, c[0], c[1], r["between_group"]))
            if tilt < a.max_tilt_deg and abs(base) < a.max_base_m and inside and r["between_group"] < 0:
                rel.append(Rl)
                scores.append(float(r["between_group"]))
    print(f"riders: {len(rel)} of {len(seen)} rider samples accepted", flush=True)
    if seen:
        sv = np.array(seen)
        print("  sample percentiles 10/50/90: tilt", np.round(np.percentile(sv[:, 0], [10, 50, 90]), 1),
              "base", np.round(np.percentile(sv[:, 1], [10, 50, 90]), 3), "x", np.round(np.percentile(sv[:, 2], [10, 50, 90]), 2),
              "y", np.round(np.percentile(sv[:, 3], [10, 50, 90]), 2), "bg", np.round(np.percentile(sv[:, 4], [10, 50, 90]), 1), flush=True)
    if len(rel) < a.riders:
        raise SystemExit("riders: too few accepted WAPR samples")
    rel = np.array(rel)
    cen = np.einsum("nij,j->ni", rel[:, :3, :3], (lo + hi) / 2) + rel[:, :3, 3]
    # k-means on the platform position (x, y); identical riders are told apart by position only
    order = np.argsort(cen[:, 0])
    C = cen[order[np.linspace(0, len(order) - 1, a.riders).astype(int)], :2]
    for _ in range(20):
        lab = np.argmin(((cen[:, None, :2] - C[None]) ** 2).sum(-1), 1)
        C = np.array([cen[lab == k, :2].mean(0) if (lab == k).any() else C[k] for k in range(a.riders)])
    rel_T, out = [], []
    for k in range(a.riders):
        sel = rel[lab == k]
        # heading of the rider on the platform, folded by its 180 deg symmetry (box)
        yaw = np.array([np.arctan2(R_[1, 0], R_[0, 0]) for R_ in sel])
        yaw_f = np.mod(yaw, np.pi)
        yaw_m = float(np.angle(np.median(np.exp(2j * yaw_f))) / 2)
        Rk = trimesh.transformations.rotation_matrix(yaw_m, [0, 0, 1])
        ck = np.median(np.einsum("nij,j->ni", sel[:, :3, :3], (lo + hi) / 2) + sel[:, :3, 3], axis=0)
        Rk[:3, 3] = ck - Rk[:3, :3] @ ((lo + hi) / 2)
        Rk[2, 3] = a.platform_z - lo[2]  # base on the platform top
        rel_T.append(Rk)
        spread = np.linalg.norm(cen[lab == k, :2] - ck[:2], axis=1)
        out.append(dict(samples=int((lab == k).sum()), centre_on_platform_m=np.round(Rk[:3, :3] @ ((lo + hi) / 2) + Rk[:3, 3], 3).tolist(),
                        yaw_deg=round(float(np.degrees(yaw_m)), 1), spread_m_median=round(float(np.median(spread)), 3),
                        T_pushed_rider=np.round(Rk, 5).tolist()))
        print(f"rider {k}: {out[-1]['samples']} samples, centre {out[-1]['centre_on_platform_m']}, yaw {out[-1]['yaw_deg']} deg, "
              f"spread {out[-1]['spread_m_median']} m", flush=True)
    return out, rel_T, tk


if __name__ == "__main__":
    main()
