"""Clean the set-down of each carry and rebuild per-frame box tracks from track_carries.py output.

Per carry:
    good     last frame in the final --tail-s before release with a confident WAPR pose (not recovered or
             hand-propagated, between_group < --bg-max, box not below the floor)
    frames after it are re-propagated rigidly with the hands up to the release frame
    rest     release pose snapped upright (box axis nearest world up aligned with it) and, if its base is
             within --snap-floor-m of its support (top of a resting box underneath, else the floor), dropped onto it
Box identity: without --n-objects, a pickup within --same-box-m (horizontal) of an earlier rest pose is that box;
otherwise a new box that has rested at its pickup pose since the session start.
With --n-objects N (the session's object count, from object_manifest.json): carries are linked into at most N box
chains by one min-cost assignment. Each pickup takes an earlier put-down (cost: 3D distance between the mocap hand
midpoints at that release and at this grasp, so stacked boxes differ by their height and vision errors at the start
of a carry do not matter; each put-down is picked up at most once) or starts a box (--new-box-cost-m, N slots). Carries that N boxes cannot explain
use overflow slots and are flagged (count_exceeded). Only objects the person carried get a track.
--handover (object passed to / from another person): one box, no rest poses; between carries its pose is unknown
(NaN, state 0) because it is in the other person's hands.

Writes <out>/poses_vision.npz (same layout as boxes.npz) and <out>/carries_final.json.

Usage: python finalize_boxes.py <processed_session_dir> --mesh <3dobjs>/LittleBox/littlebox.ply --out <session>/objects/LittleBox
"""
import argparse
import json
from pathlib import Path

import numpy as np
import trimesh

from carries import Hands

UP = np.array([0.0, 1.0, 0.0])  # Nokov raw frame is Y-up
BAD_KINDS = {"hand_prop", "dino_recover", "search_keep"}


def corners(lo, hi):
    return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])


def xz_dist(p, q):
    return float(np.hypot(p[0] - q[0], p[2] - q[2]))


def snap_upright(T):
    """Rotate about the object centre so the object axis closest to world up is exactly up."""
    R = T[:3, :3]
    k = int(np.argmax(np.abs(R.T @ UP)))
    a = R[:, k] * np.sign(R[:, k] @ UP)
    v, c = np.cross(a, UP), float(a @ UP)
    if np.linalg.norm(v) < 1e-9:
        return T.copy()
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    D = np.eye(3) + vx + vx @ vx / (1 + c)
    out = T.copy()
    out[:3, :3] = D @ R
    return out


def assign_identities(recs, n_objects, new_cost):
    """Box id per carry: pickups matched to earlier put-downs or to n_objects box starts (min total cost)."""
    from scipy.optimize import linear_sum_assignment
    M, BIG = len(recs), 1e6
    C = np.full((M, M + n_objects + M), BIG)
    for i, r in enumerate(recs):
        for j in range(i):
            if recs[j]["f1"] < r["f0"]:
                d = float(np.linalg.norm(recs[j]["release"] - r["grasp"]))
                C[i, j] = d if np.isfinite(d) else BIG
        C[i, M:M + n_objects] = new_cost
        C[i, M + n_objects:] = 1e3                      # overflow: more boxes than the session has
    rows, cols = linear_sum_assignment(C)
    pred = dict(zip(rows, cols))
    bids, nxt, overflow = [-1] * M, 0, 0
    for i in range(M):                                   # carries in time order: chains inherit their predecessor's id
        j = pred[i]
        if j < M:
            bids[i] = bids[j]
        else:
            bids[i], nxt = nxt, nxt + 1
            overflow += j >= M + n_objects
    links = [round(float(C[i, pred[i]]), 3) for i in range(M) if pred[i] < M]
    return bids, dict(method="assignment", n_objects=n_objects, boxes=nxt, count_exceeded=overflow,
                      link_dist_m=links, new_box_cost_m=new_cost)


def rebuild(recs, bids, N):
    """Per-frame box tracks from carries and their box ids: rest at the first pickup pose, carried, rest at put-down."""
    boxes = []
    for bid in range(max(bids) + 1):
        b = dict(T=np.full((N, 4, 4), np.nan), state=np.zeros(N, np.int8), place=None, rest=None, rest_from=0)
        for r, k in zip(recs, bids):
            if k != bid:
                continue
            if b["rest"] is None:
                b["T"][:r["f0"]], b["state"][:r["f0"]] = snap_upright(r["T_seq"][0]), 1
            else:
                b["T"][b["rest_from"]:r["f0"]], b["state"][b["rest_from"]:r["f0"]] = b["rest"], 1
            b["T"][r["frames"]], b["state"][r["frames"]] = r["T_seq"], 2
            b["place"], b["rest"], b["rest_from"] = r["place"], r["rest"], r["f1"] + 1
        boxes.append(b)
    return boxes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("session", type=Path)
    ap.add_argument("--mesh", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--floor-y", type=float, default=0.0, help="Nokov floor height (m, Y-up)")
    ap.add_argument("--snap-floor-m", type=float, default=0.25, help="snap to a support if the hand-implied centre height is within this")
    ap.add_argument("--stack-xz-m", type=float, default=0.12, help="horizontal centre distance that counts as stacked")
    ap.add_argument("--tail-s", type=float, default=2.0)
    ap.add_argument("--bg-max", type=float, default=-2.0)
    ap.add_argument("--same-box-m", type=float, default=0.15)
    ap.add_argument("--n-objects", type=int, help="number of objects of this kind in the session (caps box identities)")
    ap.add_argument("--new-box-cost-m", type=float, default=0.30, help="assignment cost of starting a box (metres)")
    ap.add_argument("--handover", action="store_true", help="one box passed between people: no rest poses")
    a = ap.parse_args()

    hands = Hands(a.session)
    tl = np.load(a.out / "boxes.npz")["t"]  # timeline of the tracked camera (track_carries.py --pair)
    N = len(tl)
    lo, hi = trimesh.load(a.mesh, force="mesh", process=False).bounds
    box_c, centre = corners(lo, hi), (lo + hi) / 2
    info = json.loads((a.out / "carries.json").read_text())

    def base_y(T):
        return float((box_c @ T[:3, :3].T + T[:3, 3])[:, 1].min())

    boxes, summary, recs = [], [], []
    for c in info["carries"]:
        if "skipped" in c:
            summary.append(c)
            continue
        r = np.load(a.out / f"carry_{c['carry']:02d}" / "object_track.npz")
        grip = c.get("grip", "both")
        tr_frames = r["frame"]
        Tw = {int(f): T for f, T in zip(tr_frames, r["T_world_obj"])}
        kind = {int(f): str(k) for f, k in zip(tr_frames, r["kind"])}
        bg = {int(f): float(b) for f, b in zip(tr_frames, r["between_group"])}
        f0, f1 = c["frames"]
        frames = np.arange(f0, f1 + 1)
        # Grasp-to-init frames are not in the carry track; rebuild them from the hands.
        T0 = Tw[int(tr_frames[0])]
        H0 = hands.frame(float(tl[tr_frames[0]]), grip)
        for f in range(f0, int(tr_frames[0])):
            Hf = hands.frame(float(tl[f]), grip)
            if Hf is not None and H0 is not None:
                Tw[f], kind[f] = Hf @ np.linalg.inv(H0) @ T0, "hand_backfill"

        confident = lambda f: (f in Tw and kind[f] not in BAD_KINDS and kind[f] != "hand_backfill"  # noqa: E731
                               and bg.get(f, 0) < a.bg_max and base_y(Tw[f]) > a.floor_y - 0.03)
        # Last confident WAPR frame, searched back over the whole carry; only the final --tail-s (the set-down)
        # is re-propagated from it. Re-propagating from the first frame threw away every tracked pose of a long
        # carry (LM18: one 2-minute carry held at its initial offset).
        good = next((f for f in range(f1, int(tr_frames[0]) - 1, -1) if confident(f)), int(tr_frames[0]))
        Hg = hands.frame(float(tl[good]), grip)
        for f in range(max(good, f1 - int(a.tail_s * 30)) + 1, f1 + 1):
            Hf = hands.frame(float(tl[f]), grip)
            if Hf is not None and Hg is not None:
                Tw[f], kind[f] = Hf @ np.linalg.inv(Hg) @ Tw[good], "hand_prop_post"
        T_seq = np.stack([Tw.get(int(f), np.full((4, 4), np.nan)) for f in frames])
        pick = T_seq[0][:3, :3] @ centre + T_seq[0][:3, 3]
        rest = snap_upright(Tw[f1] if f1 in Tw else Tw[good])
        # Support: floor or the top of a resting box underneath, whichever is closest to the centre height the
        # hands imply at release (hand-to-box-centre height offset taken at the last good frame).
        half_h = float((rest[:3, :3] @ centre + rest[:3, 3])[1]) - base_y(rest)
        hy = lambda f: float(hands.point(float(tl[f]), grip)[1])  # noqa: E731
        off = hy(good) - float((Tw[good][:3, :3] @ centre + Tw[good][:3, 3])[1])
        est = min(hy(f) for f in range(max(f1 - 15, f0), f1 + 1)) - off
        rc = rest[:3, :3] @ centre + rest[:3, 3]
        supports = [(a.floor_y, None)]
        for k, ob in enumerate(boxes):
            if ob["rest"] is None or xz_dist(ob["place"], pick) < a.same_box_m:  # skip the box being carried
                continue
            oc = ob["rest"][:3, :3] @ centre + ob["rest"][:3, 3]
            if xz_dist(rc, oc) < a.stack_xz_m:
                supports.append((float((box_c @ ob["rest"][:3, :3].T + ob["rest"][:3, 3])[:, 1].max()), k))
        support, on = min(supports, key=lambda s_: abs(s_[0] + half_h - est))
        gap = None
        if abs(support + half_h - est) < a.snap_floor_m:
            gap = base_y(rest) - support
            rest[1, 3] -= gap
        place = rest[:3, :3] @ centre + rest[:3, 3]

        cand = [(xz_dist(b["place"], pick), k) for k, b in enumerate(boxes) if b["place"] is not None]
        d, bid = min(cand) if cand else (np.inf, -1)
        if a.handover:
            if not boxes:
                boxes.append(dict(T=np.full((N, 4, 4), np.nan), state=np.zeros(N, np.int8), place=None, rest=None, rest_from=0))
            b, bid, gap, on = boxes[0], 0, None, None
            b["T"][frames], b["state"][frames] = T_seq, 2
        elif d > a.same_box_m:
            bid = len(boxes)
            boxes.append(dict(T=np.full((N, 4, 4), np.nan), state=np.zeros(N, np.int8), place=None, rest=None, rest_from=0))
            b = boxes[bid]
            b["T"][:f0], b["state"][:f0] = snap_upright(T_seq[0]), 1
        else:
            b = boxes[bid]
            b["T"][b["rest_from"]:f0], b["state"][b["rest_from"]:f0] = b["rest"], 1
        if not a.handover:
            b["T"][frames], b["state"][frames] = T_seq, 2
            b["place"], b["rest"], b["rest_from"] = place, rest, f1 + 1
        hm = lambda f: hands.point(float(tl[f]), grip)  # noqa: E731
        recs.append(dict(f0=f0, f1=f1, frames=frames, T_seq=T_seq, pick=pick, place=place, rest=rest, s=len(summary),
                         grasp=hm(f0), release=hm(f1)))
        ks = [kind.get(int(f), "missing") for f in frames]
        summary.append(c | dict(box=bid, pickup_world_m=np.round(pick, 3).tolist(), place_world_m=np.round(place, 3).tolist(),
                                pickup_match_m=None if not np.isfinite(d) else round(float(d), 3), last_good_frame=good,
                                release_frame=int(f1), support_snap_m=None if gap is None else round(float(gap), 3), hand_est_centre_y=round(est, 3),
                                on_box=on,
                                kinds={k: ks.count(k) for k in sorted(set(ks))}))
        print({k: summary[-1][k] for k in ("carry", "box", "pickup_world_m", "place_world_m", "pickup_match_m",
                                            "last_good_frame", "release_frame", "support_snap_m", "hand_est_centre_y", "on_box")})

    if not boxes:
        raise SystemExit("no tracked carries: nothing to finalize (check the carry gate in carries.json / track log)")
    identity = dict(method="greedy same-box-m")
    if a.n_objects and not a.handover:
        bids, identity = assign_identities(recs, a.n_objects, a.new_box_cost_m)
        boxes = rebuild(recs, bids, N)
        for r, bid in zip(recs, bids):
            summary[r["s"]]["box"] = int(bid)
        print("identity", identity, flush=True)
    for b in boxes:
        if not a.handover:
            b["T"][b["rest_from"]:], b["state"][b["rest_from"]:] = b["rest"], 1

    # Initial rest poses come from the grasp-time backfill; put them on a common support (median base height).
    first = [np.flatnonzero(b["state"] == 2)[0] for b in boxes]
    bases = np.array([base_y(b["T"][0]) for b in boxes])
    support0 = float(np.median(bases))
    for b, f in zip([] if a.handover else boxes, first):
        if abs(base_y(b["T"][0]) - support0) < a.snap_floor_m:
            T0 = b["T"][0].copy()
            T0[1, 3] -= base_y(T0) - support0
            b["T"][:f] = T0
    print("initial support", round(support0, 3), "base heights before", np.round(bases, 3).tolist())
    np.savez_compressed(a.out / "poses_vision.npz", T_world_obj=np.stack([b["T"] for b in boxes]),
                        state=np.stack([b["state"] for b in boxes]), t=tl, frame=np.arange(N), mesh=str(a.mesh),
                        state_note="0 unknown, 1 resting, 2 carried", source="vision (WAPR, eye stereo)",
                        frame_note="T_world_obj: object (mesh frame, metres) -> Nokov raw world (Y-up, metres); "
                                   "index = video frame of the tracked camera (camera, t)", camera=str(np.load(a.out / "boxes.npz")["camera"]))
    (a.out / "carries_final.json").write_text(json.dumps(dict(session=str(a.session), mesh=str(a.mesh), floor_y=a.floor_y,
                                                              n_boxes=len(boxes), n_objects=a.n_objects, identity=identity,
                                                              handover=a.handover, carries=summary), indent=2, default=str) + "\n")
    print("boxes", len(boxes))


if __name__ == "__main__":
    main()
