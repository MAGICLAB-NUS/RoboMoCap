"""Track every carry of a (possibly repeated) object type through a session.

Carries come from mocap: both hands held about one box-width apart (hand separation < --sep-max, default
mesh width + 0.22 m, at least 0.40) for at least --min-carry-s. For wide objects (sep-max > 0.45 m, where arms
hanging at the sides are as far apart) the hands must also be in front of the pelvis (--min-front-m) and not
below it (--min-up-m), from the waist markers. Each carry is tracked by WAPR from a SAM2 mask seeded by the stereo points around the hand midpoint. While the
object is in the hands, a WAPR pose that leaves the hands or jumps away from the hand-rigid prediction is replaced
by that prediction (kind "hand_prop"). Box identities are assigned by matching each pickup position to where
earlier carries put a box down; between carries a box keeps its last pose.

Outputs in --out:
    carry_XX/object_track.npz, carry_XX/overlay.mp4   per carry (see track_session.py)
    boxes.npz     per left-camera frame: T_world_obj [n_box, n_frame, 4, 4], state [n_box, n_frame]
                  (0 unknown, 1 resting, 2 carried), t, frame, carry segments
    carries.json  carry intervals, box ids, pickup / place positions, gate statistics

Usage:
    python track_carries.py <processed_session_dir> --mesh meshes/box/box.ply --out out/session39
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from carries import Hands, add_carry_args, find_carries
from track_session import PairReader, Tracker

def rot_deg(A, B):
    return float(np.degrees(Rotation.from_matrix(A[:3, :3].T @ B[:3, :3]).magnitude()))


def make_gate(hands, tk, centre_obj, stats, max_hand_m, max_jump_m, max_rot_deg, accept_after, grip="both"):
    st = {"anchor": None, "H": None, "rejects": 0}

    def gate(i, T):
        t = float(tk.reader.tl[i])
        H = hands.frame(t, grip)
        if H is None:
            return None
        c = T[:3, :3] @ centre_obj + T[:3, 3]
        d_hand = float(np.linalg.norm(c - H[:3, 3]))
        pred = H @ np.linalg.inv(st["H"]) @ st["anchor"] if st["anchor"] is not None else None
        bad = d_hand > max_hand_m
        if pred is not None and not bad and st["rejects"] < accept_after:
            bad = np.linalg.norm(T[:3, 3] - pred[:3, 3]) > max_jump_m or rot_deg(T, pred) > max_rot_deg
        if bad and pred is not None:
            st["rejects"] += 1
            stats["hand_prop"] += 1
            return pred
        st["anchor"], st["H"], st["rejects"] = T, H, 0
        stats["wapr"] += 1
        return None

    return gate


def geometric_mask(tk, hands, i, depth_m, radius_m, hand_clear_m, grip="both", point=None, min_y=None):
    """Pixels whose stereo point lies within radius_m of the grip point (or a given world point) and away from both
    hands; min_y drops points below that height (the floor around a resting object)."""
    Twr = tk.T_world_rect(i)
    h = hands.at(float(tk.reader.tl[i]))
    o = hands.point(float(tk.reader.tl[i]), grip) if point is None else np.asarray(point, float)
    if Twr is None or not np.isfinite(o).all():
        return None
    K = tk.K
    v, u = np.nonzero(depth_m > 0)
    z = depth_m[v, u]
    P = np.c_[(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z] @ Twr[:3, :3].T + Twr[:3, 3]
    keep = (np.linalg.norm(P - o, axis=1) < radius_m)
    if min_y is not None:
        keep &= P[:, 1] > min_y
    for k in ("L", "R"):
        if np.isfinite(h[k]).all():
            keep &= np.linalg.norm(P - h[k], axis=1) > hand_clear_m
    m = np.zeros(depth_m.shape, bool)
    m[v[keep], u[keep]] = True
    return m


def init_mask(tk, hands, i, rgb, depth_m, radius_m, hand_clear_m, log, grip="both", point=None, min_y=None):
    """SAM2 point prompt at the centre of the geometric mask, clipped to the dilated geometric mask."""
    import cv2
    from wapr.sam2 import predict_mask
    G = geometric_mask(tk, hands, i, depth_m, radius_m, hand_clear_m, grip, point, min_y)
    if G is None or G.sum() < 200:
        return None
    G = cv2.morphologyEx(G.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0
    if G.sum() < 200:
        return None
    v, u = np.nonzero(G)
    k = np.argmin((u - np.median(u)) ** 2 + (v - np.median(v)) ** 2)  # a geometric-mask pixel near its centre
    try:
        S = predict_mask(rgb, point_uv=[int(u[k]), int(v[k])], device=tk.dev) > 0
    except RuntimeError as e:  # SAM2 found no mask at the prompt: the geometric mask alone is used
        print("MASK sam2 failed:", e, flush=True)
        S = np.zeros_like(G)
    Gd = cv2.dilate(G.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    M = S & Gd
    use_sam = M.sum() >= 0.5 * G.sum()
    log.update(geo_px=int(G.sum()), sam_px=int(S.sum()), final_px=int(M.sum() if use_sam else G.sum()),
               point_uv=[int(u[k]), int(v[k])], used="sam&geo" if use_sam else "geo")
    return M if use_sam else G


def view_uv(tk, hands, i, grip="both", point=None):
    """Rectified-image position of the grip point (or a given world point), or None if behind the camera / not tracked."""
    Twr = tk.T_world_rect(i)
    o = hands.point(float(tk.reader.tl[i]), grip) if point is None else np.asarray(point, float)
    if Twr is None or not np.isfinite(o).all():
        return None
    T = np.linalg.inv(Twr)
    X = o @ T[:3, :3].T + T[:3, 3]
    if X[2] < 0.15:
        return None
    return X[:2] / X[2] * [tk.K[0, 0], tk.K[1, 1]] + tk.K[:2, 2]


def pick_init_frame(tk, hands, i_start, i_stop, grip="both", margin=0.05, window_s=10.0):
    """Frame where the grip point is most central in the image, within the first window_s of the carry (later frames
    if none). The object is then fully in view for WAPR's first pose; the first barely-visible frame gave an offset
    that hand propagation kept for the whole carry. The front pair sees an object held at the side near the image
    edge, so frames only need the grip point inside a small margin to qualify."""
    W, H = tk.rig.size
    best, best_d = None, np.inf
    for i in range(i_start, i_stop):
        if best is not None and i > i_start + window_s * 30:
            break
        uv = view_uv(tk, hands, i, grip)
        if uv is None or not margin * W < uv[0] < (1 - margin) * W or not margin * H < uv[1] < (1 - margin) * H:
            continue
        d = np.hypot(uv[0] / W - 0.5, uv[1] / H - 0.5)
        if d < best_d:
            best, best_d = i, d
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("session", type=Path)
    ap.add_argument("--mesh", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    add_carry_args(ap)
    ap.add_argument("--init-delay-s", type=float, default=0.3, help="start tracking this long after the grasp")
    ap.add_argument("--same-box-m", type=float, default=0.15, help="pickup within this of a placed box = same box")
    ap.add_argument("--max-hand-m", type=float, default=0.25)
    ap.add_argument("--max-jump-m", type=float, default=0.10)
    ap.add_argument("--max-rot-deg", type=float, default=30.0)
    ap.add_argument("--accept-after", type=int, default=15, help="frames of rejection before trusting WAPR again")
    ap.add_argument("--hand-clear-m", type=float, default=0.06, help="drop stereo points this close to a hand")
    ap.add_argument("--pair", default="left_eye,right_eye", help="head stereo pair, e.g. left_front,right_front")
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--resume", action="store_true", help="reuse carry_XX/object_track.npz that already exist")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    hands = Hands(a.session)
    carries = find_carries(hands, a)
    print("CARRIES", [(round(s_, 2), round(e_, 2), g) for s_, e_, g in carries], flush=True)

    tk = Tracker(a.session, a.mesh, tuple(a.pair.split(",")))
    tl = tk.reader.tl
    lo, hi = tk.box.min(0), tk.box.max(0)
    centre_obj = (lo + hi) / 2
    radius = float(np.linalg.norm(hi - lo)) / 2 + 0.02

    N = len(tl)
    boxes, summary = [], []  # boxes: dict(T [N,4,4], state [N], last_place)
    last_frame = -1                                    # the pair reader is forward-only
    for ci, (ts, te, grip) in enumerate(carries):
        i_start = int(np.searchsorted(tl, ts + a.init_delay_s))
        i_end = int(np.searchsorted(tl, te)) - 1
        # First frame within 3 s of the grasp with the hand midpoint well inside the image; earlier frames are
        # filled by moving the init pose rigidly with the hands.
        i0 = pick_init_frame(tk, hands, i_start, i_end, grip)
        if i0 is None:
            print(f"carry {ci}: hands never in view, skipped", flush=True)
            summary.append(dict(carry=ci, t_start=ts, t_end=te, grip=grip, skipped="hands not in view"))
            continue
        if i0 <= last_frame:                           # concurrent carry (one per hand): rewind the video
            tk.reader = PairReader(tk.session, *tk.pair)
        mlog = {}

        def mask_fn(i, rgb, depth_m):
            m = init_mask(tk, hands, i, rgb, depth_m, radius, a.hand_clear_m, mlog, grip)
            if m is None:
                raise RuntimeError(f"carry {ci}: no geometric mask at frame {i}")
            print("MASK", mlog, flush=True)
            return m
        stats = {"wapr": 0, "hand_prop": 0}
        gate = make_gate(hands, tk, centre_obj, stats, a.max_hand_m, a.max_jump_m, a.max_rot_deg, a.accept_after, grip)

        print(f"carry {ci}: t {ts:.2f}-{te:.2f}s frames {i0}-{i_end} grip {grip}", flush=True)
        done = a.out / f"carry_{ci:02d}" / "object_track.npz"
        if a.resume and done.is_file():
            res = dict(np.load(done))
            print(f"carry {ci}: reusing {done}", flush=True)
        else:
            res = tk.run(i0, i_end, a.out / f"carry_{ci:02d}", mask_fn=mask_fn,
                         gate=gate, video=a.video)
        last_frame = max(last_frame, i_end)
        Tw, fr = res["T_world_obj"], res["frame"]
        H0 = hands.frame(float(tl[fr[0]]), grip)
        back = []
        for i in range(int(np.searchsorted(tl, ts)), fr[0]):
            Hi = hands.frame(float(tl[i]), grip)
            if Hi is not None and H0 is not None:
                back.append((i, Hi @ np.linalg.inv(H0) @ Tw[0]))
        if back:
            fr = np.r_[[i for i, _ in back], fr]
            Tw = np.concatenate([np.stack([T for _, T in back]), Tw])
        pick = Tw[0][:3, :3] @ centre_obj + Tw[0][:3, 3]
        place = Tw[-1][:3, :3] @ centre_obj + Tw[-1][:3, 3]

        # Identity: a box last placed near this pickup point, else a new box resting there since the start.
        cand = [(np.linalg.norm(b["place"] - pick), k) for k, b in enumerate(boxes) if b["place"] is not None]
        d, bid = min(cand) if cand else (np.inf, -1)
        if d > a.same_box_m:
            bid = len(boxes)
            boxes.append(dict(T=np.full((N, 4, 4), np.nan), state=np.zeros(N, np.int8), place=None, rest_from=0))
        b = boxes[bid]
        b["T"][b["rest_from"]:fr[0]] = Tw[0]
        b["state"][b["rest_from"]:fr[0]] = 1
        b["T"][fr] = Tw
        b["state"][fr[0]:fr[-1] + 1] = 2
        b["place"], b["rest_from"] = place, fr[-1] + 1
        summary.append(dict(carry=ci, box=bid, t_start=ts, t_end=te, grip=grip, frames=[int(fr[0]), int(fr[-1])],
                            pickup_world_m=np.round(pick, 3).tolist(), place_world_m=np.round(place, 3).tolist(),
                            pickup_match_m=None if not np.isfinite(d) else round(float(d), 3), gate=stats, init_mask=dict(mlog), init_frame=int(res["frame"][0]), backfilled=len(back),
                            kinds={k: int(v) for k, v in zip(*np.unique(res["kind"], return_counts=True))}))
        print("CARRY", summary[-1], flush=True)

    for b in boxes:  # rest at the final place until the end
        last = b["rest_from"] - 1
        b["T"][b["rest_from"]:] = b["T"][last]
        b["state"][b["rest_from"]:] = 1

    np.savez_compressed(a.out / "boxes.npz", T_world_obj=np.stack([b["T"] for b in boxes]) if boxes else np.zeros((0, N, 4, 4)),
                        state=np.stack([b["state"] for b in boxes]) if boxes else np.zeros((0, N), np.int8),
                        t=tl, frame=np.arange(N), carries=np.array(carries), mesh=str(a.mesh), camera=tk.pair[0],
                        state_note="0 unknown, 1 resting (held at pickup/place pose), 2 carried",
                        frame_note="T_world_obj: object (mesh frame, metres) -> Nokov raw world (Y-up, metres)")
    (a.out / "carries.json").write_text(json.dumps(dict(session=str(a.session), mesh=str(a.mesh), args=vars(a) | {
        "session": str(a.session), "mesh": str(a.mesh), "out": str(a.out)}, carries=summary, n_boxes=len(boxes)), indent=2) + "\n")
    print("DONE", len(boxes), "boxes,", len(summary), "carries")


if __name__ == "__main__":
    main()
