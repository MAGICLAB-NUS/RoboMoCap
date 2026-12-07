"""Undo Nokov In/Out label swaps on the wrist and hand markers, before refitting SMPL-X.

Nokov sometimes swaps both In/Out pairs of one arm (?HandIn<->?HandOut and ?WristIn<->?WristOut) for
seconds at a time, typically while the hand is pressed on a surface. The labelled tracks drift to the
opposite side over ~1 s instead of jumping, the marker fit follows them and turns forearm + wrist ~180 deg
(elbow ~90 + wrist ~90). Found on 20260915/SM27/..._session62: markers implied a 160-170 deg arm turn at
each stretch edge while the wrist gyro measured 6-16 deg; with both pairs swapped back, the IMU/GSI hand
orientation fits the four markers at 11 mm (labels as exported: 31 mm at best).

Detection per hand, on the current fit (smplx.npz from the unmodified markers):
  imu   gravity from the wrist IMU (1 s mean) vs world up in the SMPL-X wrist frame, after a per-session
        constant sensor->wrist rotation: < 60 deg ok, > 120 deg flipped
  gsi   GSI MANO root (gsi_hand/head/hands.npz) vs SMPL-X wrist after their constant offset: < 30 ok,
        > 150 flipped; fills frames the IMU leaves undecided (or the hand has no IMU)
A stretch is a run of flipped frames with no ok frame inside; kept when >= --min-dur and confirmed by the
markers (hand pair across-axis turned > 120 deg about the forearm vs the neighbouring ok frames).

Correction (mocap.npz and mocap_zup.npz, originals kept as mocap_orig.npz / mocap_zup_orig.npz):
  * inside a stretch, both In/Out pairs of that arm swapped back
  * --margin s around each edge (the drift): those four markers set to NaN
  * Nokov ForeArm / Hand segment quaternions set to NaN over the stretch + margins, so the fit seeds those
    frames from its own marker solve instead of Nokov's flipped skeleton (egomocap/fit.py skips NaN segments)
Report in meta.json['marker_relabel']. Runs on a first fit (smplx.npz); then refit and redo the hands:
    python -m robomocap.fit.smplx run <session> --force

Usage:
    python -m robomocap.fit.relabel 20260915/SM27/20260915_052926_session62 --dry-run
    python -m robomocap.fit.relabel <patterns> [--redo] [--applied-list refit.txt]
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

from .. import paths
import numpy as np

from ..io.session import discover

SIDES = {"left": ("L", 0, "Left"), "right": ("R", 1, "Right")}   # marker prefix, smplx slot, Nokov segment prefix
GRID = 4                                                            # 120 Hz smplx -> 30 Hz detection grid
SWAP_MAX_DEG = 45          # IMU vs marker hand frame with swapped labels must agree to this
SWAP_MARGIN_DEG = 60       # ... and beat the labels as exported by this much


def vang(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    c = np.einsum("ij,ij->i", a, b) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def mang(R: np.ndarray) -> np.ndarray:
    return np.degrees(np.arccos(np.clip((np.trace(R, axis1=-2, axis2=-1) - 1) / 2, -1, 1)))


def kabsch(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """R with R @ A_i ~ B_i."""
    U, _, Vt = np.linalg.svd(B.T @ A)
    return U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt


def imu_gravity(sess: Path, side: str, t: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Gravity in the wrist IMU frame (1 s mean of the accelerometer) and where it is usable."""
    f = sess / f"imu_wrist_{side}.npz"
    if not f.is_file():
        return None
    im = np.load(f)
    ta, acc = im["t_acc"], im["acc_m_s2"].astype(float)
    if len(ta) < 1000:
        return None
    c = np.vstack([np.zeros((1, 3)), np.cumsum(acc, 0)])
    lo, hi = np.searchsorted(ta, t - 0.5), np.searchsorted(ta, t + 0.5)
    g = (c[hi] - c[lo]) / np.maximum(hi - lo, 1)[:, None]
    return g, (hi - lo > 50) & (np.abs(np.linalg.norm(g, axis=1) - 9.81) < 1.0)


def imu_labels(sess: Path, side: str, t: np.ndarray, Rw: np.ndarray, ok_fit: np.ndarray) -> np.ndarray | None:
    gi = imu_gravity(sess, side, t)
    if gi is None:
        return None
    g, ok = gi
    ok = ok & ok_fit
    if ok.sum() < 300:
        return None
    up = Rw[:, 2, :]                                              # world +z in the wrist frame
    sel = ok.copy()
    for _ in range(3):
        Q = kabsch(g[sel], up[sel])
        e = vang(g @ Q.T, up)
        sel = ok & (e < 60)
    lab = np.zeros(len(t), np.int8)
    lab[ok & (e < 60)] = 1
    lab[ok & (e > 120)] = -1
    return lab


def gsi_labels(sess: Path, slot: int, t: np.ndarray, Rw: np.ndarray, ok_fit: np.ndarray) -> np.ndarray | None:
    f = sess / "gsi_hand" / "head" / "hands.npz"
    if not f.is_file():
        return None
    h = np.load(f)
    use = (h["exists_3d"][:, slot] > 0.5) & np.isfinite(h["global_orient"][:, slot, 0]).all((1, 2))
    if use.sum() < 100:
        return None
    Rg = np.einsum("nij,njk->nik", h["T_world_cam"][use, :3, :3].astype(float), h["global_orient"][use, slot, 0].astype(float))
    tg = h["t"][use]
    k = np.clip(np.searchsorted(t, tg), 1, len(t) - 1)
    k = np.where(np.abs(t[k - 1] - tg) < np.abs(t[k] - tg), k - 1, k)
    near = np.abs(t[k] - tg) < 0.02
    k, Rg = k[near], Rg[near]
    off = np.einsum("nji,njk->nik", Rw[k], Rg)                    # R_smplx^T R_gsi
    d = mang(off)
    good = (d < 60) & ok_fit[k]
    if good.sum() < 50:
        return None
    U, _, Vt = np.linalg.svd(off[good].sum(0))
    M = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    dev = mang(np.einsum("ji,njk->nik", M, off))
    lab = np.zeros(len(t), np.int8)
    lab[k[(dev < 30) & ok_fit[k]]] = 1
    lab[k[(dev > 150) & ok_fit[k]]] = -1
    return lab


def stretches(t: np.ndarray, lab: np.ndarray, min_dur: float) -> list[tuple[float, float]]:
    """Runs of -1 labels with no +1 inside; edges halfway to the neighbouring +1 frames."""
    known = np.flatnonzero(lab != 0)
    out, i = [], 0
    while i < len(known):
        if lab[known[i]] != -1:
            i += 1
            continue
        j = i
        while j + 1 < len(known) and lab[known[j + 1]] == -1:
            j += 1
        a, b = known[i], known[j]
        prev_ok = known[i - 1] if i > 0 else None
        next_ok = known[j + 1] if j + 1 < len(known) else None
        t0 = (t[prev_ok] + t[a]) / 2 if prev_ok is not None else t[a] - 0.25
        t1 = (t[b] + t[next_ok]) / 2 if next_ok is not None else t[b] + 0.25
        if t1 - t0 >= min_dur and j - i + 1 >= 8:
            out.append((float(t0), float(t1)))
        i = j + 1
    return out


def marker_up(mk: dict, rows: np.ndarray, pre: str, swap: bool) -> np.ndarray:
    """World up in a hand frame built from the four markers (across: HandIn->HandOut, along: wrist mid -> hand mid)."""
    hi, ho = mk[f"{pre}HandIn"][rows], mk[f"{pre}HandOut"][rows]
    wi, wo = mk[f"{pre}WristIn"][rows], mk[f"{pre}WristOut"][rows]
    if swap:
        hi, ho, wi, wo = ho, hi, wo, wi
    x = ho - hi
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    y = (hi + ho) / 2 - (wi + wo) / 2
    z = np.cross(x, y)
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    y = np.cross(z, x)
    return np.stack([x[:, 2], y[:, 2], z[:, 2]], 1)              # rows of R^T @ [0,0,1]


def imu_swap_test(g: np.ndarray, okg: np.ndarray, lab: np.ndarray, mk: dict, rows: np.ndarray, pre: str,
                  t: np.ndarray, t0: float, t1: float) -> dict | None:
    """IMU gravity vs the marker hand frame inside a stretch, labels as exported vs both pairs swapped.
    A constant IMU->marker-frame rotation is calibrated on the session's ok frames."""
    up_o = marker_up(mk, rows, pre, False)
    fin = np.isfinite(up_o).all(1) & okg
    good = fin & (lab == 1)
    if good.sum() < 100:
        return None
    sel = good.copy()
    for _ in range(3):
        Q = kabsch(g[sel], up_o[sel])
        e = vang(g @ Q.T, up_o)
        sel = good & (e < 45)
    core = fin & (t > t0) & (t < t1)
    if core.sum() < 5:
        return None
    up_s = marker_up(mk, rows, pre, True)
    e_o, e_s = np.median(vang(g[core] @ Q.T, up_o[core])), np.median(vang(g[core] @ Q.T, up_s[core]))
    return {"err_as_labelled_deg": round(float(e_o), 1), "err_swapped_deg": round(float(e_s), 1),
            "calib_err_deg": round(float(np.median(e[good])), 1)}


def across_angle(mk: dict, tm: np.ndarray, win_a: tuple, win_b: tuple, pre: str) -> float | None:
    """Turn of the HandIn->HandOut axis about the forearm between two time windows (median directions)."""
    def axis(w):
        s = (tm > w[0]) & (tm < w[1])
        fa = (mk[f"{pre}WristIn"][s] + mk[f"{pre}WristOut"][s]) / 2 - (mk[f"{pre}Elbow"][s] + mk[f"{pre}ElbowIn"][s]) / 2
        v = mk[f"{pre}HandOut"][s] - mk[f"{pre}HandIn"][s]
        fin = np.isfinite(fa).all(1) & np.isfinite(v).all(1)
        if fin.sum() < 10:
            return None, None
        fa, v = fa[fin] / np.linalg.norm(fa[fin], axis=1, keepdims=True), v[fin]
        v = v - fa * np.einsum("ij,ij->i", v, fa)[:, None]
        v = np.median(v / np.linalg.norm(v, axis=1, keepdims=True), 0)
        f = np.median(fa, 0)
        return v / np.linalg.norm(v), f / np.linalg.norm(f)
    va, _ = axis(win_a)
    vb, _ = axis(win_b)
    if va is None or vb is None:
        return None
    return float(np.degrees(np.arccos(np.clip(va @ vb, -1, 1))))


def process(sess: Path, sources: list[str], min_dur: float, margin: float, dry: bool, redo: bool) -> dict:
    meta = json.loads((sess / "meta.json").read_text())
    if meta.get("marker_relabel") and not redo:
        return {"status": "skipped: already relabelled (--redo to recompute from the originals)"}
    z = np.load(sess / "smplx.npz", allow_pickle=True)
    t = z["t"][::GRID]
    ok_fit = z["valid"][::GRID]
    src_mo = sess / ("mocap_orig.npz" if (sess / "mocap_orig.npz").is_file() else "mocap.npz")
    src_mz = sess / ("mocap_zup_orig.npz" if (sess / "mocap_zup_orig.npz").is_file() else "mocap_zup.npz")
    mo, mz = dict(np.load(src_mo, allow_pickle=True)), dict(np.load(src_mz, allow_pickle=True))
    names = list(map(str, mo["marker_names"]))
    mk_z = {n: mz["markers_m"][:, i].astype(float) for i, n in enumerate(map(str, mz["marker_names"]))}
    rep = {"generated_at_utc": datetime.now(timezone.utc).isoformat(), "generated_by": "robomocap.fit.relabel",
           "margin_s": margin, "sides": {}}
    edits = []
    for side, (pre, slot, segp) in SIDES.items():
        Rw = z["T_world_wrist"][::GRID, slot, :3, :3].astype(float)
        okw = ok_fit & np.isfinite(Rw).all((1, 2))
        labs = {s: (imu_labels(sess, side, t, Rw, okw) if s == "imu" else gsi_labels(sess, slot, t, Rw, okw)) for s in sources}
        used = [s for s, l in labs.items() if l is not None]
        if not used:
            rep["sides"][side] = {"status": "no IMU / GSI evidence"}
            continue
        lab = np.zeros(len(t), np.int8)
        for s in sources:                                          # earlier source wins, later ones fill
            if labs.get(s) is not None:
                lab = np.where(lab == 0, labs[s], lab)
        need = [f"{pre}{m}" for m in ("HandIn", "HandOut", "WristIn", "WristOut", "Elbow", "ElbowIn")]
        if not all(n in names for n in need):
            rep["sides"][side] = {"status": "markers missing"}
            continue
        found = []
        gi = imu_gravity(sess, side, t)
        rows = np.arange(len(z["t"]))[::GRID]                      # mocap_zup rows == smplx frames (same clock)
        for t0, t1 in stretches(t, lab, min_dur):
            core = (t0 + min(margin, (t1 - t0) / 3), t1 - min(margin, (t1 - t0) / 3))
            ref = (t0 - 2.0, t0 - 0.5) if (t > t0 - 2.0).any() and t0 - 2.0 > t[0] else (t1 + 0.5, t1 + 2.0)
            turn = across_angle(mk_z, mz["t"], ref, core, pre)
            st = imu_swap_test(gi[0], gi[1], lab, mk_z, rows, pre, t, *core) if gi is not None else None
            if st is not None:     # decisive: the IMU must clearly prefer the swapped labels
                ok = st["err_swapped_deg"] < SWAP_MAX_DEG and st["err_as_labelled_deg"] - st["err_swapped_deg"] > SWAP_MARGIN_DEG
                how = "imu"
            else:                  # no IMU: marker turn vs the neighbouring frames, strict
                ok = turn is not None and turn > 150
                how = "marker turn"
            found.append({"t0": round(t0 - t[0], 2), "t1": round(t1 - t[0], 2), "dur_s": round(t1 - t0, 2),
                          "marker_turn_deg": None if turn is None else round(turn, 0), "confirm": how,
                          **(st or {}), "applied": bool(ok)})
            if ok:
                edits.append((side, pre, segp, t0, t1))
        fl = (lab == -1).sum()
        rep["sides"][side] = {"evidence": used, "frames_ok": int((lab == 1).sum()), "frames_flipped": int(fl),
                              "stretches": found}
    rep["applied"] = sum(1 for _ in edits)
    if dry or not edits:
        return rep

    for f in ("mocap", "mocap_zup"):                               # keep the vendor export untouched once
        if not (sess / f"{f}_orig.npz").is_file():
            shutil.copy2(sess / f"{f}.npz", sess / f"{f}_orig.npz")
    seg_names = list(map(str, mo["segment_names"]))
    for arr_key, d, tkey in (("markers_mm", mo, "t"), ("markers_m", mz, "t")):
        X = d[arr_key].astype(np.float32).copy()
        tt = d[tkey]
        nm = list(map(str, d["marker_names"]))
        for side, pre, segp, t0, t1 in edits:
            inside = (tt > t0 + margin) & (tt < t1 - margin)
            edge = ((tt >= t0 - margin) & (tt <= t0 + margin)) | ((tt >= t1 - margin) & (tt <= t1 + margin))
            for a, b in (("HandIn", "HandOut"), ("WristIn", "WristOut")):
                ia, ib = nm.index(pre + a), nm.index(pre + b)
                X[inside, ia], X[inside, ib] = X[inside, ib].copy(), X[inside, ia].copy()
                X[edge, ia] = np.nan
                X[edge, ib] = np.nan
        d[arr_key] = X
    Q = mo["quaternions_xyzw"].astype(np.float32).copy()
    for side, pre, segp, t0, t1 in edits:
        span = (mo["t"] >= t0 - margin) & (mo["t"] <= t1 + margin)
        for s in (f"{segp}ForeArm", f"{segp}Hand"):
            Q[span, seg_names.index(s)] = np.nan
    mo["quaternions_xyzw"] = Q
    np.savez_compressed(sess / "mocap.npz", **mo)
    np.savez_compressed(sess / "mocap_zup.npz", **mz)
    meta["marker_relabel"] = rep
    (sess / "meta.json").write_text(json.dumps(meta, indent=2, default=float) + "\n")
    return rep


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("patterns", nargs="*")
    ap.add_argument("--data", type=Path, default=paths.DATA)
    ap.add_argument("--work", type=Path, default=paths.WORK)
    ap.add_argument("--sources", default="imu,gsi", help="evidence, in priority order")
    ap.add_argument("--min-dur", type=float, default=0.5, help="shortest stretch kept, s")
    ap.add_argument("--margin", type=float, default=0.75, help="masked drift window around each edge, s")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--redo", action="store_true", help="recompute from mocap_orig.npz even if already relabelled")
    ap.add_argument("--applied-list", type=Path, help="write the sessions that got relabelled here (input for the refit)")
    args = ap.parse_args()
    work = args.work.resolve()
    sessions = [work / r for r in discover(args.data.resolve(), args.patterns) if (work / r / "smplx.npz").is_file()]
    if not sessions:
        sys.exit("no sessions with smplx.npz match")
    n_app, applied = 0, []
    for p in sessions:
        r = process(p, args.sources.split(","), args.min_dur, args.margin, args.dry_run, args.redo)
        n_app += bool(r.get("applied"))
        if r.get("applied"):
            applied.append(str(p.relative_to(work)))
        print(f"== {p.relative_to(work)}: " + (r["status"] if "status" in r else f"{r['applied']} stretch(es) " + ("found" if args.dry_run else "relabelled")))
        for side, s in r.get("sides", {}).items():
            if "stretches" in s:
                print(f"   {side:5} evidence {'+'.join(s['evidence'])}, flipped frames {s['frames_flipped']}/{s['frames_ok'] + s['frames_flipped']}")
                for x in s["stretches"]:
                    ie = f", IMU err labelled {x['err_as_labelled_deg']} / swapped {x['err_swapped_deg']} deg" if "err_swapped_deg" in x else ""
                    print(f"      {x['t0']:7.2f}-{x['t1']:7.2f} s ({x['dur_s']:5.2f} s) marker turn {x['marker_turn_deg']} deg{ie} -> {'swap' if x['applied'] else 'not confirmed, left'}")
            else:
                print(f"   {side:5} {s.get('status')}")
    if args.applied_list and not args.dry_run:
        args.applied_list.write_text("\n".join(applied) + ("\n" if applied else ""))
        print(f"wrote {len(applied)} session(s) to {args.applied_list}")
    print(f"\n{n_app}/{len(sessions)} sessions with relabelled stretches" + (" (dry run)" if args.dry_run else
          "; refit them: python -m robomocap.fit.smplx run <session> --force"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
