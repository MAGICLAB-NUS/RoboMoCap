"""Canonical spatial frame: Z-up metres, levelled per Nokov capture block.

    p_canon = R_level @ M_zup @ p_nokov * 0.001,   M_zup: (x, y, z) -> (x, -z, y)

* Z-up: a proper rotation (det +1); a plain y/z swap would mirror the body.
* Tilt: the Nokov ground plane is tilted by ~0.7-0.9 deg. It is fitted once per capture block from foot
  contacts pooled over every take of that block, one intercept per (session, marker). The released planes
  ship in robomocap/data/capture_blocks.json; ``planes`` refits them from the synced sessions in --work
  (needs the whole block for the same result) and writes <work>/capture_blocks.json, which then takes precedence.
* Floor: z = 0 at the Nokov origin after levelling; planted foot markers read their true height (~25-35 mm).
* Validation: the head accelerometer at rest, rotated into the levelled frame, must point along +z.

Writes per session: mocap_zup.npz, tracker0_zup.npz, rig_zup.npz, cameras_zup.npz (with a rig),
mocap_body1_zup.npz (HH), meta.json['canonical'].

    python -m robomocap.calib.canonical run 'actions/*/P01/*'
    python -m robomocap.calib.canonical planes                  # refit block planes from <work>
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from .. import paths
import numpy as np
from scipy.spatial.transform import Rotation

from ..io.calibration import server_cameras
from ..io.session import HEAD_VIEWS as HEAD_CAMS, Session, discover, file_state
from .rig import capture_block, load_rig

M_ZUP = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
SOLE = ("LToe", "RToe", "LMT1", "RMT1", "LMT5", "RMT5", "LHeel", "RHeel")
CONTACT_SPEED_MM_S, CONTACT_HEIGHT_MM = 50.0, 40.0
SAMPLES_PER_SESSION = 6000
PLANE_TRIM_MM = 15.0
MIN_EXTENT_M = 1.0
STATIC_DPS = 5.0


# ------------------------------------------------------------------ block planes

def session_block(s: Session) -> str | None:
    p = s.mocap(f"{s.main_body()}.trc")
    return capture_block(p) if p and file_state(p)[0] == "ok" else None


def collect_contacts(data_root: str, rel: str, work_root: str) -> dict:
    """Foot-contact samples (Nokov mm: x, y_up, z) with a (session, marker) id, plus the block."""
    s = Session(Path(data_root), rel)
    wd = Path(work_root) / rel
    meta = json.loads((wd / "meta.json").read_text())
    block = session_block(s)
    out = {"session": rel, "source": s.source, "block": block or meta.get("batch"),
           "block_source": "trc" if block else "batch", "pts": None}
    mo = np.load(wd / "mocap.npz")
    if "markers_mm" not in mo.files:
        return out
    names = list(mo["marker_names"])
    idx = [names.index(n) for n in SOLE if n in names]
    P = mo["markers_mm"][:, idx].astype(float)
    rate = meta["time_base"]["mocap_rate_hz"]
    speed = np.linalg.norm(np.diff(P, axis=0), axis=-1) * rate
    P = P[1:]
    h = P[..., 1]
    with np.errstate(invalid="ignore"):
        low = np.nanpercentile(h, 2, axis=0)
        contact = (h < low + CONTACT_HEIGHT_MM) & (speed < CONTACT_SPEED_MM_S) & np.isfinite(h)
    f, m = np.nonzero(contact)
    if len(f) > SAMPLES_PER_SESSION:
        keep = np.random.default_rng(0).choice(len(f), SAMPLES_PER_SESSION, replace=False)
        f, m = f[keep], m[keep]
    out["pts"] = P[f, m].tolist()
    present = [n for n in SOLE if n in names]
    out["marker"] = [present[k] for k in m]
    return out


def fit_block_plane(samples: list[dict]) -> dict:
    """Plane y = a x + b z + c_(session,marker) through pooled contacts, trimmed; returns the normal."""
    pts, ids, keys = [], [], {}
    for s in samples:
        if not s.get("pts"):
            continue
        for p, mk in zip(s["pts"], s["marker"]):
            pts.append(p)
            ids.append(keys.setdefault((s["session"], mk), len(keys)))
    if len(pts) < 500:
        return {"status": "too few contacts", "n": len(pts)}
    P = np.array(pts) / 1000.0
    ids = np.array(ids)
    ext = np.percentile(P[:, [0, 2]], 97.5, axis=0) - np.percentile(P[:, [0, 2]], 2.5, axis=0)
    if ext.min() < MIN_EXTENT_M:
        return {"status": f"contacts span only {ext.min():.2f} m", "n": len(P), "extent_m": ext.round(2).tolist()}
    keep = np.ones(len(P), bool)
    for _ in range(4):
        A = np.zeros((keep.sum(), 2 + len(keys)))
        A[:, 0], A[:, 1] = P[keep, 0], P[keep, 2]
        A[np.arange(keep.sum()), 2 + ids[keep]] = 1.0
        coef, *_ = np.linalg.lstsq(A, P[keep, 1], rcond=None)
        full = np.zeros((len(P), 2 + len(keys)))
        full[:, 0], full[:, 1] = P[:, 0], P[:, 2]
        full[np.arange(len(P)), 2 + ids] = 1.0
        res = P[:, 1] - full @ coef
        keep = np.abs(res) < PLANE_TRIM_MM / 1000.0
    a, b = coef[0], coef[1]
    n = np.array([-a, 1.0, -b])
    n /= np.linalg.norm(n)
    return {"status": "ok", "n": int(len(P)), "used": int(keep.sum()), "extent_m": ext.round(2).tolist(),
            "sessions": len({s["session"] for s in samples if s.get("pts")}),
            "slope_x": float(a), "slope_z": float(b), "normal_nokov": n.tolist(),
            "tilt_deg": float(np.degrees(np.arccos(n[1]))), "resid_mm_std": float(np.std(res[keep]) * 1000)}


def level_rotation(normal_nokov) -> np.ndarray:
    """Minimal rotation taking the (Z-up) floor normal to +z."""
    n = M_ZUP @ np.asarray(normal_nokov, float)
    z = np.array([0.0, 0.0, 1.0])
    v = np.cross(n, z)
    s, c = np.linalg.norm(v), float(n @ z)
    if s < 1e-12:
        return np.eye(3)
    return Rotation.from_rotvec(v / s * np.arctan2(s, c)).as_matrix()


def fit_planes(contacts: list[dict]) -> dict:
    """Block planes; contacts without a TRC block take the nearest-in-time session of the same date."""
    def clock_s(src: str) -> int:
        hms = src.rsplit("/", 1)[-1].split("_")[1] if "_" in src else ""
        return int(hms[:2]) * 3600 + int(hms[2:4]) * 60 + int(hms[4:6]) if hms.isdigit() and len(hms) == 6 else 0
    known = [c for c in contacts if c["block_source"] == "trc"]
    for c in contacts:
        if c["block_source"] != "trc":
            same = [k for k in known if k["source"].split("/")[0] == c["source"].split("/")[0]]
            if same:
                near = min(same, key=lambda k: abs(clock_s(k["source"]) - clock_s(c["source"])))
                c["block"], c["block_source"] = near["block"], f"nearest session {near['source'].rsplit('/', 1)[-1]}"
    by_block = defaultdict(list)
    for c in contacts:
        by_block[c["block"]].append(c)
    blocks = {}
    for name, cs in sorted(by_block.items()):
        fit = fit_block_plane(cs)
        fit.update(name=name, source="trc header" if any(c["block_source"] == "trc" for c in cs) else cs[0]["block_source"])
        if fit["status"] == "ok":
            fit["R_level"] = level_rotation(fit["normal_nokov"]).tolist()
        blocks[name] = fit
    for name, fit in blocks.items():  # unfittable blocks borrow the plane of their upload date
        if fit["status"] != "ok":
            donors = [f for n, f in blocks.items() if n != name and n.startswith(name[:8]) and f["status"] == "ok"]
            if donors:
                fit.update(R_level=donors[0]["R_level"], tilt_deg=donors[0]["tilt_deg"], borrowed_from=donors[0]["name"])
    return blocks


def load_blocks(work: Path) -> dict:
    p = work / "capture_blocks.json"
    p = p if p.is_file() else paths.CONFIG / "capture_blocks.json"
    return json.loads(p.read_text())["blocks"]


def block_for(s: Session, blocks: dict) -> tuple[dict, str]:
    """Plane of the session's capture block (TRC header); else a block of the same date; else unlevelled."""
    name = session_block(s)
    if name and name in blocks:
        return blocks[name], "trc"
    date = s.source.split("/")[0]
    same = [b for n, b in blocks.items() if b.get("R_level") and (n.startswith(date[4:]) or n.startswith(date))]
    if same:
        return same[0], f"same date ({same[0]['name']})"
    return {"name": name or "unknown", "status": "no plane"}, "none"


# ------------------------------------------------------------------ per session

def interp_pose(t_src, R_src: Rotation, p_src, valid, t_q):
    """Pose at query times from neighbouring valid frames only (never across gaps)."""
    i = np.clip(np.searchsorted(t_src, t_q) - 1, 0, len(t_src) - 2)
    w = (t_q - t_src[i]) / (t_src[i + 1] - t_src[i])
    ok = valid[i] & valid[i + 1] & (w >= 0) & (w <= 1)
    R0, R1 = R_src[i], R_src[i + 1]
    R = R0 * Rotation.from_rotvec((R0.inv() * R1).as_rotvec() * w[:, None])
    p = p_src[i] * (1 - w[:, None]) + p_src[i + 1] * w[:, None]
    return R, p, ok


def write_session(wd: Path, block: dict, rig: dict | None, cal: dict | None, block_src: str) -> dict:
    meta = json.loads((wd / "meta.json").read_text())
    R_lev = np.array(block["R_level"]) if block.get("R_level") else np.eye(3)
    R_c = R_lev @ M_ZUP
    res = {"session": meta["session"], "block": block["name"]}

    mo = np.load(wd / "mocap.npz")
    pos = np.einsum("ij,fsj->fsi", R_c, mo["positions_mm"].astype(float)) / 1000.0
    q = mo["quaternions_xyzw"].reshape(-1, 4).astype(float)
    good = np.isfinite(q).all(1) & (np.linalg.norm(q, axis=1) > 0.5)
    qo = np.full_like(q, np.nan)
    qo[good] = (Rotation.from_matrix(R_c) * Rotation.from_quat(q[good])).as_quat()
    out = dict(t=mo["t"], frame_index=mo["frame_index"], segment_names=mo["segment_names"], parents=mo["parents"],
               positions_m=pos.astype(np.float32), quaternions_xyzw=qo.reshape(mo["quaternions_xyzw"].shape).astype(np.float32),
               valid=mo["valid"])
    floor = {}
    if "markers_mm" in mo.files:
        mk = np.einsum("ij,fmj->fmi", R_c, mo["markers_mm"].astype(float)) / 1000.0
        out.update(marker_names=mo["marker_names"], markers_m=mk.astype(np.float32), markers_frame_index=mo["markers_frame_index"])
        names = list(mo["marker_names"])
        idx = [names.index(n) for n in SOLE if n in names]
        with np.errstate(invalid="ignore"):
            zs = mk[:, idx, 2]
            floor = {"sole_marker_p1_mm": round(float(np.nanpercentile(zs, 1) * 1000), 1),
                     "headtop_p95_mm": round(float(np.nanpercentile(mk[:, names.index("HeadTop"), 2], 95) * 1000), 1)
                     if "HeadTop" in names else None}
    np.savez_compressed(wd / "mocap_zup.npz", **out)
    if (wd / "mocap_body1.npz").is_file():  # second person (HH takes)
        m1 = np.load(wd / "mocap_body1.npz")
        q1 = m1["quaternions_xyzw"].reshape(-1, 4).astype(float)
        g1 = np.isfinite(q1).all(1) & (np.linalg.norm(q1, axis=1) > 0.5)
        qo1 = np.full_like(q1, np.nan)
        qo1[g1] = (Rotation.from_matrix(R_c) * Rotation.from_quat(q1[g1])).as_quat()
        np.savez_compressed(wd / "mocap_body1_zup.npz", t=m1["t"], frame_index=m1["frame_index"],
                            segment_names=m1["segment_names"], parents=m1["parents"],
                            positions_m=(np.einsum("ij,fsj->fsi", R_c, m1["positions_mm"].astype(float)) / 1000.0).astype(np.float32),
                            quaternions_xyzw=qo1.reshape(m1["quaternions_xyzw"].shape).astype(np.float32), valid=m1["valid"],
                            marker_names=m1["marker_names"], markers_frame_index=m1["markers_frame_index"],
                            markers_m=(np.einsum("ij,fmj->fmi", R_c, m1["markers_mm"].astype(float)) / 1000.0).astype(np.float32))

    tk = np.load(wd / "tracker0.npz")
    q = tk["quaternion_xyzw"].astype(float)
    okq = tk["valid"] & np.isfinite(q).all(1) & (np.linalg.norm(q, axis=1) > 0.5)
    q_safe = np.where(okq[:, None], q, [0, 0, 0, 1])
    R_wt = Rotation.from_matrix(R_c) * Rotation.from_quat(q_safe)
    p_wt = (R_c @ (tk["position_mm"].astype(float) / 1000.0).T).T
    np.savez_compressed(wd / "tracker0_zup.npz", t=tk["t"], frame_index=tk["frame_index"], position_m=p_wt.astype(np.float32),
                        quaternion_xyzw=R_wt.as_quat().astype(np.float32), valid=okq)

    grav = None
    no_rig = rig if rig and rig.get("no_rig") else None
    if no_rig:
        for f in ("rig_zup.npz", "cameras_zup.npz"):
            (wd / f).unlink(missing_ok=True)
        rig = None
    if rig:
        R_ti = Rotation.from_matrix(np.array(rig["R_tracker0_imu0"]))
        p_ti = np.array(rig["p_tracker0_imu0_m"])
        R_wi = R_wt * R_ti
        p_wi = p_wt + R_wt.apply(p_ti)
        T = np.tile(np.eye(4, dtype=np.float32), (len(p_wi), 1, 1))
        T[:, :3, :3], T[:, :3, 3] = R_wi.as_matrix(), p_wi
        np.savez_compressed(wd / "rig_zup.npz", t=tk["t"], T_world_imu0=T, valid=okq)

        g = np.load(wd / "imu_head_right.npz")
        still = np.interp(g["t_acc"], g["t_gyro"], np.linalg.norm(g["gyro_rad_s"], axis=1)) < np.deg2rad(STATIC_DPS)
        ta, acc = g["t_acc"][still], g["acc_m_s2"][still].astype(float)
        Rq, _, okg = interp_pose(tk["t"], R_wi, p_wi, okq, ta)
        if okg.sum() > 200:
            mean = Rq[okg].apply(acc[okg]).mean(axis=0)
            R_raw = Rotation.from_matrix(M_ZUP) * Rotation.from_quat(q_safe)
            Rq_raw, _, _ = interp_pose(tk["t"], R_raw * R_ti, p_wi, okq, ta)
            mean_raw = Rq_raw[okg].apply(acc[okg]).mean(axis=0)
            ang = lambda v: float(np.degrees(np.arccos(np.clip(v[2] / np.linalg.norm(v), -1, 1))))
            grav = {"static_samples": int(okg.sum()), "g_world_mean_m_s2": np.round(mean, 4).tolist(),
                    "tilt_from_z_deg": round(ang(mean), 3), "tilt_from_z_deg_before_levelling": round(ang(mean_raw), 3),
                    "magnitude_m_s2": round(float(np.linalg.norm(mean)), 4)}

        T_tc_all = rig.get("T_tracker0_cam", {})
        if cal or T_tc_all:
            cal = cal or {}
            cams = {}
            for cam in HEAD_CAMS:
                vp = wd / f"video_{cam}.npz"
                if (cam not in cal and cam not in T_tc_all) or not vp.is_file():
                    continue
                vt = np.load(vp)["t"]
                if cam in T_tc_all:  # provider: camera directly in Tracker0
                    Rq, pq, okc = interp_pose(tk["t"], R_wt, p_wt, okq, vt)
                    T_rel = np.array(T_tc_all[cam], float)
                else:
                    Rq, pq, okc = interp_pose(tk["t"], R_wi, p_wi, okq, vt)
                    T_rel = np.linalg.inv(np.array(cal[cam]["extrinsics"]["T_cam_imu"], float))
                Tw = np.tile(np.eye(4), (len(vt), 1, 1))
                Tw[:, :3, :3], Tw[:, :3, 3] = Rq.as_matrix(), pq
                cams[f"t_{cam}"] = vt
                cams[f"T_world_{cam}"] = (Tw @ T_rel).astype(np.float32)
                cams[f"valid_{cam}"] = okc
            if cams:
                np.savez_compressed(wd / "cameras_zup.npz", **cams)
                res["cameras"] = sorted(k[8:] for k in cams if k.startswith("T_world_"))

    T_c = np.eye(4)
    T_c[:3, :3] = R_c * 0.001  # nokov mm -> canonical m, rotation included
    meta["canonical"] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(), "generated_by": "robomocap.calib.canonical",
        "frame": "Z-up, metres, levelled per Nokov capture block; z = 0 at the Nokov origin; x/y heading as Nokov (global, not per-take)",
        "R_canon_nokov": np.round(R_c, 10).tolist(), "scale_nokov_to_canon": 0.001,
        "T_canon_nokov_mm": np.round(T_c, 12).tolist(),
        "block": block["name"], "block_assignment": block_src, "tilt_removed_deg": block.get("tilt_deg"),
        "plane_status": block.get("status"),
        "floor": floor, "gravity_check": grav,
        "rig_tracker_definition": rig.get("definition") if rig else None,
        "rig_check": {k: v for k, v in (rig or no_rig or {}).get("rig_check", {}).items() if k in ("status", "gyro_deg", "dropped_marker")} or None,
        "camera_pose_source": ("provider T_tracker0_cam" if rig.get("T_tracker0_cam") else "T_tracker0_imu0 @ inv(T_cam_imu)")
        if res.get("cameras") else None,
        "files": ["mocap_zup.npz", "tracker0_zup.npz"] + (["rig_zup.npz"] if rig else []) + (["cameras_zup.npz"] if res.get("cameras") else [])
        + (["mocap_body1_zup.npz"] if (wd / "mocap_body1.npz").is_file() else []),
    }
    (wd / "meta.json").write_text(json.dumps(meta, indent=2, default=float) + "\n")
    return res | {"status": "ok", "gravity": grav, "floor": floor, "rig": bool(rig)}


def process_session(data_root: str, rel: str, work_root: str, blocks: dict) -> dict:
    data_root, wd = Path(data_root), Path(work_root) / rel
    s = Session(data_root, rel)
    block, src = block_for(s, blocks)
    meta = json.loads((wd / "meta.json").read_text())
    dev = (meta.get("device_ids") or {}).get("main")
    return write_session(wd, block, load_rig(wd), server_cameras(data_root / "calibration", str(dev)), src)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "planes"])
    ap.add_argument("patterns", nargs="*")
    ap.add_argument("--data", type=Path, default=paths.DATA)
    ap.add_argument("--work", type=Path, default=paths.WORK)
    ap.add_argument("--jobs", type=int, default=6)
    args = ap.parse_args()
    data, work = args.data.resolve(), args.work.resolve()
    rels = [r for r in discover(data, args.patterns) if (work / r / "meta.json").is_file()]
    print(f"{len(rels)} synced session(s)")
    if args.cmd == "planes":
        with cf.ProcessPoolExecutor(max_workers=args.jobs) as pool:
            contacts = list(pool.map(collect_contacts, [str(data)] * len(rels), rels, [str(work)] * len(rels)))
        blocks = fit_planes(contacts)
        (work / "capture_blocks.json").write_text(json.dumps(
            {"generated_at_utc": datetime.now(timezone.utc).isoformat(), "blocks": blocks}, indent=2) + "\n")
        for name, f in blocks.items():
            tilt = f"{f['tilt_deg']:.3f}" if f.get("tilt_deg") is not None else "-"
            print(f"  {name:26} {f.get('sessions', 0):>5} takes  tilt {tilt:>7} deg  {f['status']}"
                  f"{' -> borrowed ' + f['borrowed_from'] if f.get('borrowed_from') else ''}")
        print(f"-> {work / 'capture_blocks.json'}")
        return 0
    blocks = load_blocks(work)
    with cf.ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futs = {pool.submit(process_session, str(data), r, str(work), blocks): r for r in rels}
        for i, f in enumerate(cf.as_completed(futs), 1):
            try:
                r = f.result()
            except Exception as e:
                print(f"  [{i}/{len(futs)}] {futs[f]:52} ERROR {type(e).__name__}: {e}")
                continue
            g = r.get("gravity")
            print(f"  [{i}/{len(futs)}] {r['session']:52} {r['block']:22} floor {r['floor'].get('sole_marker_p1_mm')} mm  "
                  + (f"gravity {g['tilt_from_z_deg']:.2f} deg (before {g['tilt_from_z_deg_before_levelling']:.2f})" if g else "no gravity check"),
                  flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
