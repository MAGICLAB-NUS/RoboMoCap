"""Build per-session caches: observations/ (sensor inputs + oracle head pose) and labels/ (mocap references).

python -m fmf.reconstruction.data.prepare --workers 12
"""
import argparse
import json
import os
import re
from multiprocessing import Pool

import numpy as np
from scipy.spatial.transform import Rotation

from fmf.reconstruction.data import session_io as ds
from fmf.reconstruction.common import CACHE, DATA, IMU_HZ, LABEL_HZ, LABEL_VERSION, cache_dir, interp_valid
from fmf.reconstruction.data.labels import INTERVAL_FIELDS, VERSIONS, compute_labels

IMUS = ("imu_head_right", "imu_head_left")
GEOM_FIELDS = ("vel_local3", "acc_local3", "angvel3", "gravity_local3", "height1")


def session_key(session):
    return session.removeprefix("EgoMotionActions/").removeprefix("actions/").replace("/", "__")


def load_imu(sdir, name, t):
    z = ds.imu(sdir, name)
    a, va = interp_valid(z["t_acc"], z["acc_m_s2"], np.ones(len(z["t_acc"]), bool), t, 0.02)
    g, vg = interp_valid(z["t_gyro"], z["gyro_rad_s"], np.ones(len(z["t_gyro"]), bool), t, 0.02)
    ok = va & vg
    x = np.concatenate([a, g], 1)
    x[~ok] = 0
    return x.astype(np.float32), ok


def head_geometry(sdir, t, source=None):
    """Head pose of IMU0 in a gravity-aligned z-up world and its 13 derived channels at 100 Hz.
    source=None reads the oracle rig pose; otherwise a VIO npz with the same keys (t, T_world_imu0, valid)."""
    r = source if isinstance(source, dict) else np.load(source) if source else ds.rig(sdir)
    T, ok = r["T_world_imu0"].astype(np.float64), r["valid"].astype(bool)
    ok &= np.isfinite(T).all((1, 2))
    q = np.zeros((len(T), 4))
    q[ok] = Rotation.from_matrix(T[ok, :3, :3]).as_quat()
    for i in range(1, len(q)):  # sign continuity for nlerp
        if np.dot(q[i], q[i - 1]) < 0:
            q[i] = -q[i]
    q_i, vq = interp_valid(r["t"], q, ok, t, 0.05)
    p_i, vp = interp_valid(r["t"], T[:, :3, 3], ok, t, 0.05)
    valid = vq & vp
    n = len(t)
    pos = np.where(valid[:, None], p_i, 0.0)
    R = np.tile(np.eye(3), (n, 1, 1))
    if valid.any():
        R[valid] = Rotation.from_quat(q_i[valid] / np.linalg.norm(q_i[valid], axis=1, keepdims=True)).as_matrix()
    fwd = -R[:, :, 1]  # IMU0 -y points forward (checked against head markers)
    yaw = np.arctan2(fwd[:, 1], fwd[:, 0])
    hz = LABEL_HZ
    vel = np.zeros((n, 3))
    vel[2:-2] = (pos[4:] - pos[:-4]) * hz / 4
    acc = np.zeros((n, 3))
    acc[2:-2] = (vel[4:] - vel[:-4]) * hz / 4
    w = np.zeros((n, 3))
    w[1:-1] = Rotation.from_matrix(np.einsum("nji,njk->nik", R[:-2], R[2:])).as_rotvec() * hz / 2
    Rt = np.swapaxes(R, 1, 2)
    feats = np.concatenate([
        np.einsum("nij,nj->ni", Rt, vel),
        np.einsum("nij,nj->ni", Rt, acc),
        w,
        np.einsum("nij,j->ni", Rt, [0.0, 0.0, -1.0]),
        pos[:, 2:3],
    ], 1)
    # derivatives are invalid within 4 frames of any pose gap
    v2 = valid.copy()
    for k in range(1, 5):
        v2[k:] &= valid[:-k]
        v2[:-k] &= valid[k:]
    feats[~v2] = 0
    quat = Rotation.from_matrix(R).as_quat()
    quat[~valid] = [0, 0, 0, 1]
    return pos.astype(np.float32), yaw.astype(np.float32), feats.astype(np.float32), v2, quat.astype(np.float32)


def process(session, out, force=False, version=LABEL_VERSION):
    key = session_key(session)
    fo, fl = out / "observations" / f"{key}.npz", out / "labels" / f"{key}.npz"
    sdir = DATA / session
    meta = ds.meta(sdir)
    dur = float(meta["time_base"]["duration_s"])
    prim = meta.get("primitive", session.split("/")[2])
    rec = dict(session=session, key=key, actor=meta.get("participant", "unknown"), primitive=prim,
               family=re.sub(r"\d+$", "", prim), batch=meta.get("batch"), duration_s=dur)
    if fo.exists() and fl.exists() and not force:
        o = np.load(fo)
        rec.update(has_rig=bool(o["pose_valid"].any()), n_intervals=int(len(np.load(fl)["intervals"])))
        return rec
    try:
        t_imu = np.arange(int(np.floor(dur * IMU_HZ)) + 1) / IMU_HZ
        xs, vs = [], []
        for name in IMUS:
            if ds.imu(sdir, name) is not None:
                x, v = load_imu(sdir, name, t_imu)
            else:
                x, v = np.zeros((len(t_imu), 6), np.float32), np.zeros(len(t_imu), bool)
            xs.append(x)
            vs.append(v)
        lab = compute_labels(ds.mocap(sdir), dur, VERSIONS[version])
        t = lab["t"]
        rig = ds.rig(sdir)
        if rig is not None:
            pos, yaw, geom, pv, quat = head_geometry(sdir, t, rig)
        else:
            pos, yaw = np.zeros((len(t), 3), np.float32), np.zeros(len(t), np.float32)
            geom, pv = np.zeros((len(t), 13), np.float32), np.zeros(len(t), bool)
            quat = np.tile(np.array([0, 0, 0, 1], np.float32), (len(t), 1))
        np.savez(fo, t_imu=t_imu, imu=np.concatenate(xs, 1), imu_valid=np.stack(vs, 1), t=t,
                 head_pos=pos, head_yaw=yaw, head_quat=quat, geom=geom, pose_valid=pv,
                 calib_device=meta["calibration"]["device"])
        np.savez(fl, **lab)
        rec.update(has_rig=bool(pv.any()), n_intervals=int(len(lab["intervals"])))
    except Exception as e:  # keep going; failures are listed in the manifest
        rec.update(error=repr(e))
    return rec


def _job(a):
    return process(*a)


def vio_observations(key, pair, out):
    """Observation variant with the head pose from VIO (derived/fmf/vio/<pair>/<key>.npz). IMU and video inputs are
    identical; there is no floor estimate yet, so plane_valid is False."""
    src = CACHE / "vio" / pair / f"{key}.npz"
    dst = out / f"observations_vio_{pair}" / f"{key}.npz"
    if not src.exists():
        return key, "no vio"
    o = dict(np.load(out / "observations" / f"{key}.npz"))
    pos, yaw, geom, pv, quat = head_geometry(None, o["t"], src)
    o.update(head_pos=pos, head_yaw=yaw, head_quat=quat, geom=geom, pose_valid=pv,
             plane_valid=np.zeros(len(o["t"]), bool), pose_source=f"vio_{pair}")
    np.savez(dst, **o)
    return key, f"valid {pv.mean():.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--vio", default=None, help="only build the VIO observation variant for this camera pair")
    args = ap.parse_args()
    out = cache_dir()
    if args.vio:
        (out / f"observations_vio_{args.vio}").mkdir(exist_ok=True)
        keys = [f.stem for f in sorted((CACHE / "vio" / args.vio).glob("*.npz"))]
        for k in keys:
            print(*vio_observations(k, args.vio, out), flush=True)
        return
    print("label version", LABEL_VERSION, VERSIONS[LABEL_VERSION])
    for d in ("observations", "labels"):
        (out / d).mkdir(parents=True, exist_ok=True)
    sessions = ds.sessions(DATA)
    if args.limit:
        sessions = sessions[:args.limit]
    with Pool(args.workers) as pool:
        recs = []
        for i, r in enumerate(pool.imap_unordered(_job, [(s, out, args.force, LABEL_VERSION) for s in sessions], chunksize=4)):
            recs.append(r)
            if i % 200 == 0:
                print(f"{i}/{len(sessions)}", flush=True)
    recs.sort(key=lambda r: r["session"])
    (out / "manifest.json").write_text(json.dumps(dict(
        label_version=LABEL_VERSION, label_cfg=VERSIONS[LABEL_VERSION], label_fields=INTERVAL_FIELDS, geom_fields=GEOM_FIELDS, imus=IMUS, sessions=recs), indent=1))
    err = [r for r in recs if "error" in r]
    print(f"done {len(recs)} sessions, {len(err)} errors, rig {sum(r.get('has_rig', False) for r in recs)}")
    for r in err[:10]:
        print(r["session"], r["error"])


if __name__ == "__main__":
    main()
