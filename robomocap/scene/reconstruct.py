"""Static scene reconstruction of one processed session with MapAnything, in the canonical Z-up world frame.

Views: keyframes every --stride-s from the head front cameras (default left_front,right_front). Each Kalibr
equidistant fisheye frame is rectified to a 518x392 virtual pinhole (--hfov, --pitch) that MapAnything takes
without resizing. Poses are our own (cameras_zup.npz, camera-to-world, OpenCV axes):
    T_world_virt = T_world_cam @ [R_v^T | 0]
MapAnything (facebook/map-anything, V1.1) gets image + intrinsics + pose (metric) per view and predicts
per-view depth. World points use our pose, not the predicted one:
    X_world = T_world_virt @ (depth_z * K^-1 [u, v, 1])
so the scene lands in the same frame as smplx.npz, cameras_zup.npz and the object tracks. MapAnything
overestimates depth on very wide views (about 15% at 110 deg, 2% at 80 deg), so by default each view's depth is
divided by the ratio that puts its floor pixels on z = 0 (median over pixels within 0.3 m of the floor plane,
limited to +-15%); the table height next to the tracked boxes is reported as an independent check.

Dynamic content is removed per view before fusion: points within --body-clear-m of the SMPL-X mesh at that
time, and (with --objects) points inside each tracked box grown by --object-clear-m.

Stages (default all), outputs in <session>/scene/:
    infer   views.npz (frame, cam, t, K, T_world_cam, rgb, depth, conf, mask), infer.json (pose agreement)
            Views go through MapAnything in interleaved windows of at most --window views (24 GB GPU: 48 fit).
    fuse    scene_mesh.ply (GPU TSDF + marching cubes, vertex colours), occupancy.npz (int8 TSDF for qc),
            scene_points.ply (unless --no-points),
            scene.json (floor scale, floor / table checks). Reads only views.npz, so it reruns without MapAnything.
    qc      scene.json "qc": checks against the SMPL-X bodies (smplx.npz, smplx_body1.npz), sampled every --qc-step-s:
            feet: lowest vertex minus the upward-facing mesh surface under it (median over frames, ~0 when standing)
            penetration: frames with --qc-pen-min-verts or more vertices more than --qc-tol-m behind a surface in the
            TSDF (ghosts, misplaced geometry); hands are reported apart (contact, untracked objects) and do not count;
            the TSDF is only known within trunc behind surfaces, but a body crossing a surface always passes that band
            verdict pass / warn / fail per person and overall (thresholds --qc-*, provisional)

Optional stage. Needs sync, rig, canonical (cameras_zup.npz) and smplx (body clearing, qc). Environment: see
robomocap/scene/README.md (MapAnything 1.1.4, open3d, smplx, scikit-image; GPU).

    python -m robomocap.scene.reconstruct actions/locomanipulation/LM47/session_012 --tracked-objects
    python -m robomocap.scene.reconstruct <session> --objects <poses_vision.npz> --object-mesh <mesh.ply>
    python -m robomocap.scene.reconstruct <session> --stages fuse --voxel-m 0.015
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from .. import paths
import cv2
import numpy as np

from ..io.calibration import server_cameras
from ..io.session import Session, discover

MODEL_PATH = paths.MODELS
SIZE = (518, 392)  # a MapAnything 518 resolution bucket (4:3), so no crop or resize


def resolve_session(data: Path, work: Path, s: str) -> tuple[Path, Session]:
    rels = discover(data, [s])
    if len(rels) != 1:
        raise SystemExit(f"{s!r} matches {len(rels)} sessions; give exactly one")
    if not (work / rels[0] / "meta.json").is_file():
        raise SystemExit(f"no synced session at {work / rels[0]}")
    return (work / rels[0]).resolve(), Session(data, rels[0])


def virtual_camera(hfov_deg: float, pitch_deg: float):
    w, h = SIZE
    f = w / 2 / np.tan(np.deg2rad(hfov_deg / 2))
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])
    R = cv2.Rodrigues(np.array([-np.deg2rad(pitch_deg), 0.0, 0.0]))[0]  # +pitch tilts the view up
    return K, R


def fisheye_maps(entry: dict, src_wh, K_v, R_v):
    i = entry["intrinsics"]
    assert entry["distortion_model"] == "equidistant", entry["distortion_model"]
    s = src_wh[0] / i["width"]
    K = np.array([[i["fx"] * s, 0, i["cx"] * s], [0, i["fy"] * s, i["cy"] * s], [0, 0, 1.0]])
    D = np.array(entry["distortion_coeffs"], float)
    return cv2.fisheye.initUndistortRectifyMap(K, D, R_v, K_v, SIZE, cv2.CV_32FC1)


def read_frames(video: Path, frames: list[int]) -> dict[int, np.ndarray]:
    want, out = set(frames), {}
    cap = cv2.VideoCapture(str(video))
    k = 0
    while want:
        ok = cap.grab()
        if not ok:
            break
        if k in want:
            out[k] = cap.retrieve()[1]
            want.discard(k)
        k += 1
    cap.release()
    return out


class Dynamic:
    """Bodies (ego and, in HH takes, smplx_body1.npz) and tracked objects in the canonical frame at a given time, for clearing points."""

    def __init__(self, session: Path, meta: dict, objects: list | None, object_mesh: list | None):
        import smplx
        import torch
        self.torch = torch
        self.people = []
        for f in ("smplx.npz", "smplx_body1.npz"):
            if (session / f).is_file():
                sm = np.load(session / f, allow_pickle=True)
                self.people.append((sm, smplx.create(str(MODEL_PATH), model_type="smplx", gender=str(sm["gender"]),
                                                     num_betas=len(sm["betas"]), use_pca=False, flat_hand_mean=True, batch_size=1)))
        self.objs = []
        for obj_p, mesh_p in zip(objects or [], object_mesh or []):
            import trimesh
            d = np.load(obj_p, allow_pickle=True)
            T = np.array(meta["canonical"]["T_canon_nokov_mm"], float)
            C = np.eye(4)
            C[:3, :3], C[:3, 3] = T[:3, :3] * 1000.0, T[:3, 3]
            lo, hi = trimesh.load(mesh_p, force="mesh", process=False).bounds
            self.objs.append(dict(t=d["t"], state=d["state"], lo=lo, hi=hi,
                                  T=np.einsum("ij,bnjk->bnik", C, d["T_world_obj"].astype(float))))

    def body(self, t: float, sm, model):
        torch = self.torch
        k = int(np.argmin(np.abs(sm["t"] - t)))
        if not sm["valid"][k] or abs(sm["t"][k] - t) > 0.05:
            return None
        f = lambda key: torch.as_tensor(np.nan_to_num(sm[key][k:k + 1]), dtype=torch.float32)
        with torch.no_grad():
            o = model(betas=torch.as_tensor(sm["betas"], dtype=torch.float32)[None],
                      global_orient=f("global_orient"), body_pose=f("body_pose").reshape(1, -1), transl=f("transl"),
                      left_hand_pose=f("left_hand_pose").reshape(1, -1), right_hand_pose=f("right_hand_pose").reshape(1, -1))
        return o.vertices[0].numpy().astype(float)

    def clear(self, X: np.ndarray, t: float, body_m: float, obj_m: float) -> np.ndarray:
        """Boolean keep mask for world points X at time t."""
        from scipy.spatial import cKDTree
        keep = np.ones(len(X), bool)
        for sm, model in self.people:
            V = self.body(t, sm, model)
            if V is not None:
                keep &= cKDTree(V).query(X, distance_upper_bound=body_m)[0] > body_m
        for ob in self.objs:
            i = int(np.clip(np.searchsorted(ob["t"], t), 0, len(ob["t"]) - 1))
            for b in range(ob["T"].shape[0]):
                T = ob["T"][b, i]
                if ob["state"][b, i] == 0 or not np.isfinite(T).all():
                    continue
                L = (X - T[:3, 3]) @ T[:3, :3]
                keep &= ~((L > ob["lo"] - obj_m) & (L < ob["hi"] + obj_m)).all(1)
        return keep


def stage_infer(a, session: Path, meta: dict, out: Path):
    import torch
    from mapanything.models import MapAnything
    from mapanything.utils.image import preprocess_inputs

    cal = server_cameras(a.data / "calibration", meta["device_ids"]["main"])
    camz = np.load(session / "cameras_zup.npz")
    K_v, R_v = virtual_camera(a.hfov, a.pitch)
    Tv = np.eye(4)
    Tv[:3, :3] = R_v.T

    rows = []
    for cam in a.cams.split(","):
        t, T, ok = camz[f"t_{cam}"], camz[f"T_world_{cam}"].astype(float), camz[f"valid_{cam}"]
        step = max(1, int(round(a.stride_s * 30)))
        frames = [f for f in range(0, len(t), step) if ok[f] and np.isfinite(T[f]).all()]
        video = a.src.video(f"head_{cam}")
        imgs = read_frames(video, frames)
        h0, w0 = next(iter(imgs.values())).shape[:2]
        m1, m2 = fisheye_maps(cal[cam], (w0, h0), K_v, R_v)
        for f in frames:
            if f in imgs:
                rgb = cv2.cvtColor(cv2.remap(imgs[f], m1, m2, cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
                rows.append(dict(cam=cam, frame=f, t=float(t[f]), rgb=rgb, T=T[f] @ Tv))
        print(f"{cam}: {sum(r['cam'] == cam for r in rows)} views", flush=True)

    rows.sort(key=lambda r: (r["t"], r["cam"]))
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    model = MapAnything.from_pretrained(a.model).to("cuda").eval()
    # Interleaved windows (every nwin-th view), so each MapAnything call spans the whole take with wide baselines;
    # world points use our poses, so windows share a frame.
    nwin = int(np.ceil(len(rows) / a.window))
    out_k = {k: [None] * len(rows) for k in ("depth_z", "conf", "mask", "camera_poses")}
    t0 = time.time()
    for wi in range(nwin):
        sel = list(range(wi, len(rows), nwin))
        views = [dict(img=rows[j]["rgb"], intrinsics=K_v.astype(np.float32), camera_poses=rows[j]["T"].astype(np.float32),
                      is_metric_scale=torch.tensor([True])) for j in sel]
        with torch.no_grad():
            preds = model.infer(preprocess_inputs(views), memory_efficient_inference=True, use_amp=True, amp_dtype="bf16",
                                apply_mask=True, mask_edges=True, apply_confidence_mask=False)
        Tp = np.concatenate([p["camera_poses"].float().cpu().numpy() for p in preds])
        A = rows[sel[0]]["T"] @ np.linalg.inv(Tp[0])                  # window output frame = its first view
        for n, j in enumerate(sel):
            out_k["camera_poses"][j] = A @ Tp[n]
            for k in ("depth_z", "conf", "mask"):
                out_k[k][j] = preds[n][k][0].float().cpu().numpy()
        del preds
        torch.cuda.empty_cache()
        print(f"  window {wi + 1}/{nwin} ({len(sel)} views): {time.time() - t0:.1f} s", flush=True)
    print(f"MapAnything: {len(rows)} views in {nwin} windows, {time.time() - t0:.1f} s, peak GPU "
          f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)

    g = lambda k: np.stack(out_k[k])
    depth, conf, mask, Tp = g("depth_z")[..., 0], g("conf"), g("mask")[..., 0] > 0.5, g("camera_poses")
    Tin = np.stack([r["T"] for r in rows])
    # Predicted poses (each window aligned at its first view) should reproduce ours.
    def agree(A, B):
        dt = np.linalg.norm(A[:, :3, 3] - B[:, :3, 3], axis=1)
        dr = np.degrees(np.arccos(np.clip((np.einsum("nij,nij->n", A[:, :3, :3], B[:, :3, :3]) - 1) / 2, -1, 1)))
        return dict(trans_median_m=round(float(np.median(dt)), 4), trans_p95_m=round(float(np.percentile(dt, 95)), 4),
                    rot_median_deg=round(float(np.median(dr)), 3), rot_p95_deg=round(float(np.percentile(dr, 95)), 3))
    info = dict(model=a.model, views=len(rows), windows=nwin, cams=a.cams, stride_s=a.stride_s, size=SIZE, K=K_v.tolist(),
                pitch_deg=a.pitch, hfov_deg=a.hfov, pose_agreement_window_aligned=agree(Tp, Tin))
    print("pose agreement", json.dumps(info["pose_agreement_window_aligned"]), flush=True)
    np.savez_compressed(out / "views.npz", cam=[r["cam"] for r in rows], frame=[r["frame"] for r in rows],
                        t=[r["t"] for r in rows], K=K_v, T_world_cam=Tin, T_world_cam_pred=Tp,
                        rgb=np.stack([r["rgb"] for r in rows]), depth=depth.astype(np.float32),
                        conf=conf.astype(np.float16), mask=mask,
                        frame_note="T_world_cam: virtual pinhole camera (OpenCV axes) -> canonical world (Z-up, metres)")
    (out / "infer.json").write_text(json.dumps(info, indent=2) + "\n")


def floor_scale(D, M, K, T, rays, max_dt=4.0, band=0.3):
    """Depth scale that puts this view's floor pixels on z = 0 (median predicted / plane depth)."""
    rw = rays @ T[:3, :3].T
    o = T[:3, 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        dt = -o[2] / rw[..., 2]
    z = o[2] + D * rw[..., 2]
    sel = M & (dt > 0) & (dt < max_dt) & (np.abs(z) < band) & (D > 0)
    return (float(np.median(D[sel] / dt[sel])), int(sel.sum())) if sel.sum() > 2000 else (1.0, int(sel.sum()))


def tsdf_fuse(depths, rgbs, K, Tw, lo, hi, vox, trunc, chunk=1 << 23):
    """Plain TSDF on the GPU over the box [lo, hi]; returns tsdf, weight, colour grids (numpy)."""
    import torch
    dv = "cuda"
    dims = np.ceil((hi - lo) / vox).astype(int) + 1
    n = int(np.prod(dims))
    tsdf = torch.ones(n, device=dv)
    wgt = torch.zeros(n, device=dv)
    col = torch.zeros(n, 3, device=dv)
    lo_t = torch.tensor(lo, dtype=torch.float32, device=dv)
    dims_t = torch.tensor(dims, device=dv)
    h, w = depths.shape[1:]
    for i in range(len(depths)):
        D = torch.tensor(depths[i], device=dv)
        C = torch.tensor(rgbs[i], dtype=torch.float32, device=dv) / 255.0
        Tc = torch.tensor(np.linalg.inv(Tw[i]), dtype=torch.float32, device=dv)
        for s in range(0, n, chunk):
            idx = torch.arange(s, min(s + chunk, n), device=dv)
            ijk = torch.stack([idx // (dims_t[1] * dims_t[2]), (idx // dims_t[2]) % dims_t[1], idx % dims_t[2]], 1)
            X = lo_t + ijk.float() * vox
            Xc = X @ Tc[:3, :3].T + Tc[:3, 3]
            z = Xc[:, 2]
            u = torch.round(Xc[:, 0] / z.clamp(min=1e-6) * K[0, 0] + K[0, 2]).long()
            v = torch.round(Xc[:, 1] / z.clamp(min=1e-6) * K[1, 1] + K[1, 2]).long()
            ok = (z > 0.1) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
            sel = idx[ok]
            d = D[v[ok], u[ok]]
            sdf = d - z[ok]
            upd = (d > 0) & (sdf > -trunc)
            sel, sdf = sel[upd], (sdf[upd] / trunc).clamp(max=1.0)
            w0 = wgt[sel]
            tsdf[sel] = (tsdf[sel] * w0 + sdf) / (w0 + 1)
            wgt[sel] = w0 + 1
            near = sdf < 1.0
            cs = C[v[ok][upd][near], u[ok][upd][near]]
            sn = sel[near]
            col[sn] = (col[sn] * w0[near, None] + cs) / (w0[near, None] + 1)
    shape = tuple(dims)
    return tsdf.view(shape).cpu().numpy(), wgt.view(shape).cpu().numpy(), col.view(*shape, 3).cpu().numpy()


def extract_mesh(tsdf, wgt, col, lo, vox, min_faces, min_weight):
    import trimesh
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from skimage.measure import marching_cubes
    V, F, _, _ = marching_cubes(tsdf, level=0.0, mask=wgt >= min_weight, allow_degenerate=False)
    ijk = np.clip(np.round(V).astype(int), 0, np.array(tsdf.shape) - 1)
    C = (np.clip(col[ijk[:, 0], ijk[:, 1], ijk[:, 2]], 0, 1) * 255).astype(np.uint8)
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]]])
    _, lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(V), len(V))), directed=False)
    big = np.bincount(lab[F[:, 0]])
    F = F[big[lab[F[:, 0]]] >= min_faces]
    # Orient faces toward free space (positive TSDF) so back-face culling hides walls seen from outside.
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
    probe = np.clip(np.round(V[F].mean(1) + fn).astype(int), 0, np.array(tsdf.shape) - 1)
    if np.median(tsdf[probe[:, 0], probe[:, 1], probe[:, 2]]) < 0:
        F = F[:, ::-1]
    m = trimesh.Trimesh(lo + V * vox, F, vertex_colors=np.hstack([C, np.full((len(C), 1), 255, np.uint8)]), process=False)
    m.remove_unreferenced_vertices()
    return m


def stage_fuse(a, session: Path, meta: dict, out: Path):
    import open3d as o3d
    v = np.load(out / "views.npz")
    K, Tw, rgb, ts = v["K"], v["T_world_cam"], v["rgb"], v["t"]
    depth, conf, mask = v["depth"].copy(), v["conf"].astype(float), v["mask"]
    dyn = Dynamic(session, meta, a.objects, a.object_mesh)
    h, w = depth.shape[1:]
    uu, vv = np.meshgrid(np.arange(w), np.arange(h))
    rays = np.stack([(uu - K[0, 2]) / K[0, 0], (vv - K[1, 2]) / K[1, 1], np.ones_like(uu, float)], -1)
    scales, pts, cols, removed = [], [], [], 0
    for i in range(len(depth)):
        m, nf = floor_scale(depth[i], mask[i], K, Tw[i], rays)
        scales.append((m, nf))
        s = float(np.clip(m, 1 - a.max_scale_fix, 1 + a.max_scale_fix)) if a.floor_scale else 1.0
        d = depth[i] / s
        c_thr = np.percentile(conf[i][mask[i]], a.conf_pct) if mask[i].any() else np.inf
        good = mask[i] & (conf[i] >= c_thr) & (d > 0.1) & (d < a.max_depth_m)
        Xw = (rays * d[..., None]) @ Tw[i][:3, :3].T + Tw[i][:3, 3]
        idx = np.flatnonzero(good)
        Xi = Xw.reshape(-1, 3)[idx]
        keep = dyn.clear(Xi, float(ts[i]), a.body_clear_m, a.object_clear_m) & (Xi[:, 2] < a.max_z_m)
        removed += int((~keep).sum())
        good.reshape(-1)[idx[~keep]] = False
        d[~good] = 0
        depth[i] = d
        pts.append(Xw[good])
        cols.append(rgb[i][good])
    sc = np.array([s for s, _ in scales])
    print(f"cleared {removed} dynamic points; floor depth scale median {np.median(sc):.3f} "
          f"(p10 {np.percentile(sc, 10):.3f}, p90 {np.percentile(sc, 90):.3f})", flush=True)

    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.concatenate(pts)))
    pc.colors = o3d.utility.Vector3dVector(np.concatenate(cols) / 255.0)
    pc = pc.voxel_down_sample(a.voxel_m / 2)
    pc, _ = pc.remove_statistical_outlier(20, 2.0)
    if a.points:
        o3d.io.write_point_cloud(str(out / "scene_points.ply"), pc)
    else:
        (out / "scene_points.ply").unlink(missing_ok=True)  # a stale cloud would not match the new mesh
    P = np.asarray(pc.points)

    # TSDF volume: point extent, limited to --extent-m around the camera path
    cams = Tw[:, :3, 3]
    lo = np.maximum(np.percentile(P, 0.2, axis=0), cams.min(0) - a.extent_m)
    hi = np.minimum(np.percentile(P, 99.8, axis=0), cams.max(0) + a.extent_m)
    lo[2], hi[2] = -0.2, a.max_z_m
    tsdf, wgt, col = tsdf_fuse(depth, rgb, K, Tw, lo, hi, a.voxel_m, a.trunc_vox * a.voxel_m)
    mesh = extract_mesh(tsdf, wgt, col, lo, a.voxel_m, a.min_component, a.min_weight)
    mesh.export(out / "scene_mesh.ply")
    # TSDF for qc, int8 in [-100, 100] (x trunc_m = signed distance), 127 = seen by fewer than --min-weight views
    q = np.where(wgt >= a.min_weight, np.round(tsdf * 100), 127).astype(np.int8)
    np.savez_compressed(out / "occupancy.npz", tsdf_q=q, lo=lo, voxel_m=a.voxel_m, trunc_m=a.trunc_vox * a.voxel_m)
    print(f"TSDF {tsdf.shape} voxels -> mesh {len(mesh.vertices)} verts, {len(mesh.faces)} faces", flush=True)

    # Checks: floor height (mode of low points near the action) and table top next to the resting boxes at t0.
    near_c = np.linalg.norm(P[:, :2] - cams[:, :2].mean(0), axis=1) < 3.0
    low = P[near_c & (np.abs(P[:, 2]) < 0.3), 2]
    hist, edges = np.histogram(low, bins=120, range=(-0.3, 0.3))
    checks = dict(floor_z_m=round(float(edges[np.argmax(hist)] + 0.0025), 4))
    tables = []
    for ob in dyn.objs:
        lo_o, hi_o = ob["lo"], ob["hi"]
        corners = np.array([[x, y, z] for x in (lo_o[0], hi_o[0]) for y in (lo_o[1], hi_o[1]) for z in (lo_o[2], hi_o[2])])
        for b in range(ob["T"].shape[0]):
            T = ob["T"][b, 0]
            if ob["state"][b, 0] != 1 or not np.isfinite(T).all():
                continue
            base = float((corners @ T[:3, :3].T + T[:3, 3])[:, 2].min())
            r = np.linalg.norm(P[:, :2] - T[:2, 3], axis=1)
            q = P[(r < 0.3) & (np.abs(P[:, 2] - base) < 0.15), 2]
            if len(q) > 50:
                hh, ee = np.histogram(q, bins=60, range=(base - 0.15, base + 0.15))
                tables.append(dict(box=b, box_base_z_m=round(base, 4), table_z_m=round(float(ee[np.argmax(hh)] + 0.0025), 4),
                                   n_points=int(len(q))))
    if dyn.objs:
        checks["table_next_to_boxes_t0"] = tables
    info = dict(points=len(P), mesh_vertices=len(mesh.vertices), mesh_faces=len(mesh.faces), tsdf_box_m=[lo.tolist(), hi.tolist()],
                voxel_m=a.voxel_m, conf_pct=a.conf_pct, max_depth_m=a.max_depth_m, body_clear_m=a.body_clear_m,
                object_clear_m=a.object_clear_m, objects=[str(o) for o in a.objects or []], points_written=a.points,
                floor_scale=dict(enabled=a.floor_scale, median=round(float(np.median(sc)), 4),
                                 p10=round(float(np.percentile(sc, 10)), 4), p90=round(float(np.percentile(sc, 90)), 4)),
                frame="canonical world (Z-up, metres), same as smplx.npz / cameras_zup.npz", checks=checks)
    (out / "scene.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(checks, indent=1))


def stage_qc(a, session: Path, meta: dict, out: Path):
    """Checks against the mocap bodies, which the scene geometry never used: feet on the floor, no body inside the scene."""
    import trimesh
    from scipy.spatial import cKDTree
    mesh = trimesh.load(out / "scene_mesh.ply", force="mesh", process=False)
    V, N = np.asarray(mesh.vertices), np.asarray(mesh.vertex_normals)  # faces point to free space (extract_mesh)
    up = N[:, 2] > 0.8
    tree_up, V_up = cKDTree(V[up][:, :2]), V[up]
    dyn = Dynamic(session, meta, None, None)
    g = np.load(out / "occupancy.npz")
    tq, g_lo, g_vox, g_trunc = g["tsdf_q"], g["lo"], float(g["voxel_m"]), float(g["trunc_m"])
    qc = {}
    for (sm, model), who in zip(dyn.people, ("ego", "body1")):
        t_all = sm["t"][sm["valid"].astype(bool)]
        ts = np.arange(t_all[0], t_all[-1], a.qc_step_s) if len(t_all) else []
        jnt = model.lbs_weights.argmax(1).numpy()
        hand = np.isin(jnt, [20, 21, *range(25, 55)])  # wrists and fingers
        foot = np.isin(jnt, [7, 8, 10, 11])  # ankles and feet
        gaps, lows, n_body, n_foot, n_hand, depth, tt = [], [], [], [], [], [], []
        for t in ts:
            X = dyn.body(float(t), sm, model)
            if X is None:
                continue
            # 1. feet vs floor: upward surfaces under the lowest vertex, near its height
            p = X[np.argmin(X[:, 2])]
            lows.append(p[2])
            idx = tree_up.query_ball_point(p[:2], a.qc_foot_r_m)
            z = V_up[idx, 2] if idx else np.empty(0)
            z = z[(z > p[2] - 0.15) & (z < p[2] + 0.10)]
            if len(z):
                gaps.append(p[2] - np.median(z))
            # 2. penetration: TSDF at each vertex; an observed voxel behind a surface (within trunc) means inside
            ijk = np.round((X - g_lo) / g_vox).astype(int)
            ok = ((ijk >= 0) & (ijk < tq.shape)).all(1)
            v = np.full(len(X), 127, np.int8)
            v[ok] = tq[ijk[ok, 0], ijk[ok, 1], ijk[ok, 2]]
            sd = np.where(v == 127, np.inf, v / 100.0 * g_trunc)
            inside = sd < -a.qc_tol_m
            n_body.append(int((inside & ~hand).sum()))
            n_foot.append(int((inside & foot).sum()))
            n_hand.append(int((inside & hand).sum()))
            depth.append(float(-sd[inside & ~hand].min()) if n_body[-1] else 0.0)
            tt.append(float(t))
        if not lows:
            qc[who] = dict(frames=0, verdict="fail", reasons=["no valid SMPL-X frames"])
            continue
        gaps, n_body, n_foot, n_hand, depth = map(np.array, (gaps, n_body, n_foot, n_hand, depth))
        hit = n_body >= a.qc_pen_min_verts
        r = dict(frames=len(lows), step_s=a.qc_step_s,
                 feet=dict(coverage=round(len(gaps) / len(lows), 3), lowest_vertex_z_median_m=round(float(np.median(lows)), 4)),
                 penetration=dict(tol_m=a.qc_tol_m, min_verts=a.qc_pen_min_verts, frames_frac=round(float(hit.mean()), 4),
                                  verts_p95=int(np.percentile(n_body, 95)), verts_max=int(n_body.max()),
                                  depth_max_m=round(float(depth.max()), 3),
                                  worst_t_s=[round(tt[i], 2) for i in np.argsort(-n_body)[:5] if n_body[i] > 0],
                                  feet_share=round(float(n_foot[hit].sum() / max(n_body[hit].sum(), 1)), 3),
                                  hands_frames_frac=round(float((n_hand >= a.qc_pen_min_verts).mean()), 4)))
        if len(gaps):
            r["feet"].update(gap_median_m=round(float(np.median(gaps)), 4), gap_p5_m=round(float(np.percentile(gaps, 5)), 4),
                             gap_p95_m=round(float(np.percentile(gaps, 95)), 4))
        reasons, level = [], 0
        g = abs(r["feet"].get("gap_median_m", np.inf))
        if g > a.qc_feet_fail_m:
            reasons.append(f"feet {r['feet'].get('gap_median_m')} m from floor"); level = 2
        elif g > a.qc_feet_warn_m:
            reasons.append(f"feet {r['feet']['gap_median_m']} m from floor"); level = max(level, 1)
        if r["feet"]["coverage"] < 0.5:
            reasons.append(f"floor under feet found in {r['feet']['coverage']:.0%} of frames"); level = max(level, 1)
        f = r["penetration"]["frames_frac"]
        where = "mostly feet in the floor" if r["penetration"]["feet_share"] > 0.5 else "mostly above the feet"
        if f > a.qc_pen_fail:
            reasons.append(f"body inside scene in {f:.1%} of frames ({where})"); level = 2
        elif f > a.qc_pen_warn:
            reasons.append(f"body inside scene in {f:.1%} of frames ({where})"); level = max(level, 1)
        if (h := r["penetration"]["hands_frames_frac"]) > a.qc_pen_warn:  # info only: contact or untracked objects
            reasons.append(f"hands inside scene in {h:.1%} of frames (info)")
        r.update(verdict=("pass", "warn", "fail")[level], reasons=reasons)
        qc[who] = r
    if not qc:
        qc["ego"] = dict(frames=0, verdict="fail", reasons=["no smplx.npz"])
    rank = {"pass": 0, "warn": 1, "fail": 2}
    qc["verdict"] = max((r["verdict"] for r in qc.values() if isinstance(r, dict)), key=rank.get)
    info = json.loads((out / "scene.json").read_text())
    info["qc"] = qc
    (out / "scene.json").write_text(json.dumps(info, indent=2) + "\n")
    print("qc", json.dumps(qc, indent=1), flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session", help="release path or original <date>/<primitive>/<session> (one session)")
    ap.add_argument("--data", type=Path, default=paths.DATA)
    ap.add_argument("--work", type=Path, default=paths.WORK)
    ap.add_argument("--tracked-objects", action="store_true",
                    help="clear every <session>/objects/<Object>/poses_vision.npz (mesh from the release objects/)")
    ap.add_argument("--stages", default="infer,fuse,qc")
    ap.add_argument("--out", type=Path, help="default <session>/scene")
    ap.add_argument("--cams", default="left_front,right_front")
    ap.add_argument("--stride-s", type=float, default=1.0, help="keyframe spacing per camera")
    ap.add_argument("--hfov", type=float, default=80.0, help="virtual pinhole horizontal field of view (deg)")
    ap.add_argument("--pitch", type=float, default=-20.0, help="virtual camera tilt (deg, + = up)")
    ap.add_argument("--model", default="facebook/map-anything")
    ap.add_argument("--window", type=int, default=48, help="max views per MapAnything call (GPU memory)")
    ap.add_argument("--objects", type=Path, action="append",
                    help="poses_vision.npz (t, state, T_world_obj Nokov m) to clear a tracked object; repeat, each with its --object-mesh")
    ap.add_argument("--object-mesh", type=Path, action="append")
    ap.add_argument("--voxel-m", type=float, default=0.02, help="TSDF voxel size")
    ap.add_argument("--conf-pct", type=float, default=20, help="drop the lowest-confidence percent of each view")
    ap.add_argument("--max-depth-m", type=float, default=6.0)
    ap.add_argument("--max-z-m", type=float, default=2.4, help="drop points above this (ceiling)")
    ap.add_argument("--body-clear-m", type=float, default=0.12)
    ap.add_argument("--object-clear-m", type=float, default=0.04)
    ap.add_argument("--min-component", type=int, default=500, help="drop mesh pieces with fewer triangles")
    ap.add_argument("--min-weight", type=float, default=2, help="TSDF voxels seen by fewer views are not meshed")
    ap.add_argument("--trunc-vox", type=float, default=4, help="TSDF truncation in voxels")
    ap.add_argument("--extent-m", type=float, default=5.0, help="TSDF box margin around the camera path")
    ap.add_argument("--no-floor-scale", dest="floor_scale", action="store_false",
                    help="keep MapAnything depth as is (default rescales each view so its floor lies on z = 0)")
    ap.add_argument("--max-scale-fix", type=float, default=0.15, help="limit of the per-view floor scale correction")
    ap.add_argument("--no-points", dest="points", action="store_false", help="fuse: do not write scene_points.ply")
    ap.add_argument("--qc-step-s", type=float, default=0.5, help="qc: body sampling interval")
    ap.add_argument("--qc-foot-r-m", type=float, default=0.15, help="qc: floor search radius around the lowest vertex")
    ap.add_argument("--qc-tol-m", type=float, default=0.03, help="qc: depth behind the surface that counts as inside")
    ap.add_argument("--qc-pen-min-verts", type=int, default=20, help="qc: frame counts as penetrating from this many vertices")
    ap.add_argument("--qc-feet-warn-m", type=float, default=0.03)
    ap.add_argument("--qc-feet-fail-m", type=float, default=0.06)
    ap.add_argument("--qc-pen-warn", type=float, default=0.02, help="qc: fraction of penetrating frames")
    ap.add_argument("--qc-pen-fail", type=float, default=0.10)
    a = ap.parse_args()
    if len(a.objects or []) != len(a.object_mesh or []):
        raise SystemExit("each --objects needs its --object-mesh (same order)")

    a.data, a.work = a.data.resolve(), a.work.resolve()
    session, a.src = resolve_session(a.data, a.work, a.session)
    if a.tracked_objects:
        idx = json.loads((a.data / "objects" / "index.json").read_text())["objects"]
        for f in sorted(session.glob("objects/*/poses_vision.npz")):
            if f.parent.name in idx:
                a.objects = (a.objects or []) + [f]
                a.object_mesh = (a.object_mesh or []) + [a.data / "objects" / idx[f.parent.name]["mesh_ply"]]
    meta = json.loads((session / "meta.json").read_text())
    out = (a.out or session / "scene").resolve()
    out.mkdir(parents=True, exist_ok=True)
    stages = a.stages.split(",")
    if "infer" in stages:
        stage_infer(a, session, meta, out)
    if "fuse" in stages:
        stage_fuse(a, session, meta, out)
    if "qc" in stages:
        stage_qc(a, session, meta, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
