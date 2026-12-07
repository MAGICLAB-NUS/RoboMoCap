"""Fit SMPL-X to Nokov markers to produce ground-truth bodies.

The fit runs in three stages:

1. Shape and pose against the Nokov skeleton joints. Joint-name correspondence
   is unambiguous, so this converges from a zero pose and gives a good
   initialisation without any hand-authored marker-to-vertex table.
2. Refinement against the raw markers, jointly solving per-marker offsets in the
   attached joint's frame. Markers are the raw signal; the vendor skeleton
   carries the vendor solver's own biases.
3. Per-frame pose over the whole take with shape and offsets frozen, plus a
   temporal smoothness term.

Only SMPL-X *joints* are needed during fitting, so rest joints are regressed
from shape and posed by an explicit forward kinematic pass. This skips linear
blend skinning and the 10475-vertex mesh entirely, which is what makes a
37k-frame take fit on the GPU in one batch. Vertices are only evaluated at the
end, for visualisation.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

MM_PER_M = 1000.0


def matrix_to_quaternion(R: torch.Tensor) -> torch.Tensor:
    """``(..., 3, 3)`` rotations to ``(..., 4)`` xyzw quaternions.

    Uses Shepperd's branch selection. Reading the axis off the antisymmetric
    part instead would lose all precision as the rotation angle approaches pi,
    where that part vanishes; a subject facing away from the capture origin sits
    exactly in that regime.
    """
    m00, m11, m22 = R[..., 0, 0], R[..., 1, 1], R[..., 2, 2]
    m21, m12 = R[..., 2, 1], R[..., 1, 2]
    m02, m20 = R[..., 0, 2], R[..., 2, 0]
    m10, m01 = R[..., 1, 0], R[..., 0, 1]
    trace = m00 + m11 + m22

    # Four candidate reconstructions; each is well conditioned when its own
    # component is the largest, so pick per element by that criterion.
    s0 = torch.sqrt((trace + 1).clamp(min=1e-12)) * 2
    q0 = torch.stack([(m21 - m12) / s0, (m02 - m20) / s0, (m10 - m01) / s0, s0 / 4], dim=-1)
    s1 = torch.sqrt((1 + m00 - m11 - m22).clamp(min=1e-12)) * 2
    q1 = torch.stack([s1 / 4, (m01 + m10) / s1, (m02 + m20) / s1, (m21 - m12) / s1], dim=-1)
    s2 = torch.sqrt((1 + m11 - m00 - m22).clamp(min=1e-12)) * 2
    q2 = torch.stack([(m01 + m10) / s2, s2 / 4, (m12 + m21) / s2, (m02 - m20) / s2], dim=-1)
    s3 = torch.sqrt((1 + m22 - m00 - m11).clamp(min=1e-12)) * 2
    q3 = torch.stack([(m02 + m20) / s3, (m12 + m21) / s3, s3 / 4, (m10 - m01) / s3], dim=-1)

    use0 = trace > 0
    use1 = (~use0) & (m00 >= m11) & (m00 >= m22)
    use2 = (~use0) & (~use1) & (m11 >= m22)
    q = torch.where(use2[..., None], q2, q3)
    q = torch.where(use1[..., None], q1, q)
    q = torch.where(use0[..., None], q0, q)
    return q / torch.linalg.norm(q, dim=-1, keepdim=True).clamp(min=1e-12)


def matrix_to_axis_angle(R: torch.Tensor) -> torch.Tensor:
    """Inverse of :func:`axis_angle_to_matrix`, for ``(..., 3, 3)`` rotations."""
    q = matrix_to_quaternion(R)
    # Keep the shorter of the two antipodal representations.
    q = torch.where(q[..., 3:4] < 0, -q, q)
    v = q[..., :3]
    norm = torch.linalg.norm(v, dim=-1, keepdim=True)
    theta = 2 * torch.atan2(norm, q[..., 3:4])
    return torch.where(norm < 1e-8, 2 * v, v * theta / norm.clamp(min=1e-12))


def axis_angle_to_matrix(aa: torch.Tensor) -> torch.Tensor:
    """Rodrigues formula. ``(..., 3)`` axis-angle to ``(..., 3, 3)`` rotations."""
    theta = torch.linalg.norm(aa, dim=-1, keepdim=True).clamp(min=1e-8)
    axis = aa / theta
    x, y, z = axis[..., 0], axis[..., 1], axis[..., 2]
    zero = torch.zeros_like(x)
    k = torch.stack(
        [zero, -z, y, z, zero, -x, -y, x, zero], dim=-1
    ).reshape(aa.shape[:-1] + (3, 3))
    eye = torch.eye(3, dtype=aa.dtype, device=aa.device).expand_as(k)
    s = torch.sin(theta)[..., None]
    c = torch.cos(theta)[..., None]
    return eye + s * k + (1 - c) * (k @ k)


@dataclass
class SmplxSkeleton:
    """Shape-dependent rest skeleton extracted from a SMPL-X model.

    Holds only what forward kinematics needs, so the mesh is never touched
    during fitting.
    """

    parents: torch.Tensor          # (J,) parent index, -1 for the root
    v_template: torch.Tensor       # (V, 3)
    shapedirs: torch.Tensor        # (V, 3, n_betas)
    j_regressor: torch.Tensor      # (J, V)
    n_body_joints: int = 22

    def rest_joints(self, betas: torch.Tensor) -> torch.Tensor:
        """``(B, J, 3)`` rest-pose joint locations for the given ``(B, n_betas)`` shape."""
        verts = self.v_template[None] + torch.einsum("bl,vcl->bvc", betas, self.shapedirs)
        return torch.einsum("jv,bvc->bjc", self.j_regressor, verts)

    def forward_kinematics(
        self,
        betas: torch.Tensor,
        global_orient: torch.Tensor,
        body_pose: torch.Tensor,
        transl: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pose the rest skeleton.

        Args:
            betas: ``(B, n_betas)``.
            global_orient: ``(B, 3)`` axis-angle for the pelvis.
            body_pose: ``(B, 21, 3)`` axis-angle relative to each parent.
            transl: ``(B, 3)`` root translation in metres.

        Returns:
            ``(B, 22, 3)`` posed joint positions and ``(B, 22, 3, 3)`` global
            joint rotations. In SMPL-X the rest pose has identity joint
            rotations, so a global rotation is simply the product of the local
            rotations along the chain to the root.
        """
        n = self.n_body_joints
        rest = self.rest_joints(betas)[:, :n]
        local = torch.cat([global_orient[:, None], body_pose], dim=1)
        rot_local = axis_angle_to_matrix(local)

        rot_global = [rot_local[:, 0]]
        pos_global = [transl + rest[:, 0]]
        for j in range(1, n):
            p = int(self.parents[j])
            rot_global.append(rot_global[p] @ rot_local[:, j])
            bone = (rest[:, j] - rest[:, p])[..., None]
            pos_global.append(pos_global[p] + (rot_global[p] @ bone)[..., 0])
        return torch.stack(pos_global, dim=1), torch.stack(rot_global, dim=1)


def load_skeleton(model_path: str, gender: str, n_betas: int, device: torch.device) -> SmplxSkeleton:
    """Load the SMPL-X shape space and kinematic tree.

    Args:
        model_path: directory holding ``smplx/SMPLX_{GENDER}.npz``, i.e. the
            ``model_path`` that :func:`smplx.create` expects.
        gender: ``neutral``, ``male`` or ``female``.
        n_betas: number of shape coefficients to retain.
        device: torch device.
    """
    import smplx

    model = smplx.create(
        model_path,
        model_type="smplx",
        gender=gender,
        num_betas=n_betas,
        use_pca=False,
        flat_hand_mean=True,
        batch_size=1,
    )
    to = lambda t: torch.as_tensor(np.asarray(t), dtype=torch.float32, device=device)
    return SmplxSkeleton(
        parents=torch.as_tensor(np.asarray(model.parents), dtype=torch.long, device=device),
        v_template=to(model.v_template),
        shapedirs=to(model.shapedirs)[..., :n_betas],
        j_regressor=to(model.J_regressor),
    )


@dataclass
class FitConfig:
    """Knobs for :func:`fit_session`."""

    n_betas: int = 16
    gender: str = "neutral"
    shape_frames: int = 200
    stage1_iters: int = 600
    stage2_iters: int = 800
    stage3_iters: int = 500
    lr: float = 0.05
    # All regularisers are balanced against a data term that is a mean squared
    # distance in metres squared, so a 10 mm residual is 1e-4. Weights of order
    # 1 would therefore dominate completely and drive shape and pose to zero.
    # Off by default. At 240 Hz with this marker density the fit is already
    # smooth, and an explicit penalty measurably hurts: because Adam normalises
    # per parameter, at frames where a part's markers are occluded the data
    # gradient is near zero and the step is driven entirely by the smoothness
    # term, which walks the pose away and propagates through the second
    # difference. Enabling it raised both peak error and output jerk.
    smooth_weight: float = 0.0
    beta_reg: float = 1e-5
    offset_reg: float = 0.1
    pose_reg: float = 1e-5
    # Weak pull towards the vendor skeleton, kept well below the marker term so
    # it only takes over for a body part whose markers are all occluded. Without
    # it the headset blocks the head markers and the head joint swings free.
    joint_prior: float = 0.02
    # Markers whose rigid-attachment residual exceeds this slide over soft
    # tissue; their influence is tapered rather than cut, so they still help.
    slide_residual_mm: float = 12.0
    chunk: int = 8192
    # Participant-level shape: start from (and optionally freeze) given betas, so every
    # take of one person shares one body. shape_only stops after stage 2 (shape pass).
    betas_init: np.ndarray | None = None
    freeze_betas: bool = False
    shape_only: bool = False
    # MoSh-style surface term (0 = off, the original offset-only fit). Each marker except those
    # matching surface_exclude is tied to one skin vertex and must sit marker_height_m along its
    # normal, so the SKIN (limb girth, shoulder position) is fitted, not only the joints.
    surface_weight: float = 0.0
    marker_height_m: float = 0.011
    surface_exclude: tuple = ("Head",)


@dataclass
class FitResult:
    """Per-frame SMPL-X parameters and fit diagnostics."""

    betas: np.ndarray                 # (n_betas,)
    global_orient: np.ndarray         # (F, 3)
    body_pose: np.ndarray             # (F, 21, 3)
    transl: np.ndarray                # (F, 3)
    marker_offsets: np.ndarray        # (M, 3) metres, in attached joint frame
    marker_rmse_mm: np.ndarray        # (M,) per-marker RMS residual
    frame_rmse_mm: np.ndarray         # (F,) per-frame RMS residual
    marker_names: list[str] = field(default_factory=list)
    gender: str = "neutral"
    rate: float = 240.0
    surface_vertex: np.ndarray | None = None    # (M,) skin vertex per marker, -1 = not on the surface term
    surface_rmse_mm: np.ndarray | None = None   # (M,) RMS of marker vs vertex + h * normal


def _marker_weights(residual_mm: np.ndarray, cfg: FitConfig) -> np.ndarray:
    """Down-weight markers that are not rigidly attached."""
    w = np.ones_like(residual_mm)
    slide = residual_mm > cfg.slide_residual_mm
    w[slide] = cfg.slide_residual_mm / residual_mm[slide]
    return w


def _smoothness(x: torch.Tensor) -> torch.Tensor:
    """Mean squared second difference along the frame axis."""
    if x.shape[0] < 3:
        return x.new_zeros(())
    return ((x[2:] - 2 * x[1:-1] + x[:-2]) ** 2).mean()


def _orthonormalise(R: torch.Tensor) -> torch.Tensor:
    """Project ``(..., 3, 3)`` matrices onto SO(3), for averaging rotations."""
    u, _, vh = torch.linalg.svd(R)
    out = u @ vh
    det = torch.linalg.det(out)
    flip = torch.eye(3, dtype=R.dtype, device=R.device).expand_as(out).clone()
    flip[..., 2, 2] = det.sign()
    return u @ flip @ vh


class SurfaceModel:
    """Linear blend skinning for the few vertices the surface term needs.

    Only the marker vertices and their one-ring neighbours (for the normal) are skinned, with
    shape and pose blend shapes, so the surface term stays cheap enough for the per-frame stage.
    Joints beyond the 22 body joints (jaw, eyes, fingers) keep identity local rotations (flat hands).
    """

    def __init__(self, model_path: str, gender: str, n_betas: int, marker_vid: np.ndarray, device: torch.device):
        import smplx
        m = smplx.create(model_path, model_type="smplx", gender=gender, num_betas=n_betas, use_pca=False,
                         flat_hand_mean=True, batch_size=1)
        faces = m.faces.astype(np.int64)
        V = m.v_template.shape[0]
        rings = [np.flatnonzero((faces == v).any(1)) for v in marker_vid]
        sub = np.unique(np.concatenate([marker_vid] + [faces[r].ravel() for r in rings]))
        pos = {int(v): i for i, v in enumerate(sub)}
        to = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)
        self.center = torch.as_tensor([pos[int(v)] for v in marker_vid], device=device)
        maxf = max(len(r) for r in rings)
        rf = np.zeros((len(marker_vid), maxf, 3), np.int64)
        rmask = np.zeros((len(marker_vid), maxf), np.float32)
        for i, r in enumerate(rings):
            rf[i, :len(r)] = [[pos[int(x)] for x in faces[f]] for f in r]
            rmask[i, :len(r)] = 1
        self.ring_faces = torch.as_tensor(rf, device=device)
        self.ring_mask = to(rmask)
        self.v_t = to(m.v_template.detach().cpu().numpy()[sub])
        self.sd = to(m.shapedirs.detach().cpu().numpy()[sub][..., :n_betas])
        pd = m.posedirs.detach().cpu().numpy().reshape(-1, V, 3)[:, sub].reshape(486, -1)
        self.pd = to(pd)
        self.w = to(m.lbs_weights.detach().cpu().numpy()[sub])
        self.parents = [int(x) for x in m.parents]
        self.J_reg = to(m.J_regressor.detach().cpu().numpy())
        self.v_template = to(m.v_template.detach().cpu().numpy())
        self.shapedirs = to(m.shapedirs.detach().cpu().numpy()[..., :n_betas])
        self.eye = torch.eye(3, device=device)

    def rest_joints(self, betas: torch.Tensor) -> torch.Tensor:
        return self.J_reg @ (self.v_template + torch.einsum("vcl,l->vc", self.shapedirs, betas))

    def vertices(self, betas: torch.Tensor, go: torch.Tensor, bp: torch.Tensor, tr: torch.Tensor) -> torch.Tensor:
        """(B, K, 3) posed subset vertices; betas (n_betas,), go (B,3), bp (B,21,3), tr (B,3)."""
        B = go.shape[0]
        J = self.rest_joints(betas)
        n = len(self.parents)
        R_l = self.eye.expand(B, n, 3, 3).clone()
        R_l[:, :22] = axis_angle_to_matrix(torch.cat([go[:, None], bp], dim=1))
        v_posed = (self.v_t + torch.einsum("kcl,l->kc", self.sd, betas))[None] + \
            ((R_l[:, 1:] - self.eye).reshape(B, -1) @ self.pd).reshape(B, -1, 3)
        GR, Gt = [R_l[:, 0]], [tr + J[0]]
        for j in range(1, n):
            p = self.parents[j]
            GR.append(GR[p] @ R_l[:, j])
            Gt.append(Gt[p] + (GR[p] @ (J[j] - J[p])[:, None])[..., 0])
        GR, Gt = torch.stack(GR, 1), torch.stack(Gt, 1)
        At = Gt - torch.einsum("bjxy,jy->bjx", GR, J)
        TR = torch.einsum("kj,bjxy->bkxy", self.w, GR)
        Tt = torch.einsum("kj,bjx->bkx", self.w, At)
        return torch.einsum("bkxy,bky->bkx", TR, v_posed) + Tt

    def marker_points(self, v: torch.Tensor, height: float) -> torch.Tensor:
        """(B, Ms, 3) vertex + height * area-weighted one-ring normal."""
        f = self.ring_faces
        a, b, c = v[:, f[..., 0]], v[:, f[..., 1]], v[:, f[..., 2]]
        n = (torch.cross(b - a, c - a, dim=-1) * self.ring_mask[None, ..., None]).sum(2)
        n = n / n.norm(dim=-1, keepdim=True).clamp(min=1e-9)
        return v[:, self.center] + height * n


def choose_marker_vertices(model_path: str, gender: str, betas: torch.Tensor, go, bp, tr,
                           markers: torch.Tensor, mask: torch.Tensor, use: np.ndarray) -> np.ndarray:
    """Per marker, the skin vertex it stays closest to over the given frames (median distance); -1 if unused."""
    import smplx
    B = go.shape[0]
    m = smplx.create(model_path, model_type="smplx", gender=gender, num_betas=betas.shape[0], use_pca=False,
                     flat_hand_mean=True, batch_size=B).to(markers.device)
    with torch.no_grad():
        V = m(betas=betas[None].expand(B, -1), global_orient=go, body_pose=bp.reshape(B, -1), transl=tr).vertices
    vid = np.full(markers.shape[1], -1, np.int64)
    for i in np.flatnonzero(use):
        ok = mask[:, i]
        if ok.sum() < 5:
            continue
        d = (V[ok] - markers[ok, i][:, None]).norm(dim=-1)          # (F', V)
        vid[i] = int(d.median(dim=0).values.argmin())
    return vid


def fit_session(
    markers_mm: np.ndarray,
    joints_mm: np.ndarray,
    smplx_joint_of_marker: np.ndarray,
    nokov_to_smplx_joint: np.ndarray,
    attach_residual_mm: np.ndarray,
    marker_names: list[str],
    model_path: str,
    segment_rotations: np.ndarray | None = None,
    cfg: FitConfig | None = None,
    device: str | torch.device = "cuda",
    verbose: bool = True,
) -> FitResult:
    """Fit SMPL-X to one session.

    Args:
        markers_mm: ``(F, M, 3)`` marker positions in mm, NaN where occluded.
        joints_mm: ``(F, S, 3)`` Nokov segment origins in mm.
        smplx_joint_of_marker: ``(M,)`` SMPL-X body joint each marker rides on.
        nokov_to_smplx_joint: ``(S,)`` SMPL-X body joint for each Nokov segment.
        attach_residual_mm: ``(M,)`` rigid-attachment residual from
            :func:`egomocap.attach.solve_attachment`, used for weighting.
        marker_names: ``(M,)`` labels, carried into the result.
        model_path: directory containing the SMPL-X model files.
        segment_rotations: optional ``(F, S, 3, 3)`` global Nokov segment
            rotations. When given, every frame's pose is initialised from the
            vendor skeleton instead of from the nearest sampled frame, which
            stops a single badly-converged sample from dragging its whole
            neighbourhood into a local minimum.
        cfg: optional overrides.
        device: torch device.
        verbose: print per-stage losses.

    Returns:
        The fitted :class:`FitResult`, with all residuals in millimetres.
    """
    cfg = cfg or FitConfig()
    device = torch.device(device)
    skel = load_skeleton(model_path, cfg.gender, cfg.n_betas, device)

    n_frames, n_markers = markers_mm.shape[0], markers_mm.shape[1]
    markers = torch.as_tensor(markers_mm / MM_PER_M, dtype=torch.float32, device=device)
    marker_mask = torch.isfinite(markers[..., 0])
    markers = torch.nan_to_num(markers)

    joints_t = torch.as_tensor(joints_mm / MM_PER_M, dtype=torch.float32, device=device)
    joint_mask = torch.isfinite(joints_t[..., 0])
    joints_t = torch.nan_to_num(joints_t)

    m_joint = torch.as_tensor(smplx_joint_of_marker, dtype=torch.long, device=device)
    s_joint = torch.as_tensor(nokov_to_smplx_joint, dtype=torch.long, device=device)
    m_weight = torch.as_tensor(
        _marker_weights(attach_residual_mm, cfg), dtype=torch.float32, device=device
    )

    if cfg.betas_init is not None:
        betas = torch.as_tensor(np.asarray(cfg.betas_init, dtype=np.float32)[: cfg.n_betas], device=device).clone()
    else:
        betas = torch.zeros(cfg.n_betas, device=device)
    betas.requires_grad_(not cfg.freeze_betas)
    shape_params = [] if cfg.freeze_betas else [betas]
    global_orient = torch.zeros(n_frames, 3, device=device)
    body_pose = torch.zeros(n_frames, 21, 3, device=device)

    # ``transl`` translates the rest skeleton, so the pelvis lands at
    # ``transl + rest_joints[0]``. The SMPL-X pelvis sits well below the mesh
    # origin, so seeding translation straight from the Nokov hip would start the
    # body off by that rest offset.
    root_pos = torch.as_tensor(
        joints_mm[:, 0] / MM_PER_M, dtype=torch.float32, device=device
    ).nan_to_num()
    with torch.no_grad():
        pelvis_rest = skel.rest_joints(torch.zeros(1, cfg.n_betas, device=device))[0, 0]
    transl = root_pos - pelvis_rest

    # Stage 1 and 2 operate on an evenly spread subset; shape and marker
    # offsets are properties of the subject, not of any single frame.
    stride = max(1, n_frames // cfg.shape_frames)
    sel = torch.arange(0, n_frames, stride, device=device)[: cfg.shape_frames]

    def joint_loss(pred: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        target = joints_t[idx]
        mask = joint_mask[idx]
        diff = pred[:, s_joint] - target
        return ((diff ** 2).sum(-1) * mask).sum() / mask.sum().clamp(min=1)

    def marker_loss(
        pos: torch.Tensor, rot: torch.Tensor, offsets: torch.Tensor, idx: torch.Tensor
    ) -> torch.Tensor:
        pred = pos[:, m_joint] + torch.einsum(
            "bmij,mj->bmi", rot[:, m_joint], offsets
        )
        diff = pred - markers[idx]
        mask = marker_mask[idx] * m_weight
        return ((diff ** 2).sum(-1) * mask).sum() / mask.sum().clamp(min=1)

    # ---- Stage 1: shape and pose against the vendor skeleton ----------------
    go = global_orient[sel].clone().requires_grad_(True)
    bp = body_pose[sel].clone().requires_grad_(True)
    tr = transl[sel].clone().requires_grad_(True)
    opt = torch.optim.Adam(shape_params + [go, bp, tr], lr=cfg.lr)
    for it in range(cfg.stage1_iters):
        opt.zero_grad()
        pos, _ = skel.forward_kinematics(betas[None].expand(len(sel), -1), go, bp, tr)
        loss = joint_loss(pos, sel) + cfg.beta_reg * (betas ** 2).mean()
        loss.backward()
        opt.step()
        if verbose and it % 200 == 0:
            print(f"  stage1 {it:4d}  joint rmse {loss.item() ** 0.5 * MM_PER_M:7.1f} mm")

    # ---- Stage 2: refine against markers, solving marker offsets ------------
    with torch.no_grad():
        pos, rot = skel.forward_kinematics(betas[None].expand(len(sel), -1), go, bp, tr)
        # Initialise each offset as the mean marker position in its joint frame.
        rel = markers[sel] - pos[:, m_joint]
        local = torch.einsum("bmji,bmj->bmi", rot[:, m_joint], rel)
        w = marker_mask[sel][..., None].float()
        offsets = (local * w).sum(0) / w.sum(0).clamp(min=1)
    offsets = offsets.clone().requires_grad_(True)

    opt = torch.optim.Adam(shape_params + [go, bp, tr, offsets], lr=cfg.lr * 0.5)
    offsets_init = offsets.detach().clone()
    for it in range(cfg.stage2_iters):
        opt.zero_grad()
        pos, rot = skel.forward_kinematics(betas[None].expand(len(sel), -1), go, bp, tr)
        loss = (
            marker_loss(pos, rot, offsets, sel)
            + cfg.beta_reg * (betas ** 2).mean()
            + cfg.offset_reg * ((offsets - offsets_init) ** 2).mean()
        )
        loss.backward()
        opt.step()
        if verbose and it % 200 == 0:
            print(f"  stage2 {it:4d}  marker rmse {loss.item() ** 0.5 * MM_PER_M:7.1f} mm")

    # ---- Stage 2b: surface term (skin), optional ------------------------------
    surf, surf_idx, surf_vid = None, None, None
    if cfg.surface_weight > 0:
        use = np.array([not any(nm.startswith(x) for x in cfg.surface_exclude) for nm in marker_names])
        surf_vid = choose_marker_vertices(model_path, cfg.gender, betas.detach(), go.detach(), bp.detach(),
                                          tr.detach(), markers[sel], marker_mask[sel], use)
        surf_idx = torch.as_tensor(np.flatnonzero(surf_vid >= 0), device=device)
        surf = SurfaceModel(model_path, cfg.gender, cfg.n_betas, surf_vid[surf_vid >= 0], device)
    h = cfg.marker_height_m

    def surface_loss(b: torch.Tensor, go_, bp_, tr_, idx: torch.Tensor) -> torch.Tensor:
        pm = surf.marker_points(surf.vertices(b, go_, bp_, tr_), h)
        diff = pm - markers[idx][:, surf_idx]
        mask = marker_mask[idx][:, surf_idx] * m_weight[surf_idx]
        return ((diff ** 2).sum(-1) * mask).sum() / mask.sum().clamp(min=1)

    if surf is not None:
        opt = torch.optim.Adam(shape_params + [go, bp, tr, offsets], lr=cfg.lr * 0.5)
        for it in range(cfg.stage2_iters // 2):
            opt.zero_grad()
            pos, rot = skel.forward_kinematics(betas[None].expand(len(sel), -1), go, bp, tr)
            sl = surface_loss(betas, go, bp, tr, sel)
            loss = (marker_loss(pos, rot, offsets, sel) + cfg.surface_weight * sl
                    + cfg.beta_reg * (betas ** 2).mean() + cfg.offset_reg * ((offsets - offsets_init) ** 2).mean())
            loss.backward()
            opt.step()
            if verbose and it % 200 == 0:
                print(f"  stage2b {it:4d}  surface rmse {sl.item() ** 0.5 * MM_PER_M:7.1f} mm")

    betas_final = betas.detach()
    offsets_final = offsets.detach()
    if cfg.shape_only:
        return FitResult(
            betas=betas_final.cpu().numpy(), global_orient=np.zeros((0, 3)), body_pose=np.zeros((0, 21, 3)),
            transl=np.zeros((0, 3)), marker_offsets=offsets_final.cpu().numpy(),
            marker_rmse_mm=np.zeros(n_markers), frame_rmse_mm=np.zeros(0),
            marker_names=list(marker_names), gender=cfg.gender, surface_vertex=surf_vid,
        )

    # ---- Stage 3: all frames, shape and offsets frozen ---------------------
    global_orient[sel] = go.detach()
    body_pose[sel] = bp.detach()
    transl[sel] = tr.detach()
    # Seed every frame from the nearest solved sample so the optimiser starts
    # near the answer everywhere. ``sel`` is strided, so integer division maps a
    # frame back to its sample, and solved frames map to themselves.
    seed = (torch.arange(n_frames, device=device) // stride).clamp(max=len(sel) - 1)
    global_orient = global_orient[sel][seed].contiguous()
    body_pose = body_pose[sel][seed].contiguous()
    # Carry the solved translation across, then follow the Nokov root between
    # samples so the body tracks gross motion from the first iteration.
    transl = transl[sel][seed] + (root_pos - root_pos[sel][seed])

    if segment_rotations is not None:
        n_body = skel.n_body_joints
        # Pick one Nokov segment per SMPL-X joint (the spine folds many-to-one).
        seg_of_joint = np.full(n_body, -1, dtype=int)
        for s, j in enumerate(nokov_to_smplx_joint):
            if seg_of_joint[j] < 0:
                seg_of_joint[j] = s
        if (seg_of_joint < 0).any():
            missing = np.flatnonzero(seg_of_joint < 0)
            raise ValueError(f"no Nokov segment maps to SMPL-X joints {missing.tolist()}")

        rot_nokov = torch.as_tensor(
            segment_rotations[:, seg_of_joint], dtype=torch.float32, device=device
        )
        with torch.no_grad():
            _, rot_fit = skel.forward_kinematics(
                betas_final[None].expand(len(sel), -1), go.detach(), bp.detach(), tr.detach()
            )
            # Fixed per-joint rotation between the vendor's segment convention
            # and SMPL-X's, estimated on the frames already solved.
            # Masked (NaN) segments, e.g. from scripts/relabel_marker_swaps.py, drop out of the average.
            rn = rot_nokov[sel]
            rn = torch.where(torch.isfinite(rn), rn, torch.zeros_like(rn))
            align = _orthonormalise(
                torch.einsum("bjki,bjkl->jil", rn, rot_fit).contiguous()
            )
            rot_global = torch.einsum("bjik,jkl->bjil", rot_nokov, align)
            rot_local = rot_global.clone()
            for j in range(1, n_body):
                p = int(skel.parents[j])
                rot_local[:, j] = rot_global[:, p].transpose(-1, -2) @ rot_global[:, j]
            init = matrix_to_axis_angle(rot_local)
            valid = torch.isfinite(init).all(dim=-1).all(dim=-1)
            global_orient[valid] = init[valid, 0]
            body_pose[valid] = init[valid, 1:n_body]
        if verbose:
            print(f"  seeded {int(valid.sum())}/{n_frames} frames from the Nokov skeleton")

    out_go, out_bp, out_tr = [], [], []
    for start in range(0, n_frames, cfg.chunk):
        stop = min(start + cfg.chunk, n_frames)
        idx = torch.arange(start, stop, device=device)
        cgo = global_orient[start:stop].clone().requires_grad_(True)
        cbp = body_pose[start:stop].clone().requires_grad_(True)
        ctr = transl[start:stop].clone().requires_grad_(True)
        opt = torch.optim.Adam([cgo, cbp, ctr], lr=cfg.lr * 0.5)
        b = betas_final[None].expand(stop - start, -1)
        for it in range(cfg.stage3_iters):
            opt.zero_grad()
            pos, rot = skel.forward_kinematics(b, cgo, cbp, ctr)
            data_term = marker_loss(pos, rot, offsets_final, idx)
            loss = (
                data_term
                + (cfg.surface_weight * surface_loss(betas_final, cgo, cbp, ctr, idx) if surf is not None else 0.0)
                + cfg.joint_prior * joint_loss(pos, idx)
                + cfg.smooth_weight * (_smoothness(cbp) + _smoothness(cgo) + _smoothness(ctr))
                + cfg.pose_reg * (cbp ** 2).mean()
            )
            loss.backward()
            opt.step()
            if verbose and it % max(1, cfg.stage3_iters // 4) == 0:
                print(f"    stage3 [{start}:{stop}] {it:4d}  "
                      f"marker rmse {data_term.item() ** 0.5 * MM_PER_M:6.1f} mm")
        if verbose:
            print(f"  stage3 frames {start}-{stop} done  "
                  f"marker rmse {data_term.item() ** 0.5 * MM_PER_M:6.1f} mm")
        out_go.append(cgo.detach())
        out_bp.append(cbp.detach())
        out_tr.append(ctr.detach())

    global_orient = torch.cat(out_go)
    body_pose = torch.cat(out_bp)
    transl = torch.cat(out_tr)

    # ---- Diagnostics -------------------------------------------------------
    sq_sum = torch.zeros(n_markers, device=device)
    counts = torch.zeros(n_markers, device=device)
    frame_rmse = torch.zeros(n_frames, device=device)
    with torch.no_grad():
        for start in range(0, n_frames, cfg.chunk):
            stop = min(start + cfg.chunk, n_frames)
            b = betas_final[None].expand(stop - start, -1)
            pos, rot = skel.forward_kinematics(
                b, global_orient[start:stop], body_pose[start:stop], transl[start:stop]
            )
            pred = pos[:, m_joint] + torch.einsum("bmij,mj->bmi", rot[:, m_joint], offsets_final)
            err = ((pred - markers[start:stop]) ** 2).sum(-1)
            mask = marker_mask[start:stop]
            sq_sum += (err * mask).sum(0)
            counts += mask.sum(0)
            frame_rmse[start:stop] = torch.sqrt(
                (err * mask).sum(1) / mask.sum(1).clamp(min=1)
            ) * MM_PER_M

    marker_rmse = (torch.sqrt(sq_sum / counts.clamp(min=1)) * MM_PER_M).cpu().numpy()

    surf_rmse = None
    if surf is not None:
        sq = torch.zeros(len(surf_idx), device=device)
        cn = torch.zeros(len(surf_idx), device=device)
        with torch.no_grad():
            for start in range(0, n_frames, 2048):
                stop = min(start + 2048, n_frames)
                idx = torch.arange(start, stop, device=device)
                pm = surf.marker_points(surf.vertices(betas_final, global_orient[idx], body_pose[idx], transl[idx]), h)
                e = ((pm - markers[idx][:, surf_idx]) ** 2).sum(-1)
                mk = marker_mask[idx][:, surf_idx]
                sq += (e * mk).sum(0)
                cn += mk.sum(0)
        surf_rmse = np.full(n_markers, np.nan)
        surf_rmse[surf_idx.cpu().numpy()] = (torch.sqrt(sq / cn.clamp(min=1)) * MM_PER_M).cpu().numpy()

    return FitResult(
        betas=betas_final.cpu().numpy(),
        global_orient=global_orient.cpu().numpy(),
        body_pose=body_pose.cpu().numpy(),
        transl=transl.cpu().numpy(),
        marker_offsets=offsets_final.cpu().numpy(),
        marker_rmse_mm=marker_rmse,
        frame_rmse_mm=frame_rmse.cpu().numpy(),
        marker_names=list(marker_names),
        gender=cfg.gender,
        surface_vertex=surf_vid,
        surface_rmse_mm=surf_rmse,
    )
