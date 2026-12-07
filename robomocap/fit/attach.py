"""Determine which body segment each mocap marker rides on, from the data.

Fitting a body model to raw markers needs to know, for every marker, which
segment it is rigidly attached to and where. Hard-coding marker-to-vertex
correspondences for a vendor marker set is error-prone and silently corrupts the
resulting ground truth, so the attachment is instead recovered by asking which
Nokov segment's local frame each marker is most stationary in.

The Nokov segment names then map onto SMPL-X body joints by name, which is
unambiguous.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..io.nokov_csv import NokovSegments
from ..io.trc import TrcData

# Nokov exports four spine segments where SMPL-X has three, so Spine2 and Spine3
# both fold onto spine3. Some 20260903 exports use a five-segment template (shoulders
# and neck under Spine4); Spine4 folds onto spine3 too. Every other segment is one-to-one.
NOKOV_TO_SMPLX_JOINT: dict[str, int] = {
    "Hips": 0,
    "Spine": 3,
    "Spine1": 6,
    "Spine2": 9,
    "Spine3": 9,
    "Spine4": 9,
    "LeftUpLeg": 1,
    "LeftLeg": 4,
    "LeftFoot": 7,
    "LeftToeBase": 10,
    "RightUpLeg": 2,
    "RightLeg": 5,
    "RightFoot": 8,
    "RightToeBase": 11,
    "Neck": 12,
    "Head": 15,
    "LeftShoulder": 13,
    "LeftArm": 16,
    "LeftForeArm": 18,
    "LeftHand": 20,
    "RightShoulder": 14,
    "RightArm": 17,
    "RightForeArm": 19,
    "RightHand": 21,
}

SMPLX_BODY_JOINT_NAMES = [
    "pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee",
    "spine2", "left_ankle", "right_ankle", "spine3", "left_foot", "right_foot",
    "neck", "left_collar", "right_collar", "head", "left_shoulder",
    "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
]


@dataclass
class MarkerAttachment:
    """Recovered rigid attachment of each marker to a body segment.

    Attributes:
        marker_names: ``(n_markers,)`` marker labels.
        segment_index: ``(n_markers,)`` index into the Nokov segment list.
        segment_name: ``(n_markers,)`` Nokov segment name.
        smplx_joint: ``(n_markers,)`` corresponding SMPL-X body joint index.
        offset: ``(n_markers, 3)`` mean marker position in the segment's local
            frame, in millimetres.
        residual_mm: ``(n_markers,)`` RMS deviation from that fixed offset. Low
            values mean a genuinely rigid attachment; high values mean the
            marker slides over soft tissue and should be down-weighted.
        n_observations: ``(n_markers,)`` frames used per marker.
    """

    marker_names: list[str]
    segment_index: np.ndarray
    segment_name: list[str]
    smplx_joint: np.ndarray
    offset: np.ndarray
    residual_mm: np.ndarray
    n_observations: np.ndarray


def quat_to_matrix(q: np.ndarray) -> np.ndarray:
    """Convert ``(..., 4)`` xyzw quaternions to ``(..., 3, 3)`` rotation matrices."""
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    m = np.empty(q.shape[:-1] + (3, 3), dtype=q.dtype)
    m[..., 0, 0] = 1 - 2 * (y * y + z * z)
    m[..., 0, 1] = 2 * (x * y - z * w)
    m[..., 0, 2] = 2 * (x * z + y * w)
    m[..., 1, 0] = 2 * (x * y + z * w)
    m[..., 1, 1] = 1 - 2 * (x * x + z * z)
    m[..., 1, 2] = 2 * (y * z - x * w)
    m[..., 2, 0] = 2 * (x * z - y * w)
    m[..., 2, 1] = 2 * (y * z + x * w)
    m[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return m


def solve_attachment(
    trc: TrcData,
    seg: NokovSegments,
    max_frames: int = 4000,
) -> MarkerAttachment:
    """Assign every marker to the segment whose local frame it is most rigid in.

    Args:
        trc: marker trajectories, already trimmed to the valid span.
        seg: segment trajectories covering the same frames.
        max_frames: cap on frames used, subsampled evenly across the take.

    Returns:
        The recovered :class:`MarkerAttachment`.
    """
    if trc.n_frames != seg.n_frames:
        raise ValueError(
            f"frame count mismatch: {trc.n_frames} marker frames vs {seg.n_frames} segment frames"
        )

    stride = max(1, trc.n_frames // max_frames)
    sel = np.arange(0, trc.n_frames, stride)

    markers = trc.positions[sel]  # (F, M, 3)
    origins = seg.positions[sel]  # (F, S, 3)
    rot = quat_to_matrix(seg.quaternions[sel])  # (F, S, 3, 3)

    n_markers = trc.n_markers
    n_segments = seg.n_segments

    best_seg = np.zeros(n_markers, dtype=int)
    best_off = np.zeros((n_markers, 3))
    best_res = np.full(n_markers, np.inf)
    n_obs = np.zeros(n_markers, dtype=int)

    for m in range(n_markers):
        ok = np.isfinite(markers[:, m, 0])
        n_obs[m] = int(ok.sum())
        if n_obs[m] < 10:
            continue
        for s in range(n_segments):
            # Frames where this segment is solved too; masked (NaN) segment frames, e.g. from
            # scripts/relabel_marker_swaps.py, must not disqualify the segment.
            ok_s = ok & np.isfinite(rot[:, s]).all(axis=(1, 2)) & np.isfinite(origins[:, s]).all(axis=1)
            if ok_s.sum() < 10:
                continue
            # Express the marker in the segment's local frame each frame.
            rel = markers[ok_s, m] - origins[ok_s, s]
            local = np.einsum("fij,fi->fj", rot[ok_s, s], rel)  # R^T @ rel
            offset = local.mean(axis=0)
            res = float(np.sqrt(((local - offset) ** 2).sum(axis=-1).mean()))
            if res < best_res[m]:
                best_res[m] = res
                best_seg[m] = s
                best_off[m] = offset

    segment_name = [seg.segment_names[s] for s in best_seg]
    smplx_joint = np.array([NOKOV_TO_SMPLX_JOINT[n] for n in segment_name], dtype=int)

    return MarkerAttachment(
        marker_names=list(trc.marker_names),
        segment_index=best_seg,
        segment_name=segment_name,
        smplx_joint=smplx_joint,
        offset=best_off,
        residual_mm=best_res,
        n_observations=n_obs,
    )
