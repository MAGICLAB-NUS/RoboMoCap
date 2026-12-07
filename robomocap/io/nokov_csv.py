"""Reader for Nokov hierarchical segment CSV exports (``*-Body0.csv``).

The file holds, per segment and per frame, both parent-relative and global
translation/rotation. The global columns are what matter for fitting a body
model, since they need no forward kinematics and no bone-axis convention.

Layout: a ``[SegmentNames&Hierarchy]`` block defines the skeleton, then a
``[SegmentData]`` block whose first header row places each segment name at the
column where its field group starts, and whose second header row names the
fields. Both header rows are parsed rather than assuming a fixed stride, since
the field group differs between the Body and Tracker exports.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class NokovSegments:
    """Parsed global segment trajectories.

    Attributes:
        segment_names: ``(n_segments,)`` names in file order.
        parents: ``(n_segments,)`` parent index, -1 for the root.
        positions: ``(n_frames, n_segments, 3)`` global translation in mm.
        quaternions: ``(n_frames, n_segments, 4)`` global rotation as xyzw.
        timestamps: ``(n_frames,)`` epoch milliseconds as written by Nokov.
        valid: ``(n_frames,)`` False where the solver had not locked on.
        rate: nominal sample rate in Hz.
        path: source file.
    """

    segment_names: list[str]
    parents: np.ndarray
    positions: np.ndarray
    quaternions: np.ndarray
    timestamps: np.ndarray
    valid: np.ndarray
    rate: float
    path: str

    @property
    def n_frames(self) -> int:
        return self.positions.shape[0]

    @property
    def n_segments(self) -> int:
        return self.positions.shape[1]

    def index(self, name: str) -> int:
        return self.segment_names.index(name)

    def valid_span(self) -> tuple[int, int]:
        """Longest contiguous run of solved frames, inclusive."""
        best = (0, -1)
        start = None
        for i, flag in enumerate(self.valid):
            if flag and start is None:
                start = i
            elif not flag and start is not None:
                if i - 1 - start > best[1] - best[0]:
                    best = (start, i - 1)
                start = None
        if start is not None and len(self.valid) - 1 - start > best[1] - best[0]:
            best = (start, len(self.valid) - 1)
        if best[1] < best[0]:
            raise ValueError(f"{self.path}: no solved frames")
        return best

    def trimmed(self) -> "NokovSegments":
        lo, hi = self.valid_span()
        return NokovSegments(
            segment_names=list(self.segment_names),
            parents=self.parents.copy(),
            positions=self.positions[lo : hi + 1],
            quaternions=self.quaternions[lo : hi + 1],
            timestamps=self.timestamps[lo : hi + 1],
            valid=self.valid[lo : hi + 1],
            rate=self.rate,
            path=self.path,
        )


def _find_block(lines: list[str], tag: str) -> int:
    for i, line in enumerate(lines):
        if line.strip() == tag:
            return i
    raise ValueError(f"missing {tag} block")


def read_body_csv(path: str) -> NokovSegments:
    """Parse a Nokov hierarchical segment CSV."""
    with open(path, encoding="latin-1") as fh:
        lines = fh.read().splitlines()

    head_keys = [k.strip() for k in lines[2].split(",")]
    head_vals = [v.strip() for v in lines[3].split(",")]
    head = dict(zip(head_keys, head_vals))
    rate = float(head["DataFrameRate"])

    hier_start = _find_block(lines, "[SegmentNames&Hierarchy]")
    data_start = _find_block(lines, "[SegmentData]")

    segment_names: list[str] = []
    parent_names: list[str] = []
    for line in lines[hier_start + 2 : data_start]:
        if not line.strip():
            continue
        parts = [p.strip() for p in line.split(",")]
        segment_names.append(parts[0])
        parent_names.append(parts[1] if len(parts) > 1 else "")
    parents = np.array(
        [segment_names.index(p) if p in segment_names else -1 for p in parent_names], dtype=int
    )

    name_row = [c.strip() for c in lines[data_start + 1].split(",")]
    field_row = [c.strip() for c in lines[data_start + 2].split(",")]

    # Each segment name marks the first column of its field group.
    starts = [(i, n) for i, n in enumerate(name_row) if n and n != "Frame#"]
    if [n for _, n in starts] != segment_names:
        raise ValueError(f"{path}: segment order in [SegmentData] does not match the hierarchy block")

    wanted = ("XToGlobal", "YToGlobal", "ZToGlobal", "QxToGlobal", "QyToGlobal", "QzToGlobal", "QwToGlobal")
    col_of: list[dict[str, int]] = []
    for k, (start, _) in enumerate(starts):
        end = starts[k + 1][0] if k + 1 < len(starts) else len(field_row)
        group = {}
        for c in range(start, end):
            # Field names carry a trailing segment ordinal, e.g. XToGlobal1.
            base = field_row[c].rstrip("0123456789")
            if base in wanted and base not in group:
                group[base] = c
        missing = [w for w in wanted if w not in group]
        if missing:
            raise ValueError(f"{path}: segment {segment_names[k]} lacks columns {missing}")
        col_of.append(group)

    rows = [line for line in lines[data_start + 3 :] if line.strip()]
    n_frames = len(rows)
    n_segments = len(segment_names)
    positions = np.full((n_frames, n_segments, 3), np.nan)
    quaternions = np.full((n_frames, n_segments, 4), np.nan)
    timestamps = np.zeros(n_frames, dtype=np.float64)
    valid = np.zeros(n_frames, dtype=bool)

    for i, line in enumerate(rows):
        parts = line.split(",")
        timestamps[i] = float(parts[1]) if parts[1].strip() else 0.0
        for s in range(n_segments):
            g = col_of[s]
            try:
                positions[i, s] = [float(parts[g[k]]) for k in ("XToGlobal", "YToGlobal", "ZToGlobal")]
                quaternions[i, s] = [
                    float(parts[g[k]]) for k in ("QxToGlobal", "QyToGlobal", "QzToGlobal", "QwToGlobal")
                ]
            except (ValueError, IndexError):
                positions[i, s] = np.nan
                quaternions[i, s] = np.nan
        # Unsolved frames are written as all-zero with a zero timestamp; a real
        # frame always has a unit-norm root quaternion.
        valid[i] = timestamps[i] > 0 and np.isfinite(quaternions[i, 0]).all() and (
            abs(np.linalg.norm(quaternions[i, 0]) - 1.0) < 1e-3
        )

    return NokovSegments(
        segment_names=segment_names,
        parents=parents,
        positions=positions,
        quaternions=quaternions,
        timestamps=timestamps,
        valid=valid,
        rate=rate,
        path=path,
    )


def participant_from_filename(name: str, known: set[str] | None = None) -> str | None:
    """Participant from a Nokov export name ``mocap-<primitive>-S<nn>-<participant>-<take>-...``.

    Fallback for manifests without ``mocap_capture.participant``. Returns None unless the
    name is in ``known`` (when given): one upload uses a ``participant`` placeholder.
    """
    import re

    m = re.match(r"m?ocap-[^-]+-S\d+-([A-Za-z]+)-", name)  # one upload has the typo "ocap-"
    who = m.group(1).lower() if m else None
    return who if who and (known is None or who in known) else None
