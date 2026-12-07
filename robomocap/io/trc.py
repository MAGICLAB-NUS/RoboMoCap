"""Reader for Nokov TRC marker files.

The Nokov export writes a header row that declares more marker name slots than
there are data columns (duplicate labels such as ``C7_1``/``WaistLFront_4``
appear after the real set). The number of markers in ``NumMarkers`` and the
actual column count are authoritative; names are truncated to match.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class TrcData:
    """A parsed TRC file.

    Attributes:
        marker_names: ``(n_markers,)`` labels, truncated to the real column count.
        positions: ``(n_frames, n_markers, 3)`` in millimetres, NaN where occluded.
        times: ``(n_frames,)`` seconds from the TRC ``Time`` column.
        frame_numbers: ``(n_frames,)`` original frame indices.
        timestamps: ``(n_frames,)`` raw values of the ``Timestamp`` column.
        rate: nominal sample rate in Hz from the header.
        path: source file.
    """

    marker_names: list[str]
    positions: np.ndarray
    times: np.ndarray
    frame_numbers: np.ndarray
    timestamps: np.ndarray
    rate: float
    path: str

    @property
    def n_frames(self) -> int:
        return self.positions.shape[0]

    @property
    def n_markers(self) -> int:
        return self.positions.shape[1]

    def index(self, name: str) -> int:
        return self.marker_names.index(name)

    def marker(self, name: str) -> np.ndarray:
        """``(n_frames, 3)`` track for one marker."""
        return self.positions[:, self.index(name)]

    def valid_span(self) -> tuple[int, int]:
        """Longest contiguous run of frames (inclusive) carrying marker data.

        Nokov emits a couple of duplicated frames at index 0, then a block of
        empty frames while the solver locks on, before real data begins. Taking
        the first-to-last populated frame would therefore keep the dead block,
        so the longest populated run is used instead.
        """
        populated = np.isfinite(self.positions[..., 0]).any(axis=1)
        if not populated.any():
            raise ValueError(f"{self.path}: no frame contains marker data")

        best = (0, -1)
        start = None
        for i, flag in enumerate(populated):
            if flag and start is None:
                start = i
            elif not flag and start is not None:
                if i - 1 - start > best[1] - best[0]:
                    best = (start, i - 1)
                start = None
        if start is not None and len(populated) - 1 - start > best[1] - best[0]:
            best = (start, len(populated) - 1)
        return best

    def trimmed(self) -> "TrcData":
        """A copy restricted to :meth:`valid_span`."""
        lo, hi = self.valid_span()
        if lo == 0 and hi == self.n_frames - 1:
            return self
        return TrcData(
            marker_names=list(self.marker_names),
            positions=self.positions[lo : hi + 1],
            times=self.times[lo : hi + 1],
            frame_numbers=self.frame_numbers[lo : hi + 1],
            timestamps=self.timestamps[lo : hi + 1],
            rate=self.rate,
            path=self.path,
        )

    def missing_fraction(self) -> np.ndarray:
        """``(n_markers,)`` fraction of frames where the marker is occluded."""
        return np.isnan(self.positions[..., 0]).mean(axis=0)

    def longest_gap(self) -> np.ndarray:
        """``(n_markers,)`` longest consecutive run of occluded frames."""
        out = np.zeros(self.n_markers, dtype=int)
        for m in range(self.n_markers):
            bad = np.isnan(self.positions[:, m, 0])
            best = run = 0
            for flag in bad:
                run = run + 1 if flag else 0
                best = max(best, run)
            out[m] = best
        return out


def read_trc(path: str) -> TrcData:
    """Parse a Nokov TRC file into a :class:`TrcData`."""
    with open(path, encoding="latin-1") as fh:
        lines = fh.read().splitlines()

    header_keys = lines[1].split("\t")
    header_vals = lines[2].split("\t")
    header = {k.strip(): v.strip() for k, v in zip(header_keys, header_vals)}
    rate = float(header["DataRate"])
    declared_markers = int(header["NumMarkers"])

    # Row 3 holds marker names in every third column after Frame#/Time/Timestamp.
    name_fields = lines[3].split("\t")[3:]
    declared_names = [n.strip() for n in name_fields if n.strip()]

    data_rows = []
    for line in lines[5:]:
        if not line.strip():
            continue
        parts = line.rstrip("\n").split("\t")
        # Nokov appends a trailing empty field; drop it before counting.
        while parts and parts[-1].strip() == "":
            parts.pop()
        data_rows.append(parts)

    if not data_rows:
        raise ValueError(f"no data rows in {path}")

    # Rows recorded before the solver locked on carry only Frame#/Time/Timestamp.
    # They are kept as all-NaN so frame indices stay aligned with Nokov numbering.
    n_cols = max(len(p) for p in data_rows)
    # The column count is authoritative. ``NumMarkers`` counts only the physical
    # markers, so a Tracker export that also carries ``RCalc::`` recalculated
    # markers legitimately has more columns than the header declares.
    n_markers = (n_cols - 3) // 3
    if n_markers < declared_markers:
        raise ValueError(
            f"{path}: NumMarkers={declared_markers} but only {n_markers} marker columns present"
        )
    names = declared_names[:n_markers]
    if len(names) < n_markers:
        names += [f"marker{i}" for i in range(len(names), n_markers)]

    n_frames = len(data_rows)
    positions = np.full((n_frames, n_markers, 3), np.nan, dtype=np.float64)
    times = np.zeros(n_frames)
    frame_numbers = np.zeros(n_frames, dtype=np.int64)
    timestamps = np.zeros(n_frames, dtype=np.float64)

    for i, parts in enumerate(data_rows):
        frame_numbers[i] = int(parts[0])
        times[i] = float(parts[1])
        timestamps[i] = float(parts[2]) if parts[2].strip() else np.nan
        if len(parts) < n_cols:
            continue
        for m in range(n_markers):
            base = 3 + 3 * m
            if parts[base].strip():
                positions[i, m, 0] = float(parts[base])
                positions[i, m, 1] = float(parts[base + 1])
                positions[i, m, 2] = float(parts[base + 2])

    return TrcData(
        marker_names=names,
        positions=positions,
        times=times,
        frame_numbers=frame_numbers,
        timestamps=timestamps,
        rate=rate,
        path=path,
    )
