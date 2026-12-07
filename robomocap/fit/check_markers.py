"""Validate the Nokov marker set before any SMPL-X fitting.

The TRC header declares more marker labels than there are data columns, so the
name-to-column mapping cannot be taken on trust. This script checks the mapping
against geometry that must hold for a correctly labelled full-body set, and
reports the occlusion statistics that gate whether a session is usable.

Takes sessions (release paths or original names, wildcards ok; the main body's raw/mocap TRC is checked)
or TRC files. Exit code 1 if any session has issues.

Usage:
    python -m robomocap.fit.check_markers 'actions/*/P01/*'
    python -m robomocap.fit.check_markers path/to/Body0.trc
"""

from __future__ import annotations

import sys
from pathlib import Path

from .. import paths
import numpy as np

from ..io.session import Session, discover
from ..io.trc import TrcData, read_trc

# Pairs whose separation is fixed by bone or by rigid marker plate, with the
# tolerance (mm of standard deviation) above which the labelling is suspect.
RIGID_PAIRS: list[tuple[str, str, float]] = [
    ("LHeadFront", "LHeadBack", 8.0),
    ("RHeadFront", "RHeadBack", 8.0),
    ("LHeadFront", "RHeadFront", 8.0),
    ("LWristIn", "LWristOut", 8.0),
    ("RWristIn", "RWristOut", 8.0),
    ("WaistLFront", "WaistRFront", 12.0),
    ("WaistLBack", "WaistRBack", 12.0),
    ("LElbow", "LWristOut", 15.0),
    ("RElbow", "RWristOut", 15.0),
    ("LKnee", "LAnkleOut", 15.0),
    ("RKnee", "RAnkleOut", 15.0),
    ("LHeel", "LToe", 12.0),
    ("RHeel", "RToe", 12.0),
]

# Markers expected near the top and bottom of the body in the vertical axis.
TOP_MARKERS = ["HeadTop", "LHeadFront", "RHeadFront", "LHeadBack", "RHeadBack"]
BOTTOM_MARKERS = ["LToe", "RToe", "LHeel", "RHeel", "LMT1", "RMT1", "LMT5", "RMT5"]

LEFT_PREFIXED = [n for n in ("LShoulderFront", "LElbow", "LWristOut", "LKnee", "LAnkleOut", "LToe")]
RIGHT_PREFIXED = [n for n in ("RShoulderFront", "RElbow", "RWristOut", "RKnee", "RAnkleOut", "RToe")]

MAX_MISSING_FRACTION = 0.05
MAX_GAP_FRAMES = 48  # 200 ms at 240 Hz


def vertical_axis(trc: TrcData) -> tuple[int, float]:
    """Return the index of the up axis and its sign, from head-above-foot geometry."""
    top = np.nanmean(np.stack([trc.marker(n) for n in TOP_MARKERS]), axis=(0, 1))
    bottom = np.nanmean(np.stack([trc.marker(n) for n in BOTTOM_MARKERS]), axis=(0, 1))
    delta = top - bottom
    axis = int(np.argmax(np.abs(delta)))
    return axis, float(np.sign(delta[axis]))


def check_vertical(trc: TrcData, axis: int, sign: float) -> list[str]:
    issues = []
    up = trc.positions[..., axis] * sign
    head = np.nanmean(up[:, [trc.index(n) for n in TOP_MARKERS]], axis=1)
    feet = np.nanmean(up[:, [trc.index(n) for n in BOTTOM_MARKERS]], axis=1)
    valid = np.isfinite(head) & np.isfinite(feet)
    bad = np.mean(head[valid] <= feet[valid])
    if bad > 0.01:
        issues.append(f"head below feet in {bad:.1%} of frames (expected ~0)")
    return issues


def check_lateral(trc: TrcData, axis: int) -> list[str]:
    """Left markers must stay on the left side of the pelvis frame.

    The subject walks and turns, so a world-axis test is meaningless. The
    lateral direction is rebuilt per frame from the waist markers and the up
    axis, then left/right markers are projected onto it.
    """
    issues = []
    up = np.zeros(3)
    up[axis] = 1.0

    waist_l = np.nanmean(
        trc.positions[:, [trc.index(n) for n in ("WaistLFront", "WaistLSide", "WaistLBack")]], axis=1
    )
    waist_r = np.nanmean(
        trc.positions[:, [trc.index(n) for n in ("WaistRFront", "WaistRSide", "WaistRBack")]], axis=1
    )
    lateral = waist_l - waist_r
    lateral = lateral - (lateral @ up)[:, None] * up[None, :]
    norm = np.linalg.norm(lateral, axis=-1, keepdims=True)
    lateral = np.divide(lateral, norm, out=np.full_like(lateral, np.nan), where=norm > 1e-6)
    origin = 0.5 * (waist_l + waist_r)

    for lname, rname in zip(LEFT_PREFIXED, RIGHT_PREFIXED):
        proj_l = np.einsum("ij,ij->i", trc.marker(lname) - origin, lateral)
        proj_r = np.einsum("ij,ij->i", trc.marker(rname) - origin, lateral)
        valid = np.isfinite(proj_l) & np.isfinite(proj_r)
        if not valid.any():
            continue
        wrong = np.mean(proj_l[valid] <= proj_r[valid])
        if wrong > 0.02:
            issues.append(
                f"{lname} is not left of {rname} in {wrong:.1%} of frames; possible L/R label swap"
            )
    return issues


def check_rigid_pairs(trc: TrcData) -> tuple[list[str], list[tuple[str, float, float, float]]]:
    issues = []
    rows = []
    for a, b, tol in RIGID_PAIRS:
        if a not in trc.marker_names or b not in trc.marker_names:
            issues.append(f"missing marker for pair {a}/{b}")
            continue
        d = np.linalg.norm(trc.marker(a) - trc.marker(b), axis=-1)
        d = d[~np.isnan(d)]
        if d.size == 0:
            issues.append(f"{a}-{b}: no frames where both markers are visible")
            continue
        mean, std = float(d.mean()), float(d.std())
        rows.append((f"{a}-{b}", mean, std, tol))
        if std > tol:
            issues.append(f"{a}-{b}: length std {std:.1f} mm exceeds {tol:.0f} mm (mean {mean:.1f} mm)")
    return issues, rows


def check_continuity(trc: TrcData) -> list[str]:
    """Flag implausible per-frame jumps, which indicate marker identity swaps.

    Steps across an occlusion boundary are excluded: a marker reappearing after
    a gap legitimately moves far, and counting that would flag every marker.
    """
    issues = []
    valid = np.isfinite(trc.positions[..., 0])
    both_valid = valid[:-1] & valid[1:]
    step = np.linalg.norm(np.diff(trc.positions, axis=0), axis=-1)
    step = np.where(both_valid, step, np.nan)
    limit = 5000.0 / trc.rate  # 5 m/s ceiling for any body marker

    with np.errstate(invalid="ignore"):
        worst = np.nanmax(np.where(np.isfinite(step), step, -np.inf), axis=0)
        n_bad = np.nansum(step > limit, axis=0)

    total = int(n_bad.sum())
    if total:
        offenders = np.flatnonzero(n_bad > 0)
        order = offenders[np.argsort(-n_bad[offenders])][:5]
        detail = ", ".join(
            f"{trc.marker_names[m]} x{n_bad[m]} (worst {worst[m] * trc.rate / 1000:.0f} m/s)"
            for m in order
        )
        issues.append(
            f"{total} velocity spikes over 5 m/s across {offenders.size} markers "
            f"({total / (trc.n_frames * trc.n_markers) * 1e6:.1f} per million samples); worst: {detail}"
        )
    return issues


def report(path: str) -> bool:
    raw = read_trc(path)
    lo, hi = raw.valid_span()
    trc = raw.trimmed()
    print(f"\n=== {path}")
    print(f"    {raw.n_frames} frames @ {raw.rate:g} Hz ({raw.times[-1]:.2f} s), {raw.n_markers} markers")
    if lo or hi != raw.n_frames - 1:
        print(f"    trimmed empty lead-in/tail: analysing frames {lo}-{hi} "
              f"({trc.n_frames} frames, {trc.n_frames / trc.rate:.2f} s)")

    # The Time column is quantised to whole milliseconds, so per-frame deltas
    # alternate between 4 and 5 ms at 240 Hz. Effective rate over the whole take
    # is the meaningful figure.
    dt = np.diff(raw.times)
    if dt.size:
        effective = (raw.n_frames - 1) / (raw.times[-1] - raw.times[0])
        print(f"    effective rate {effective:.2f} Hz (header {raw.rate:g} Hz), "
              f"frame deltas {dt.min() * 1000:.0f}-{dt.max() * 1000:.0f} ms (ms-quantised)")
        if abs(effective - raw.rate) > 0.5:
            print("    WARNING: effective rate deviates from header rate")

    interior_blank = int(np.sum(np.all(~np.isfinite(trc.positions[..., 0]), axis=1)))
    if interior_blank:
        print(f"    WARNING: {interior_blank} fully empty frames inside the valid span")

    axis, sign = vertical_axis(trc)
    print(f"    inferred up axis: {'XYZ'[axis]} (sign {sign:+.0f})")

    issues: list[str] = []
    issues += check_vertical(trc, axis, sign)
    issues += check_lateral(trc, axis)
    pair_issues, rows = check_rigid_pairs(trc)
    issues += pair_issues
    issues += check_continuity(trc)

    print("    rigid-pair stability (mean +/- std, mm):")
    for label, mean, std, tol in rows:
        flag = "  <-- unstable" if std > tol else ""
        print(f"      {label:28s} {mean:8.1f} +/- {std:6.2f}   tol {tol:.0f}{flag}")

    miss = trc.missing_fraction()
    gaps = trc.longest_gap()
    order = np.argsort(-miss)
    print("    worst occlusion:")
    for m in order[:8]:
        print(f"      {trc.marker_names[m]:16s} missing {miss[m] * 100:5.2f}%  longest gap {gaps[m]:5d} frames "
              f"({gaps[m] / trc.rate * 1000:7.1f} ms)")
    print(f"    overall missing {miss.mean() * 100:.2f}%, fully clean markers {(miss == 0).sum()}/{trc.n_markers}")

    failed = [
        trc.marker_names[m]
        for m in range(trc.n_markers)
        if miss[m] > MAX_MISSING_FRACTION or gaps[m] > MAX_GAP_FRAMES
    ]
    if failed:
        issues.append(
            f"{len(failed)} markers exceed the quality gate "
            f"(>{MAX_MISSING_FRACTION:.0%} missing or >{MAX_GAP_FRAMES} frame gap): {', '.join(failed)}"
        )

    if issues:
        print("    ISSUES:")
        for msg in issues:
            print(f"      - {msg}")
    else:
        print("    OK: no issues found")
    return not issues


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 2
    files = [a for a in argv if a.endswith(".trc") and Path(a).is_file()]
    pats = [a for a in argv if a not in files]
    for rel in discover(paths.DATA, pats) if pats else []:
        s = Session(paths.DATA, rel)
        p = s.mocap(f"{s.main_body()}.trc")
        if p is None:
            print(f"{rel}: no {s.main_body()}.trc")
        else:
            files.append(str(p))
    ok = True
    for path in files:
        ok &= report(path)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
