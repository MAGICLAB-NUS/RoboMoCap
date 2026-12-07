"""Build the G1 footstep program bank from FMF v2 labels (GT programs).

Train recordings of splits/splits.json, all families except SM. Output npz:
  rows (N, 7) PROG_FIELDS, sorted by (session, t_start); sess_off (S+1,); sess_dur (S,) robot seconds;
  sess_kind (S,) 0=gt 1=fmf_error 2=synthetic; sess_key/family (S,); starts (K, 2) [session, t] with both feet
  in contact (episode start candidates).
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from common import EXCLUDED_FAMILIES, OUT, leg_length, load_label_intervals, manifest, splits, to_robot, G1_LEG

KIND_GT, KIND_FMF, KIND_SYN = 0, 1, 2


def contact_starts(rows, dur, step=0.25, margin=2.0):
    """Times on a grid where both feet are in contact (episode start candidates)."""
    t = np.arange(0.0, max(dur - margin, 0.0), step)
    both = np.ones(len(t), bool)
    for side in (0, 1):
        r = rows[rows[:, 0] == side]
        inside = ((r[None, :, 1] <= t[:, None]) & (r[None, :, 2] >= t[:, None])).any(1) if len(r) else np.zeros(len(t), bool)
        both &= inside
    return t[both]


def actor_scales(sessions):
    first = {}
    for s in sessions:
        first.setdefault(s["actor"], s["session"])
    return {a: G1_LEG / leg_length(sess) for a, sess in first.items()}


def assemble(programs):
    """programs: list of dicts(rows, dur, kind, key, actor, family) -> bank arrays."""
    rows, off, starts = [], [0], []
    for i, p in enumerate(programs):
        rows.append(p["rows"])
        off.append(off[-1] + len(p["rows"]))
        st = contact_starts(p["rows"], p["dur"])
        starts.append(np.stack([np.full(len(st), i, np.float32), st.astype(np.float32)], 1))
    return dict(
        rows=np.concatenate(rows).astype(np.float32),
        sess_off=np.array(off, np.int64),
        sess_dur=np.array([p["dur"] for p in programs], np.float32),
        sess_kind=np.array([p["kind"] for p in programs], np.int8),
        sess_key=np.array([p["key"] for p in programs]),
        sess_family=np.array([p["family"] for p in programs]),
        starts=np.concatenate(starts).astype(np.float32),
    )


def gt_programs(keys, scales, min_steps=4):
    progs, stats = [], defaultdict(lambda: defaultdict(float))
    for s in manifest():
        if s["key"] not in keys or s["family"] in EXCLUDED_FAMILIES:
            continue
        iv = load_label_intervals(s["key"])
        if len(iv) < min_steps:
            stats[s["family"]]["skipped"] += 1
            continue
        sc = scales[s["actor"]]
        rows, n_clip = to_robot(iv, sc)
        dur = s["duration_s"] * np.sqrt(sc)
        progs.append(dict(rows=rows, dur=float(dur), kind=KIND_GT, key=s["key"], actor=s["actor"], family=s["family"]))
        st = stats[s["family"]]
        st["sessions"] += 1
        st["hours_robot"] += dur / 3600
        st["steps"] += len(rows)
        st["clipped"] += n_clip
    return progs, stats


def fmf_error_programs(keys, scales, model_path, variants, seed=0):
    """GT label intervals perturbed by the val-fitted FMF error model (kind 1)."""
    from error_model import ErrorModel
    em, rng, progs = ErrorModel(model_path), np.random.default_rng(seed), []
    for s in manifest():
        if s["key"] not in keys or s["family"] in EXCLUDED_FAMILIES:
            continue
        iv = load_label_intervals(s["key"])
        if len(iv) < 4:
            continue
        sc = scales[s["actor"]]
        for v in range(variants):
            noisy, conf = em.apply(iv, rng)
            if len(noisy) < 4:
                continue
            rows, _ = to_robot(noisy, sc, conf=conf)
            progs.append(dict(rows=rows, dur=float(s["duration_s"] * np.sqrt(sc)), kind=KIND_FMF,
                              key=f"{s['key']}#fmf{v}", actor=s["actor"], family=s["family"]))
    return progs


def synthetic_programs(n, scales, seed=1):
    from synthetic import session
    rng, vals, progs = np.random.default_rng(seed), list(scales.values()), []
    for i in range(n):
        iv, dur = session(rng)
        sc = float(rng.choice(vals))
        rows, _ = to_robot(iv, sc)
        progs.append(dict(rows=rows, dur=float(dur * np.sqrt(sc)), kind=KIND_SYN, key=f"synthetic_{i:05d}",
                          actor="synthetic", family="SYN"))
    return progs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT / "bank_v1.npz"))
    ap.add_argument("--error-model", default=str(OUT / "error_model_v1.npz"))
    ap.add_argument("--fmf-variants", type=int, default=1, help="FMF-error variants per GT session (0 = none)")
    ap.add_argument("--synthetic", type=int, default=1000, help="synthetic 60 s sessions")
    a = ap.parse_args()
    keys = set(splits()["train"])
    sessions = [s for s in manifest() if s["key"] in keys]
    scales = actor_scales(sessions)
    progs, stats = gt_programs(keys, scales)
    if a.fmf_variants:
        progs += fmf_error_programs(keys, scales, a.error_model, a.fmf_variants)
    if a.synthetic:
        progs += synthetic_programs(a.synthetic, scales)
    bank = assemble(progs)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **bank)
    kinds = {n: int((bank["sess_kind"] == k).sum()) for n, k in (("gt", KIND_GT), ("fmf_error", KIND_FMF),
                                                                   ("synthetic", KIND_SYN))}
    summary = dict(out=a.out, sessions=len(progs), kinds=kinds, steps=int(len(bank["rows"])),
                   starts=int(len(bank["starts"])), robot_hours=round(float(bank["sess_dur"].sum() / 3600), 1),
                   families={f: {k: (round(v, 1) if isinstance(v, float) else v) for k, v in st.items()}
                             for f, st in sorted(stats.items())})
    for f, st in summary["families"].items():
        st["clip_rate"] = round(st["clipped"] / max(st["steps"], 1), 3)
    print(json.dumps(summary, indent=1))
    Path(a.out).with_suffix(".json").write_text(json.dumps(summary, indent=1) + "\n")


if __name__ == "__main__":
    main()
