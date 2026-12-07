"""FMF error model fitted on validation participants only (no test data).

Fit: match FMF `pred` intervals to GT label intervals (same side, temporal overlap) on the val split predictions.
Stores joint samples of (start, end timing error, footprint error in the GT foot frame, gate), the miss / false / swap
rates and false-interval durations. Apply: perturb GT human intervals into an FMF-like program (conf = gate).
"""
import argparse
import json
from pathlib import Path

import numpy as np

from common import OUT, clean, load_label_intervals, rot2, wrap



def match(gt, pred, min_overlap=0.3):
    """Greedy one-to-one match by overlap fraction (of the shorter interval). Returns pairs, unmatched gt, pred,
    and swapped pairs (overlap with the other side)."""
    pairs, used_p = [], set()
    for i, g in enumerate(gt):
        best, best_ov = -1, 0.0
        for j in np.flatnonzero(pred[:, 0] == g[0]):
            if j in used_p:
                continue
            ov = min(g[2], pred[j, 2]) - max(g[1], pred[j, 1])
            frac = ov / max(min(g[2] - g[1], pred[j, 2] - pred[j, 1]), 1)
            if frac > best_ov:
                best, best_ov = j, frac
        if best >= 0 and best_ov >= min_overlap:
            pairs.append((i, best))
            used_p.add(best)
    mg = {i for i, _ in pairs}
    miss = [i for i in range(len(gt)) if i not in mg]
    false = [j for j in range(len(pred)) if j not in used_p]
    swaps = 0
    for j in false:   # a false interval overlapping an unmatched GT interval of the other side counts as a swap
        p = pred[j]
        for i in miss:
            g = gt[i]
            if g[0] != p[0] and min(g[2], p[2]) - max(g[1], p[1]) > 0.3 * (p[2] - p[1]):
                swaps += 1
                break
    return pairs, miss, false, swaps


def fit(pred_dir, out):
    samples, false_dur, n_gt, n_pred, n_miss, n_false, n_swap, hours = [], [], 0, 0, 0, 0, 0, 0.0
    files = sorted(p for p in Path(pred_dir).glob("*.npz"))
    for f in files:
        key = f.stem
        gt = load_label_intervals(key)
        z = np.load(f)
        pred = clean(z["pred"])
        hours += z["probability"].shape[0] / 100 / 3600
        pairs, miss, false, swaps = match(gt, pred)
        n_gt += len(gt)
        n_pred += len(pred)
        n_miss += len(miss)
        n_false += len(false)
        n_swap += swaps
        for i, j in pairs:
            g, p = gt[i], pred[j]
            d = rot2(-g[7]) @ (p[5:7] - g[5:7])
            samples.append([p[1] - g[1], p[2] - g[2], d[0], d[1], wrap(p[7] - g[7]), p[9]])
        false_dur += [pred[j, 2] - pred[j, 1] for j in false]
    samples = np.array(samples, np.float32)
    rates = dict(miss=n_miss / n_gt, false_per_gt=n_false / n_gt, swap=n_swap / n_gt)
    np.savez_compressed(out, samples=samples, false_dur=np.array(false_dur, np.float32),
                        rates=np.array([rates["miss"], rates["false_per_gt"], rates["swap"]], np.float32))
    pos = np.linalg.norm(samples[:, 2:4], axis=1) * 100
    summary = dict(
        out=str(out), sessions=len(files), hours=round(hours, 2), gt_intervals=n_gt, pred_intervals=n_pred,
        matched=len(samples), rates={k: round(v, 4) for k, v in rates.items()},
        touchdown_err_ms=dict(median=float(np.median(np.abs(samples[:, 0])) * 10), p90=float(np.percentile(np.abs(samples[:, 0]), 90) * 10)),
        liftoff_err_ms=dict(median=float(np.median(np.abs(samples[:, 1])) * 10), p90=float(np.percentile(np.abs(samples[:, 1]), 90) * 10)),
        footprint_err_cm=dict(median=float(np.median(pos)), p90=float(np.percentile(pos, 90))),
        yaw_err_deg=dict(median=float(np.degrees(np.median(np.abs(samples[:, 4])))),
                         p90=float(np.degrees(np.percentile(np.abs(samples[:, 4]), 90)))),
        gate=dict(median=float(np.median(samples[:, 5])), p10=float(np.percentile(samples[:, 5], 10))),
        corr_gate_vs_footprint_err=float(np.corrcoef(samples[:, 5], pos)[0, 1]),
    )
    return summary


class ErrorModel:
    def __init__(self, path):
        z = np.load(path)
        self.samples, self.false_dur = z["samples"], z["false_dur"]
        self.miss, self.false_per_gt, self.swap = (float(x) for x in z["rates"])

    def apply(self, iv, rng):
        """GT human intervals -> FMF-like intervals (sorted) and per-interval confidence (gate)."""
        out, conf = [], []
        for g in iv:
            if rng.random() < self.miss:
                continue
            s = self.samples[rng.integers(len(self.samples))]
            r = g.copy()
            r[1], r[2] = g[1] + s[0], max(g[2] + s[1], g[1] + s[0] + 5)
            r[5:7] = g[5:7] + rot2(g[7]) @ s[2:4]
            r[7] = wrap(g[7] + s[4])
            if rng.random() < self.swap:
                r[0] = 1 - r[0]
            out.append(r)
            conf.append(s[5])
        n_false = rng.poisson(self.false_per_gt * len(iv))
        for _ in range(n_false):   # spurious short contact near a random GT interval of the same foot
            g = iv[rng.integers(len(iv))]
            dur = self.false_dur[rng.integers(len(self.false_dur))]
            t0 = g[2] + rng.uniform(0, 60)
            r = g.copy()
            r[1], r[2] = t0, t0 + dur
            s = self.samples[rng.integers(len(self.samples))]
            r[5:7] = g[5:7] + rot2(g[7]) @ s[2:4]
            out.append(r)
            conf.append(min(s[5], 0.5))
        if not out:
            return np.zeros((0, iv.shape[1])), np.zeros(0)
        out, conf = np.array(out), np.array(conf, np.float32)
        order = np.argsort(out[:, 1], kind="stable")
        return out[order], conf[order]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-dir", required=True, help="FMF val predictions (fmf.reconstruction.evaluate)")
    ap.add_argument("--out", default=str(OUT / "error_model_v1.npz"))
    a = ap.parse_args()
    s = fit(a.pred_dir, a.out)
    print(json.dumps(s, indent=1))
    Path(a.out).with_suffix(".json").write_text(json.dumps(s, indent=1) + "\n")


if __name__ == "__main__":
    main()
