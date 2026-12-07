"""Decoding of dense probabilities into intervals and event / step-relative metrics."""
from collections import defaultdict

import numpy as np

from fmf.reconstruction.common import drop_short_runs, fill_short_gaps, runs, to_local, wrap
from fmf.reconstruction.data.sessions import F

TOLS = (5, 10, 20)  # frames at 100 Hz: 50 / 100 / 200 ms
STEP_RADII = (0.03, 0.05, 0.10)


def decode(prob, on=0.6, off=0.4, min_len=8, gap=3):
    """prob: T, 2 support probabilities -> interval rows in INTERVAL_FIELDS layout (footprint NaN)."""
    T = len(prob)
    rows = []
    for f in range(2):
        loose = prob[:, f] > off
        sup = np.zeros(T, bool)
        for s, e in runs(loose):
            k = np.flatnonzero(prob[s:e, f] > on)
            if len(k):
                sup[s:e] = True  # hysteresis: a loose run that reaches the on-threshold
        sup = drop_short_runs(fill_short_gaps(sup, gap), min_len)
        for s, e in runs(sup):
            rows.append((f, s, e, s == 0, e == T, np.nan, np.nan, np.nan, 0, 0))
    rows.sort(key=lambda r: (r[1], r[0]))
    return np.array(rows, np.float64).reshape(-1, len(F))


def _greedy(cost, ok):
    pairs = []
    if cost.size == 0:
        return pairs
    order = np.argsort(cost, axis=None)
    ur, uc = set(), set()
    for flat in order:
        i, j = np.unravel_index(flat, cost.shape)
        if not ok[i, j]:
            break
        if i not in ur and j not in uc:
            ur.add(i)
            uc.add(j)
            pairs.append((i, j))
    return pairs


def match_times(r, p, tol):
    c = np.abs(np.asarray(r, float)[:, None] - np.asarray(p, float)[None])
    c = c.reshape(len(r), len(p))
    return _greedy(c, c <= tol)


def match_intervals(ref, pred, min_iou=0.3):
    """One-to-one per side by temporal IoU."""
    out = {}
    for f in range(2):
        ri, pi = np.flatnonzero(ref[:, 0] == f), np.flatnonzero(pred[:, 0] == f)
        if not len(ri) or not len(pi):
            continue
        rs, re = ref[ri, 1][:, None], ref[ri, 2][:, None]
        ps, pe = pred[pi, 1][None], pred[pi, 2][None]
        inter = np.clip(np.minimum(re, pe) - np.maximum(rs, ps), 0, None)
        iou = inter / (np.maximum(re, pe) - np.minimum(rs, ps))
        for i, j in _greedy(-iou, iou >= min_iou):
            out[ri[i]] = pi[j]
    return out


def predecessor(iv, i):
    """Support predecessor of interval i: other-foot interval active at touchdown, else any active, else the
    most recent ending within 1 s. Deterministic, no strict alternation."""
    s, side = iv[i, 1], iv[i, 0]
    act = [j for j in range(len(iv)) if j != i and iv[j, 1] < s and iv[j, 2] >= s - 5]
    other = [j for j in act if iv[j, 0] != side]
    for cand in (other, act):
        if cand:
            return max(cand, key=lambda j: iv[j, 1])
    prev = [j for j in range(len(iv)) if j != i and iv[j, 2] <= s and s - iv[j, 2] <= 100]
    return max(prev, key=lambda j: iv[j, 2]) if prev else None


def rel_step(iv, i, j):
    d = to_local(iv[i, 5:7], iv[j, 7], iv[j, 5:7])
    return d, wrap(iv[i, 7] - iv[j, 7])


class Accumulator:
    def __init__(self):
        self.c = defaultdict(float)
        self.lists = defaultdict(list)

    def add_session(self, ref, pred, prob, sup_ref, lmask, footprints=True):
        T = len(sup_ref)
        c, L = self.c, self.lists
        pb = prob > 0.5
        m = lmask.astype(bool)
        c["tp"] += (pb & sup_ref & m).sum()
        c["fp"] += (pb & ~sup_ref & m).sum()
        c["fn"] += (~pb & sup_ref & m).sum()
        bad = ~lmask.all(1)
        near_bad = np.convolve(bad.astype(float), np.ones(21), "same") > 0
        for ev, col, cens in (("td", 1, 3), ("lo", 2, 4)):
            tr = {f: ref[(ref[:, 0] == f) & (ref[:, cens] == 0), col] for f in range(2)}
            tp = {}
            for f in range(2):
                x = pred[(pred[:, 0] == f) & (pred[:, cens] == 0), col]
                x = x[(x > 0) & (x < T)]
                tp[f] = x[~near_bad[np.clip(x.astype(int), 0, T - 1)]]
            for tol in TOLS:
                for f in range(2):
                    mt = match_times(tr[f], tp[f], tol)
                    c[f"{ev}_match@{tol}"] += len(mt)
                    if tol == TOLS[-1]:
                        L[f"{ev}_err"] += [tp[f][j] - tr[f][i] for i, j in mt]
                    if tol == 10:  # unmatched predictions that land on the other foot's event
                        um = sorted(set(range(len(tp[f]))) - {j for _, j in mt})
                        c[f"{ev}_side_swap"] += len(match_times(tr[1 - f], tp[f][um], tol))
            c[f"{ev}_ref"] += sum(len(v) for v in tr.values())
            c[f"{ev}_pred"] += sum(len(v) for v in tp.values())
        c["dur_ref"] += (ref[:, 2] - ref[:, 1]).sum()
        c["n_ref_iv"] += len(ref)
        c["n_pred_iv"] += len(pred)
        if not footprints:
            return
        mi = match_intervals(ref, pred)
        for i, j in mi.items():
            if np.isfinite(ref[i, 5]) and np.isfinite(pred[j, 5]):
                L["abs_xy"].append(np.linalg.norm(pred[j, 5:7] - ref[i, 5:7]))
                L["abs_yaw"].append(abs(wrap(pred[j, 7] - ref[i, 7])))
        for i in range(len(ref)):
            if ref[i, 3] or not np.isfinite(ref[i, 5]):
                continue
            j = predecessor(ref, i)
            if j is None or not np.isfinite(ref[j, 5]):
                continue
            c["pairs_ref"] += 1
            if i in mi and j in mi and np.isfinite(pred[mi[i], 5]) and np.isfinite(pred[mi[j], 5]):
                dr, yr = rel_step(ref, i, j)
                dp, yp = rel_step(pred, mi[i], mi[j])
                L["rel_xy"].append(np.linalg.norm(dp - dr))
                L["rel_yaw"].append(abs(wrap(yp - yr)))
                L["rel_ref_len"].append(np.linalg.norm(dr))

    def summary(self):
        c, L = self.c, self.lists
        out = {}
        out["support_f1"] = 2 * c["tp"] / max(2 * c["tp"] + c["fp"] + c["fn"], 1)
        for ev in ("td", "lo"):
            for tol in TOLS:
                m = c[f"{ev}_match@{tol}"]
                p, r = m / max(c[f"{ev}_pred"], 1), m / max(c[f"{ev}_ref"], 1)
                out[f"{ev}_P@{tol * 10}ms"], out[f"{ev}_R@{tol * 10}ms"] = p, r
                out[f"{ev}_F1@{tol * 10}ms"] = 2 * p * r / max(p + r, 1e-9)
            e = np.abs(L[f"{ev}_err"]) * 10 if L[f"{ev}_err"] else [np.nan]
            out[f"{ev}_mae_ms"] = float(np.mean(e))
            out[f"{ev}_median_ms"] = float(np.median(e))
            out[f"{ev}_bias_ms"] = float(np.mean(L[f"{ev}_err"]) * 10) if L[f"{ev}_err"] else np.nan
            out[f"{ev}_side_swap_rate"] = c[f"{ev}_side_swap"] / max(c[f"{ev}_pred"], 1)
        out["n_td_ref"] = c["td_ref"]
        if c["pairs_ref"]:
            rx, ry = np.array(L["rel_xy"]), np.rad2deg(L["rel_yaw"])
            n = c["pairs_ref"]
            out["step_pairs_ref"] = n
            out["step_coverage"] = len(rx) / n
            out["step_xy_cm_mean"] = float(rx.mean() * 100) if len(rx) else np.nan
            out["step_xy_cm_median"] = float(np.median(rx) * 100) if len(rx) else np.nan
            out["step_xy_cm_p90"] = float(np.percentile(rx, 90) * 100) if len(rx) else np.nan
            out["step_yaw_deg_mean"] = float(ry.mean()) if len(ry) else np.nan
            out["step_yaw_deg_p90"] = float(np.percentile(ry, 90)) if len(ry) else np.nan
            out["step_yaw_deg_median"] = float(np.median(ry)) if len(ry) else np.nan
            for r in STEP_RADII:
                out[f"step_hit@{int(r * 100)}cm"] = float((rx <= r).sum() / n)  # detection-aware
        if L["abs_xy"]:
            out["anchor_xy_cm_median"] = float(np.median(L["abs_xy"]) * 100)
            out["anchor_xy_cm_mean"] = float(np.mean(L["abs_xy"]) * 100)
            out["anchor_xy_cm_p90"] = float(np.percentile(L["abs_xy"], 90) * 100)
            out["anchor_yaw_deg_mean"] = float(np.rad2deg(np.mean(L["abs_yaw"])))
            out["anchor_yaw_deg_p90"] = float(np.rad2deg(np.percentile(L["abs_yaw"], 90)))
            out["anchor_yaw_deg_median"] = float(np.rad2deg(np.median(L["abs_yaw"])))
        return out
