"""Shared evaluation metrics (our policy and the Mind Your Steps comparison)."""
import numpy as np

RADII = (0.05, 0.10, 0.15)


def timefree_recall(rows, world, landings, t0, t1, radii=RADII):
    """Human footholds starting in (t0, t1) matched in order to robot landings of the same foot, ignoring timing.

    rows: GT program rows (side, start, end, ...); world: (n, 2) their world positions; landings: list of
    (foot, time, xy). For each foot, footholds are visited in time order; each is matched to the first later landing
    (after the previous match) within the radius. Returns (hits per radius, number of footholds).
    """
    hits, n = dict.fromkeys(radii, 0), 0
    for f in (0, 1):
        gj = np.flatnonzero((rows[:, 0] == f) & (rows[:, 1] > t0 + 0.05) & (rows[:, 1] < t1))
        lp = np.array([p for ff, t, p in sorted(landings, key=lambda x: x[1]) if ff == f]).reshape(-1, 2)
        n += len(gj)
        if not len(gj) or not len(lp):
            continue
        dist = np.linalg.norm(world[gj][:, None] - lp[None], axis=-1)      # (footholds, landings)
        for r in radii:
            hits[r] += _max_ordered_matches(dist < r)
    return hits, n


def _max_ordered_matches(ok):
    """Largest order-preserving matching (each foothold and landing used once), like an LCS over `ok`."""
    a, b = ok.shape
    dp = np.zeros((a + 1, b + 1), np.int32)
    for i in range(1, a + 1):
        for j in range(1, b + 1):
            dp[i, j] = max(dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1] + int(ok[i - 1, j - 1]))
    return int(dp[a, b])


def landings_from(contact, foot, alive, t0, dt):
    """Touchdowns (contact rising edges while alive) as (foot, time, xy)."""
    out = []
    for f in (0, 1):
        for s in np.flatnonzero(contact[1:, f] & ~contact[:-1, f] & alive[1:]) + 1:
            out.append((f, t0 + s * dt, foot[s, f]))
    return out


def timefree_matches(rows, world, landings, t0, t1, radii=RADII):
    """Per-foothold version of timefree_recall: (row indices of the footholds, {radius: matched bool per foothold})."""
    idx, got = [], {r: [] for r in radii}
    for f in (0, 1):
        gj = np.flatnonzero((rows[:, 0] == f) & (rows[:, 1] > t0 + 0.05) & (rows[:, 1] < t1))
        lp = np.array([p for ff, t, p in sorted(landings, key=lambda x: x[1]) if ff == f]).reshape(-1, 2)
        idx.extend(gj.tolist())
        dist = np.linalg.norm(world[gj][:, None] - lp[None], axis=-1) if len(lp) else np.zeros((len(gj), 0))
        for r in radii:
            got[r].extend(_ordered_match_mask(dist < r).tolist())
    return np.array(idx, int), {r: np.array(v, bool) for r, v in got.items()}


def _ordered_match_mask(ok):
    """Which rows (footholds) take part in one largest order-preserving matching."""
    a, b = ok.shape
    out = np.zeros(a, bool)
    if not a or not b:
        return out
    dp = np.zeros((a + 1, b + 1), np.int32)
    for i in range(1, a + 1):
        for j in range(1, b + 1):
            dp[i, j] = max(dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1] + int(ok[i - 1, j - 1]))
    i, j = a, b
    while i > 0 and j > 0:
        if ok[i - 1, j - 1] and dp[i, j] == dp[i - 1, j - 1] + 1:
            out[i - 1] = True
            i, j = i - 1, j - 1
        elif dp[i - 1, j] >= dp[i, j - 1]:
            i -= 1
        else:
            j -= 1
    return out
