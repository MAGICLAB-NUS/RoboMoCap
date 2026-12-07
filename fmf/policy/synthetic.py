"""Synthetic human-scale footstep sessions (coverage of rare commands), in the FMF interval format."""
import numpy as np

from common import rot2, wrap

MODES = dict(        # (prob, fwd range, extra lateral range, yaw per step range) in human metres / rad
    walk=(0.40, (0.35, 0.80), (0.00, 0.05), (-0.25, 0.25)),
    back=(0.10, (-0.45, -0.15), (0.00, 0.05), (-0.15, 0.15)),
    side=(0.15, (-0.10, 0.10), (0.10, 0.35), (-0.10, 0.10)),
    turn=(0.15, (-0.10, 0.15), (0.00, 0.05), (-0.9, 0.9)),
    stand=(0.20, None, None, None),
)


def session(rng, duration=60.0, width=0.2):
    """Returns intervals (n, 10): side, start, end (100 Hz frames), 0, 0, x, y, yaw, 0, 1."""
    names = list(MODES)
    probs = np.array([MODES[n][0] for n in names])
    feet = {0: np.array([0.0, width / 2, 0.0]), 1: np.array([0.0, -width / 2, 0.0])}
    start = {0: 0.0, 1: 0.0}
    rows = []
    t = rng.uniform(0.5, 2.0)
    swing = int(rng.integers(2))
    while t < duration:
        mode = names[rng.choice(len(names), p=probs / probs.sum())]
        if mode == "stand":
            t += rng.uniform(1.0, 4.0)
            continue
        _, fr, lr, yr = MODES[mode]
        side_dir = rng.choice([-1, 1])
        turn = rng.uniform(*yr)
        for _ in range(int(rng.integers(3, 11))):
            sw_t, ds_t = rng.uniform(0.30, 0.50), rng.uniform(0.05, 0.30)
            st = feet[1 - swing]
            sign = 1 if swing == 0 else -1
            lat = sign * width
            if mode == "side":
                lat += side_dir * rng.uniform(*lr) if side_dir == sign else 0.0
            yaw = wrap(st[2] + turn * rng.uniform(0.6, 1.0))
            off = rot2(st[2]) @ np.array([rng.uniform(*fr), lat])
            # close the swing foot's contact, then land it
            rows.append([swing, start[swing] * 100, t * 100, 0, 0, *feet[swing], 0, 1])
            land = t + sw_t
            feet[swing] = np.array([st[0] + off[0], st[1] + off[1], yaw])
            start[swing] = land
            t = land + ds_t
            swing = 1 - swing
    for s in (0, 1):
        rows.append([s, start[s] * 100, max(t, start[s] + 0.5) * 100, 0, 0, *feet[s], 0, 1])
    rows = np.array(rows, np.float64)
    return rows[np.argsort(rows[:, 1], kind="stable")], max(t, duration)
