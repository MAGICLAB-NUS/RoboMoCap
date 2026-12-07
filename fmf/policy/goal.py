"""FootstepProgramGoal: replay human footstep programs (FMF format) as the G1 command.

Each env replays a window of one program from the bank (kind sampled by `kind_weights`: GT, FMF-error, synthetic),
anchored at reset so the program's initial stance maps onto the robot's pelvis. Observation (40):
  contact schedule, per foot, at t + k * horizon / points (2 x points)
  per foot, the current/next and the following foothold: dx, dy (pelvis yaw frame), cos/sin dyaw, time to start
State also exposes, for the reward: world target of each foot's current/next foothold and commanded contact.
"""
from typing import Any, Dict, Tuple

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from flax import struct

from loco_mujoco.core.observations.goals import Goal
from loco_mujoco.core.utils.mujoco import mj_jntname2qposid

GAP = 100.0   # seconds between sessions on the global timeline
TICK = 0.01   # program time unit (s); times are int32 ticks (float32 cannot resolve dt on a 1e6 s timeline)


@struct.dataclass
class FootstepProgramState:
    t: jax.Array             # global program time, int32 ticks
    t_begin: jax.Array       # session start (global ticks)
    t_end: jax.Array         # session end (global ticks)
    theta: float             # anchor: world = R(theta) p + (tx, ty)
    tx: float
    ty: float
    kind: int
    tgt: jax.Array           # (2, 3) world x, y, yaw of each foot's current/next foothold
    cmd_contact: jax.Array   # (2,) commanded contact at t
    cmd_contact_tol: jax.Array   # (2,) commanded contact anywhere in [t - tol, t + tol]
    foothold_id: jax.Array   # (2,) int32 bank row of each foot's current/next foothold (one touchdown reward each)


def _rot(a, v):
    c, s = jnp.cos(a), jnp.sin(a)
    return jnp.stack([c * v[..., 0] - s * v[..., 1], s * v[..., 0] + c * v[..., 1]], -1)


def _wrap(a):
    return (a + jnp.pi) % (2 * jnp.pi) - jnp.pi


def _yaw_from_quat(q):   # (w, x, y, z)
    return jnp.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))


class FootstepProgramGoal(Goal):

    def __init__(self, info_props: Dict, bank_path: str, kind_weights=(0.5, 0.3, 0.2), schedule_horizon=1.0,
                 schedule_points=10, max_tts=2.0, contact_tol=0.05, root_foot_offset=(-0.026, 0.0),
                 max_starts_per_kind=200000, seed=0, **kwargs):
        self._root_jnt = info_props["root_free_joint_xml_name"]
        self.P = int(schedule_points)
        self._taus = jnp.asarray(np.round(np.arange(self.P) * schedule_horizon / self.P / TICK), jnp.int32)
        self.max_tts, self.tol = float(max_tts), int(round(contact_tol / TICK))
        self._root_off = jnp.array(root_foot_offset, jnp.float32)
        self._load_bank(bank_path, kind_weights, max_starts_per_kind, seed)
        super().__init__(info_props, n_visual_geoms=0, **kwargs)

    # ------------------------------------------------------------------ bank
    def _load_bank(self, path, kind_weights, max_starts, seed):
        b = np.load(path)
        rows, off, dur, kind = b["rows"], b["sess_off"], b["sess_dur"].astype(np.float64), b["sess_kind"]
        base = np.concatenate([[0.0], np.cumsum(dur + GAP)[:-1]])
        assert (base[-1] + dur[-1]) / TICK < 2 ** 31 - 1, "bank timeline overflows int32 ticks"
        sess_of_row = np.repeat(np.arange(len(dur)), np.diff(off))
        tick = lambda x: np.round(np.asarray(x, np.float64) / TICK).astype(np.int64)  # noqa: E731
        self._base_np, self._dur_np, self._tick = base, dur, tick
        g_start = tick(rows[:, 1] + base[sess_of_row])
        g_end = tick(rows[:, 2] + base[sess_of_row])
        foot = []
        for side in (0, 1):
            m = rows[:, 0] == side
            o = np.argsort(g_start[m], kind="stable")
            foot.append(dict(S=g_start[m][o], E=g_end[m][o], X=rows[m, 3][o], Y=rows[m, 4][o], W=rows[m, 5][o]))
        self._S = [jnp.asarray(f["S"], jnp.int32) for f in foot]
        self._E = [jnp.asarray(f["E"], jnp.int32) for f in foot]
        self._XYW = [jnp.asarray(np.stack([f["X"], f["Y"], f["W"]], 1), jnp.float32) for f in foot]
        rng = np.random.default_rng(seed)
        st = b["starts"]
        cand_t, cand_b, cand_e, kstart, kcount, w = [], [], [], [], [], []
        for k, wk in enumerate(kind_weights):
            sel = np.flatnonzero(kind[st[:, 0].astype(int)] == k)
            if len(sel) == 0 or wk <= 0:
                continue
            if len(sel) > max_starts:
                sel = rng.choice(sel, max_starts, replace=False)
            s = st[sel, 0].astype(int)
            kstart.append(sum(len(x) for x in cand_t))
            kcount.append(len(sel))
            w.append(wk)
            cand_t.append(tick(st[sel, 1] + base[s]))
            cand_b.append(tick(base[s]))
            cand_e.append(tick(base[s] + dur[s]))
        self._cand = jnp.asarray(np.stack([np.concatenate(cand_t), np.concatenate(cand_b),
                                           np.concatenate(cand_e)], 1), jnp.int32)
        self._kstart = jnp.asarray(kstart, jnp.int32)
        self._kcount = jnp.asarray(kcount, jnp.int32)
        self._klogits = jnp.log(jnp.asarray(w, jnp.float32) / sum(w))

    # ------------------------------------------------------------------ program queries
    def _idx(self, f, t):
        n = self._S[f].shape[0]
        return jnp.clip(jnp.searchsorted(self._S[f], t, side="right") - 1, 0, n - 1)

    def _contact(self, f, t, tb, te):
        i = self._idx(f, t)
        c = (self._S[f][i] >= tb) & (self._S[f][i] <= t) & (self._E[f][i] >= t)
        return c | (t > te)   # after the session: stand

    def _footholds(self, f, t, tb, te):
        n = self._S[f].shape[0]
        i = self._idx(f, t)
        c = self._contact(f, t, tb, te)

        def ok(j):
            jj = jnp.clip(j, 0, n - 1)
            return (j < n) & (self._S[f][jj] < te) & (self._S[f][jj] >= tb)

        j1 = jnp.where(c, i, i + 1)
        j1 = jnp.clip(jnp.where(ok(j1), j1, i), 0, n - 1)
        j2 = jnp.clip(jnp.where(ok(j1 + 1), j1 + 1, j1), 0, n - 1)
        tts = jnp.clip((self._S[f][jnp.stack([j1, j2])] - t).astype(jnp.float32) * TICK, 0.0, self.max_tts)
        return self._XYW[f][jnp.stack([j1, j2])], tts, j1

    @staticmethod
    def _dt_ticks(env):
        n = round(env.dt / TICK)
        assert abs(n * TICK - env.dt) < 1e-9, f"env.dt {env.dt} must be a multiple of {TICK}"
        return jnp.int32(n)

    def _to_world(self, xyw, st):
        xy = _rot(st.theta, xyw[..., :2]) + jnp.stack([st.tx, st.ty])
        return xy, _wrap(xyw[..., 2] + st.theta)

    # ------------------------------------------------------------------ Goal API
    def _init_from_mj(self, env, model, data, current_obs_size):
        self.min = [-np.inf] * self.dim
        self.max = [np.inf] * self.dim
        self.obs_ind = np.arange(current_obs_size, current_obs_size + self.dim)
        self._root_qpos = np.array(mj_jntname2qposid(self._root_jnt, model))
        self._initialized_from_mj = True

    @property
    def has_visual(self) -> bool:
        return False

    @property
    def dim(self) -> int:
        return 2 * self.P + 4 * 5

    def init_state(self, env, key, model, data, backend):
        z2, zi = jnp.zeros(2, bool), jnp.int32(0)
        return FootstepProgramState(t=zi, t_begin=zi, t_end=zi, theta=0.0, tx=0.0, ty=0.0, kind=0,
                                    tgt=jnp.zeros((2, 3)), cmd_contact=z2, cmd_contact_tol=z2,
                                    foothold_id=jnp.full(2, -1, jnp.int32))

    def reset_state(self, env, model, data, carry, backend):
        key, k1, k2 = jax.random.split(carry.key, 3)
        k = jax.random.categorical(k1, self._klogits)
        idx = self._kstart[k] + jnp.floor(jax.random.uniform(k2) * self._kcount[k]).astype(jnp.int32)
        t0, tb, te = self._cand[idx, 0], self._cand[idx, 1], self._cand[idx, 2]
        st = self.state_at(data, t0, tb, te, k, self.anchor(data, t0))
        obs_states = carry.observation_states.replace(**{self.name: st})
        return data, carry.replace(key=key, observation_states=obs_states)

    def anchor(self, data, t0):
        """(theta, tx, ty) mapping the program's stance at tick t0 onto the robot's pelvis."""
        feet = jnp.stack([self._XYW[f][self._idx(f, t0)] for f in (0, 1)])
        mid_p = feet[:, :2].mean(0)
        h_p = jnp.arctan2(jnp.sin(feet[:, 2]).sum(), jnp.cos(feet[:, 2]).sum())
        q = data.qpos[self._root_qpos]
        yaw_r = _yaw_from_quat(q[3:7])
        theta = yaw_r - h_p
        tau = q[:2] + _rot(yaw_r, self._root_off) - _rot(theta, mid_p)
        return jnp.stack([theta, tau[0], tau[1]])

    def state_at(self, data, t0, tb, te, kind, anchor):
        st = FootstepProgramState(t=t0, t_begin=tb, t_end=te, theta=anchor[0], tx=anchor[1], ty=anchor[2], kind=kind,
                                  tgt=jnp.zeros((2, 3)), cmd_contact=jnp.ones(2, bool),
                                  cmd_contact_tol=jnp.ones(2, bool), foothold_id=jnp.full(2, -1, jnp.int32))
        return self._update_targets(st)

    def session_ticks(self, sess, t_local):
        """Global (t, t_begin, t_end) ticks for a time (s) within bank session `sess`."""
        b = self._base_np[sess]
        return (int(self._tick(b + t_local)), int(self._tick(b)), int(self._tick(b + self._dur_np[sess])))

    def _update_targets(self, st):
        tgt, c, ct, ids = [], [], [], []
        for f in (0, 1):
            xyw, _, j1 = self._footholds(f, st.t, st.t_begin, st.t_end)
            xy, yaw = self._to_world(xyw[0], st)
            tgt.append(jnp.concatenate([xy, yaw[None]]))
            c.append(self._contact(f, st.t, st.t_begin, st.t_end))
            ct.append(self._contact(f, st.t - self.tol, st.t_begin, st.t_end) |
                      self._contact(f, st.t + self.tol, st.t_begin, st.t_end))
            ids.append(j1.astype(jnp.int32))
        return st.replace(tgt=jnp.stack(tgt), cmd_contact=jnp.stack(c), cmd_contact_tol=jnp.stack(ct),
                          foothold_id=jnp.stack(ids))

    def get_obs_and_update_state(self, env, model, data, carry, backend) -> Tuple[Any, Any]:
        st = getattr(carry.observation_states, self.name)
        st = self._update_targets(st)
        q = data.qpos[self._root_qpos]
        yaw_r = _yaw_from_quat(q[3:7])
        sched, feet = [], []
        for f in (0, 1):
            sched.append(self._contact(f, st.t + self._taus, st.t_begin, st.t_end).astype(jnp.float32))
            xyw, tts, _ = self._footholds(f, st.t, st.t_begin, st.t_end)
            xy, yaw = self._to_world(xyw, st)
            rel = _rot(-yaw_r, xy - q[:2])
            dyaw = _wrap(yaw - yaw_r)
            feet.append(jnp.concatenate([rel, jnp.cos(dyaw)[:, None], jnp.sin(dyaw)[:, None], tts[:, None]], 1).ravel())
        obs = jnp.concatenate(sched + feet)
        st = st.replace(t=st.t + self._dt_ticks(env))
        carry = carry.replace(observation_states=carry.observation_states.replace(**{self.name: st}))
        return obs, carry


class StonesProgramGoal(FootstepProgramGoal):
    """FootstepProgramGoal on stepping stones (terrain SquareStonesTerrain, no floor).

    Pillars (2 + 2 * (back + 1 + fwd)): two fixed stones under the starting feet, then per foot the program footholds
    from `back` before to `fwd` after the current one, moved every step. Stone size per episode: with p_flat one huge
    stone (flat ground), else uniform in size_range. A stone whose centre lies within max(d/2 - foot_margin, dedup)
    (L-inf) of an earlier visible stone is hidden (stacked boxes NaN / degrade the MJX solver). Size and start stones live in the terrain state.
    """

    def __init__(self, info_props: Dict, size_range=(0.18, 0.5), p_flat=0.2, flat_size=100.0, stone_height=0.3,
                 back=2, fwd=5, dedup=0.03, foot_margin=0.10, **kwargs):
        self.size_range, self.p_flat, self.flat_size = tuple(size_range), float(p_flat), float(flat_size)
        self.h, self.back, self.fwd, self.dedup = float(stone_height), int(back), int(fwd), float(dedup)
        self.foot_margin = float(foot_margin)
        self.n_pillars = 2 + 2 * (self.back + 1 + self.fwd)
        super().__init__(info_props, **kwargs)
        self._sites = None

    def _init_from_mj(self, env, model, data, current_obs_size):
        super()._init_from_mj(env, model, data, current_obs_size)
        self._sites = jnp.array([mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, n) for n in ("left_foot", "right_foot")])

    def _stones(self, st, start_xy, d):
        xy, ok = [start_xy], [jnp.ones(2, bool)]
        offs = jnp.arange(-self.back, self.fwd + 1)
        for f in (0, 1):
            n = self._S[f].shape[0]
            j = self._idx(f, st.t) + offs
            jj = jnp.clip(j, 0, n - 1)
            ok.append((j >= 0) & (j < n) & (self._S[f][jj] >= st.t_begin) & (self._S[f][jj] < st.t_end))
            xy.append(self._to_world(self._XYW[f][jj], st)[0])
        xy, ok = jnp.concatenate(xy), jnp.concatenate(ok)
        k = xy.shape[0]
        # hide a stone whose centre is covered by an earlier visible one (foot half-length margin), greedy in order
        r = jnp.maximum(d / 2 - self.foot_margin, self.dedup)
        near = jnp.max(jnp.abs(xy[:, None] - xy[None]), -1) < r
        tri = jnp.tril(jnp.ones((k, k), bool), -1)

        def body(j, keep):
            return keep.at[j].set(ok[j] & ~jnp.any(near[j] & tri[j] & keep))
        ok = jax.lax.fori_loop(0, k, body, jnp.zeros(k, bool))
        hide = jnp.stack([-1000.0 - 2.0 * self.flat_size * jnp.arange(k), jnp.zeros(k)], 1)   # far beyond any stone size
        return jnp.where(ok[:, None], xy, hide)

    def _write(self, carry, xy, d):
        k = xy.shape[0]
        ts = carry.terrain_state
        ts = ts.replace(positions=jnp.concatenate([xy, jnp.full((k, 1), -self.h / 2)], 1),
                        sizes=jnp.tile(jnp.stack([d / 2, d / 2, jnp.float32(self.h / 2)]), (k, 1)),
                        quats=jnp.tile(jnp.array([1.0, 0.0, 0.0, 0.0]), (k, 1)), desired_z=0.0)
        return carry.replace(terrain_state=ts)

    def reset_state(self, env, model, data, carry, backend):
        data, carry = super().reset_state(env, model, data, carry, backend)
        key, k1, k2 = jax.random.split(carry.key, 3)
        lo, hi = self.size_range
        d = jnp.where(jax.random.uniform(k1) < self.p_flat, self.flat_size, jax.random.uniform(k2, minval=lo, maxval=hi))
        start = data.site_xpos[self._sites, :2]
        st = getattr(carry.observation_states, self.name)
        carry = carry.replace(key=key)
        return data, self._write(carry, self._stones(st, start, d), d)

    def get_obs_and_update_state(self, env, model, data, carry, backend):
        st = getattr(carry.observation_states, self.name)
        ts = carry.terrain_state
        d = ts.sizes[0, 0] * 2
        carry = self._write(carry, self._stones(st, ts.positions[:2, :2], d), d)
        return super().get_obs_and_update_state(env, model, data, carry, backend)
