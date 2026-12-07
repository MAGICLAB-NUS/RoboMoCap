"""Evaluate a G1 footstep policy on the FMF test (or, with --split val, validation) participants (MJX, GPU).

Use --split val for every design / checkpoint decision; test is for the final tables only. Note: the FMF error model
used in training was fitted on val predictions, so FMF-on-val is slightly optimistic (fine for relative decisions).

Sources (each converted to a G1 program with the participant's own scale): GT labels, FMF predictions, and optionally a
body baseline exported by export_baseline_footsteps.py (--baseline-dir). Sessions are cut into windows (default 20 s)
starting at GT double-support instants; with a baseline, only windows it fully covers are kept, for every source. Each
window is run once per source from the same anchor (GT stance at t0), randomization off, arms held as in training.
Metrics per source:
  fall rate, time alive;
  GT fidelity: touchdown error vs the GT foothold of the same foot and time, and GT-step recall = share of the human's
    footholds (while alive) the robot lands within 15 cm of, same foot, within +-0.5 s of that contact;
  command tracking: touchdown error vs the commanded foothold, contact-timing agreement with the command.
  python evaluate.py --policy <ckpt.pkl> [--baseline-dir <dir> --baseline-name EgoAllo] [--out <dir>]
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from bank import actor_scales, assemble  # noqa: E402
from common import OUT, clean, load_label_intervals, manifest, rot2, splits, to_robot  # noqa: E402
from eval_metrics import RADII, timefree_matches, timefree_recall  # noqa: E402

STONE_DEDUP = 0.12   # m (capped at d/2); footholds closer than this share one stone (stacked boxes NaN the MJX solver)
DR_FLAGS = ("add_d_gains_noise add_free_joint_ang_vel_noise add_free_joint_lin_vel_noise add_gravity_noise "
            "add_joint_pos_noise add_joint_vel_noise add_p_gains_noise add_policy_ang_vel_noise apply_action_filtering "
            "kick_robots push_robots randomize_base_mass randomize_com_displacement randomize_floor_geom_friction_rolling "
            "randomize_floor_geom_friction_tangential randomize_floor_geom_friction_torsional randomize_geom_damping "
            "randomize_geom_stiffness randomize_gravity randomize_joint_armature randomize_joint_damping "
            "randomize_joint_friction_loss randomize_link_mass randomize_model_geom_friction_rolling "
            "randomize_model_geom_friction_tangential randomize_model_geom_friction_torsional "
            "randomize_pillars_geom_friction_rolling randomize_pillars_geom_friction_tangential "
            "randomize_pillars_geom_friction_torsional").split()


def build_eval_bank(sources, path, split="test"):
    """sources: list of (name, dir or None for GT). Kind = index in sources. Returns bank, scale per key, coverage."""
    part = set(splits()[split])
    sess = {s["key"]: s for s in manifest() if s["key"] in part}
    keys = sorted(k for k in (p.stem for p in Path(sources[1][1]).glob("*.npz")) if k in sess)
    scales = actor_scales([sess[k] for k in keys])
    progs, cover, scale = [], {}, {}
    for k in keys:
        s = sess[k]
        sc = scales[s["actor"]]
        ivs, ok = [], True
        for name, d in sources:
            if d is None:
                iv = load_label_intervals(k)
            else:
                f = Path(d) / f"{k}.npz"
                if not f.exists():
                    ok = False
                    break
                z = np.load(f)
                iv = clean(z["pred"])
                if "covered" in z.files:
                    cover[k] = z["covered"]
            ok &= len(iv) >= 4
            ivs.append(iv)
        if not ok:
            continue
        scale[k] = sc
        for kind, iv in enumerate(ivs):
            rows, _ = to_robot(iv, sc)
            progs.append(dict(rows=rows, dur=float(s["duration_s"] * np.sqrt(sc)), kind=kind, key=k,
                              actor=s["actor"], family=s["family"]))
    bank = assemble(progs)
    np.savez_compressed(path, **bank)
    return bank, scale, cover


def windows(bank, n_sources, length, scale, cover, min_cover=0.99):
    """Per window: (session index per source, t0 local robot s). t0 = first GT double-support time per block."""
    out, dropped = [], 0
    keys, kinds, st = bank["sess_key"], bank["sess_kind"], bank["starts"]
    for g in np.flatnonzero(kinds == 0):
        idx = [int(np.flatnonzero((keys == keys[g]) & (kinds == k))[0]) for k in range(n_sources)]
        cand = np.sort(st[st[:, 0] == g, 1])
        for b in np.arange(0.0, bank["sess_dur"][g] - length, length):
            c = cand[(cand >= b) & (cand < b + length / 2)]
            if not len(c):
                continue
            cv = cover.get(str(keys[g]))
            if cv is not None:   # human-time 100 Hz coverage of the window
                ts = np.sqrt(scale[str(keys[g])])
                a0, a1 = int(c[0] / ts * 100), int((c[0] + length) / ts * 100)
                if cv[a0:a1].mean() < min_cover:
                    dropped += 1
                    continue
            out.append((idx, float(c[0])))
    return out, dropped


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", required=True)
    ap.add_argument("--config", default=str(Path(__file__).resolve().parent / "conf_g1_eval.yaml"),
                    help="policy config (control gains, action filter)")
    ap.add_argument("--split", choices=("test", "val"), default="test")
    ap.add_argument("--pred-dir", required=True, help="FMF predictions/<split> written by fmf.reconstruction.evaluate")
    ap.add_argument("--baseline-dir", default=None)
    ap.add_argument("--baseline-name", default="baseline")
    ap.add_argument("--window", type=float, default=20.0)
    ap.add_argument("--rollout", type=float, default=None, help="simulated seconds per window (default = window)")
    ap.add_argument("--arm-scale", type=float, default=0.0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--max-windows", type=int, default=0, help="evenly subsample windows (quick test)")
    ap.add_argument("--select", default=None, help="JSON file with [key, t0] windows to run (others skipped)")
    ap.add_argument("--footholds-out", action="store_true",
                    help="save per-foothold timing-free matches to <out>/footholds.npz (motion-type breakdown)")
    ap.add_argument("--keys", default=None, help="comma-separated session keys (or prefixes) to keep")
    ap.add_argument("--dump", action="store_true", help="save per-step qpos/contacts/feet to <out>/rollout.npz")
    ap.add_argument("--keep-dr", action="store_true", help="keep the config's domain randomization (debug)")
    ap.add_argument("--stones", type=float, default=0.0,
                    help="stepping-stone diameter (m): no floor, cylinders at the GT footholds of each window")
    ap.add_argument("--stone-height", type=float, default=0.3)
    ap.add_argument("--max-stones", type=int, default=48, help="pillars per env (2 under the starting feet)")
    ap.add_argument("--batch", type=int, default=0, help="envs simulated at once (0 = all; lower if out of GPU memory)")
    a = ap.parse_args()
    sources = [("gt", None), ("fmf", a.pred_dir)] + ([(a.baseline_name, a.baseline_dir)] if a.baseline_dir else [])
    out = Path(a.out or Path(a.policy).parent / (f"eval_{a.split}" + (f"_{a.baseline_name.lower()}" if a.baseline_dir else "")))
    out.mkdir(parents=True, exist_ok=True)
    bank_path = out / "eval_bank.npz"
    bank, scale, cover = build_eval_bank(sources, bank_path, a.split)
    wins, dropped = windows(bank, len(sources), a.window, scale, cover)
    if a.max_windows:
        wins = [wins[i] for i in np.linspace(0, len(wins) - 1, a.max_windows).astype(int)]
    if a.keys:
        pre = tuple(a.keys.split(","))
        wins = [w for w in wins if str(bank["sess_key"][w[0][0]]).startswith(pre)]
    if a.select:
        sel = {(k, round(t, 2)) for k, t, *_ in json.loads(Path(a.select).read_text())}
        wins = [w for w in wins if (str(bank["sess_key"][w[0][0]]), round(w[1], 2)) in sel]
    print(f"{len(scale)} sessions, {len(wins)} windows of {a.window:.0f} s ({dropped} dropped for coverage), "
          f"sources {[s for s, _ in sources]}", flush=True)

    import jax
    import jax.numpy as jnp
    from loco_mujoco import TaskFactory
    from loco_mujoco.algorithms import PPOJax
    from train import register
    register()

    c = OmegaConf.load(Path(a.config))
    e = c.experiment.env_params
    e.goal_params.bank_path = str(bank_path)
    e.goal_params.kind_weights = [1.0] * len(sources)
    action_filter = bool(e.domain_randomization_params.get("apply_action_filtering", False))
    if not a.keep_dr:
        for k in DR_FLAGS:   # randomization off; CustomRandomizer kept for its observation scaling
            e.domain_randomization_params[k] = False
        e.domain_randomization_params.apply_action_filtering = action_filter   # part of the controller, keep it
    c.experiment.num_envs = len(sources) * len(wins)
    e.horizon = int(round((a.rollout or a.window) / (e.timestep * e.n_substeps))) + 5   # no timeout reset mid-rollout
    if a.stones:   # stepping stones: no floor, cylinders (tops at z=0) at the GT footholds of each window
        e.terrain_type = "SquareStonesTerrain"
        e.terrain_params = dict(num_pillars=a.max_stones - 1, diameter=float(a.stones), remove_floor=True,
                                pillar_height=float(a.stone_height),
                                feet_collision=[f"{s}_foot_{i}_col" for s in ("left", "right") for i in (1, 2, 3)])
    c = OmegaConf.to_container(c, resolve=True)
    env = TaskFactory.get_factory_cls(c["experiment"]["task_factory"]["name"]).make(**c["experiment"]["env_params"])
    act_scale = np.ones(env.info.action_space.shape[0], np.float32)
    act_scale[15:] = a.arm_scale
    env._control_func._action_scale = act_scale
    goal = env._goal
    if os.getenv("NO_AUTORESET"):   # debug (--dump): keep the terminal state instead of auto-resetting
        env._mjx_reset_in_step = lambda s: s
    agent_conf, agent_state = PPOJax.load_agent(a.policy)
    ts = agent_state.train_state

    # per env: (program session, GT session, t0, kind)
    spec = [(idx[k], idx[0], t0, k) for k in range(len(sources)) for idx, t0 in wins]
    tick = np.array([goal.session_ticks(s, t0) for s, _, t0, _ in spec], np.int32)
    atick = np.array([goal.session_ticks(g, t0)[0] for _, g, t0, _ in spec], np.int32)
    kinds = np.array([k for *_, k in spec], np.int32)
    n = len(spec)
    lf, rf = (env._model.site(s).id for s in ("left_foot", "right_foot"))

    def gt_rows(g):
        return bank["rows"][bank["sess_off"][g]:bank["sess_off"][g + 1]]

    # stepping stones per env: GT footholds (program frame) in contact at t0 or starting inside the window
    n_st = max(a.max_stones - 2, 1)
    stone_xy, stone_ok = np.zeros((n, n_st, 2), np.float32), np.zeros((n, n_st), bool)
    for i, (_, g, t0, _) in enumerate(spec):
        r = gt_rows(g)
        keep = []   # stacked stones (repeated footholds) give hundreds of redundant contacts and NaN the solver
        for xy in r[(r[:, 2] >= t0) & (r[:, 1] <= t0 + a.window), 3:5]:
            if all(np.hypot(*(xy - k)) >= min(STONE_DEDUP, a.stones / 2) for k in keep):
                keep.append(xy)
        keep = np.array(keep[:n_st]).reshape(-1, 2)
        stone_xy[i, :len(keep)], stone_ok[i, :len(keep)] = keep, True

    def place(state, t, tb, te, ta, kind, sxy, sok):
        anc = goal.anchor(state.data, ta)
        gs = goal.state_at(state.data, t, tb, te, kind, anc)
        car = state.additional_carry
        car = car.replace(observation_states=car.observation_states.replace(**{goal.name: gs}),
                          reward_state=car.reward_state.replace(rewarded_id=gs.foothold_id))
        if a.stones:
            c_, s_ = jnp.cos(anc[0]), jnp.sin(anc[0])
            world = jnp.stack([c_ * sxy[:, 0] - s_ * sxy[:, 1] + anc[1], s_ * sxy[:, 0] + c_ * sxy[:, 1] + anc[2]], 1)
            feet = state.data.site_xpos[jnp.array([lf, rf]), :2]           # stones under the starting feet
            xy = jnp.concatenate([feet, world])
            near = jnp.linalg.norm(world[:, None] - feet[None], axis=-1).min(1) < min(STONE_DEDUP, a.stones / 2)
            ok = jnp.concatenate([jnp.ones(2, bool), sok & ~near])
            hide = jnp.stack([-50.0 - jnp.arange(xy.shape[0]), jnp.zeros(xy.shape[0])], 1)
            xy = jnp.where(ok[:, None], xy, hide)
            h = a.stone_height
            npil = xy.shape[0]
            pos = jnp.concatenate([xy, jnp.full((npil, 1), -h / 2)], 1)
            size = jnp.tile(jnp.array([a.stones / 2, a.stones / 2, h / 2]), (npil, 1))
            quat = jnp.tile(jnp.array([1.0, 0.0, 0.0, 0.0]), (npil, 1))
            car = car.replace(terrain_state=car.terrain_state.replace(positions=pos, sizes=size, quats=quat,
                                                                      desired_z=0.0))
        return state.replace(additional_carry=car)

    def act(obs):
        (pi, _), _ = agent_conf.network.apply({"params": ts.params, "run_stats": ts.run_stats}, obs,
                                              mutable=["run_stats"])
        return pi.mode()

    def step(state, _):
        state = jax.vmap(env.mjx_step)(state, jax.vmap(act)(state.observation))
        gs = getattr(state.additional_carry.observation_states, goal.name)
        if a.stones:   # no floor geom: contact = foot site at the stone-top level (falling below doesn't count)
            fz = state.data.site_xpos[:, jnp.array([lf, rf]), 2]
            contact = (fz < 0.035) & (fz > -0.03)
        else:
            contact = state.additional_carry.reward_state.prev_contact
        rec = dict(contact=contact,
                   foot=state.data.site_xpos[:, jnp.array([lf, rf]), :2],
                   tgt=gs.tgt, cmd=gs.cmd_contact, cmd_tol=gs.cmd_contact_tol, done=state.done,
                   absorbing=state.absorbing)
        if a.dump:
            rec["qpos"] = state.data.qpos
            rec["foot_z"] = state.data.site_xpos[:, jnp.array([lf, rf]), 2]
            rec["qpos_nan"] = jnp.isnan(state.data.qpos).any(-1)
            rec["obs_nan"] = jnp.isnan(state.observation).any(-1)
        return state, rec

    @jax.jit
    def rollout(keys, t, tb, te, ta, kind, sxy, sok):
        st = jax.vmap(env.mjx_reset)(keys)
        st = jax.vmap(place)(st, t, tb, te, ta, kind, sxy, sok)
        anc = getattr(st.additional_carry.observation_states, goal.name)
        stones = st.additional_carry.terrain_state.positions if a.stones else jnp.zeros((keys.shape[0], 1, 3))
        st, rec = jax.lax.scan(step, st, None, length=int(round((a.rollout or a.window) / env.dt)))
        return rec, jnp.stack([anc.theta, anc.tx, anc.ty], 1), stones

    keys = jax.random.split(jax.random.PRNGKey(0), n)
    args = [np.asarray(x) for x in (keys, tick[:, 0], tick[:, 1], tick[:, 2], atick, kinds, stone_xy, stone_ok)]
    B = min(a.batch or n, n)
    parts = []
    for b0 in range(0, n, B):   # fixed batch size (last batch padded with env 0) so the rollout compiles once
        idx = np.minimum(np.arange(b0, b0 + B), n - 1)
        r_, an_, st_ = rollout(*[jnp.asarray(x[idx]) for x in args])
        m = min(B, n - b0)
        parts.append(({k: np.asarray(v)[:, :m] for k, v in r_.items()}, np.asarray(an_)[:m], np.asarray(st_)[:m]))
    rec = {k: np.concatenate([p[0][k] for p in parts], 1) for k in parts[0][0]}   # (T, n, ...)
    anchors = np.concatenate([p[1] for p in parts])
    stones_w = np.concatenate([p[2] for p in parts])
    T, dt = rec["done"].shape[0], env.dt
    alive = np.concatenate([np.ones((1, n), bool), (np.cumsum(rec["done"], 0) == 0)[:-1]], 0)
    fell = rec["absorbing"].any(0) & (np.argmax(rec["done"], 0) < T - 1)

    def gt_rows(g):
        return bank["rows"][bank["sess_off"][g]:bank["sess_off"][g + 1]]

    q = lambda x: dict(median=float(np.median(x)) * 100, p90=float(np.percentile(x, 90)) * 100) if len(x) else None  # noqa: E731
    res, per_win, fh = {}, [], []
    for kind, (name, _) in enumerate(sources):
        idx = np.flatnonzero(kinds == kind)
        cmd_err, gt_err, match, recall_n = [], [], [], 0
        tf_hits, tf_n = dict.fromkeys(RADII, 0), 0
        radii = (0.05, 0.10, 0.15)
        recall_hit = dict.fromkeys(radii, 0)
        for i in idx:
            prog, g, t0, _ = spec[i]
            al, c = alive[:, i], rec["contact"][:, i]
            th, tx, ty = anchors[i]
            match.append(((c == rec["cmd"][:, i]) | (c & rec["cmd_tol"][:, i]))[al].mean())
            rows = gt_rows(g)
            world = (rot2(th) @ rows[:, 3:5].T).T + np.array([tx, ty])
            t_alive = t0 + al.sum() * dt
            landings = []
            for f in (0, 1):
                for s in np.flatnonzero(c[1:, f] & ~c[:-1, f] & al[1:]) + 1:
                    p, t = rec["foot"][s, i, f], t0 + s * dt
                    landings.append((f, t, p))
                    cmd_err.append(np.linalg.norm(p - rec["tgt"][s, i, f, :2]))
                    r = np.flatnonzero((rows[:, 0] == f) & (rows[:, 1] <= t) & (rows[:, 2] >= t))
                    if not len(r):
                        r = np.flatnonzero((rows[:, 0] == f) & (rows[:, 1] > t))[:1]
                    if len(r):
                        gt_err.append(np.linalg.norm(p - world[r[0]]))
            h, m = timefree_recall(rows, world, landings, t0, t0 + a.window)
            if a.footholds_out:
                fj, fm = timefree_matches(rows, world, landings, t0, t0 + a.window)
                fh.append(dict(win=np.full(len(fj), i), kind=np.full(len(fj), kind), gsess=np.full(len(fj), g),
                               row=fj, **{f"m{int(r * 100)}": fm[r] for r in RADII}))
            tf_n += m
            for r_ in RADII:
                tf_hits[r_] += h[r_]
            # GT-step recall: human footholds starting inside the alive part of the window (initial stance excluded)
            for j in np.flatnonzero((rows[:, 1] > t0 + 0.05) & (rows[:, 1] < t_alive)):
                f = int(rows[j, 0])
                recall_n += 1
                d = min((np.linalg.norm(p - world[j]) for ff, t, p in landings
                         if ff == f and rows[j, 1] - 0.5 <= t <= rows[j, 2] + 0.5), default=np.inf)
                for r_ in radii:
                    recall_hit[r_] += d < r_
            per_win.append(dict(source=name, key=str(bank["sess_key"][g]), t0=t0, fell=bool(fell[i]),
                                alive_s=float(al.sum() * dt), contact_match=float(match[-1]), gt_steps=m,
                                tf_recall={int(r_ * 100): h[r_] / max(m, 1) for r_ in RADII}))
        res[name] = dict(windows=len(idx), fall_rate=float(fell[idx].mean()),
                         alive_s_mean=float(alive[:, idx].sum(0).mean() * dt),
                         gt_step_recall=recall_hit[0.15] / max(recall_n, 1), gt_steps=recall_n,
                         gt_step_recall_by_radius_cm={int(r_ * 100): recall_hit[r_] / max(recall_n, 1) for r_ in radii},
                         gt_step_recall_timefree={int(r_ * 100): tf_hits[r_] / max(tf_n, 1) for r_ in RADII},
                         touchdown_vs_gt_cm=q(np.array(gt_err)), touchdown_vs_command_cm=q(np.array(cmd_err)),
                         contact_match_command=float(np.mean(match)))
    res["meta"] = dict(policy=a.policy, split=a.split, window_s=a.window, sessions=len(scale), windows=len(wins),
                       windows_dropped_for_coverage=dropped, arm_scale=a.arm_scale, sources=[s for s, _ in sources],
                       stones_diameter=a.stones, config=a.config)
    (out / "summary.json").write_text(json.dumps(res, indent=1) + "\n")
    (out / "windows.json").write_text(json.dumps(per_win) + "\n")
    if a.footholds_out:   # rows index the GT session's bank rows (sess_off[gsess] + row)
        np.savez_compressed(out / "footholds.npz", sources=np.array([s_ for s_, _ in sources]),
                            **{k: np.concatenate([x[k] for x in fh]) for k in fh[0]})
    if a.dump:
        np.savez_compressed(out / "rollout.npz", qpos=rec["qpos"], contact=rec["contact"], foot=rec["foot"], done=rec["done"], absorbing=rec["absorbing"], foot_z=rec["foot_z"], qpos_nan=rec["qpos_nan"], obs_nan=rec["obs_nan"],
                            alive=alive, anchors=anchors, stones=np.asarray(stones_w), dt=dt, sources=np.array([s for s, _ in sources]),
                            spec=np.array([(s, g, t0, k) for s, g, t0, k in spec], np.float64),
                            keys=np.array([str(bank["sess_key"][g]) for _, g, _, _ in spec]))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
