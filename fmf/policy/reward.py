"""FootstepProgramReward: foothold tracking + contact-schedule matching + locomotion regularization (G1)."""
from typing import Any, Dict

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from flax import struct
from jax.scipy.spatial.transform import Rotation as jnp_R

from loco_mujoco.core.reward.base import Reward
from loco_mujoco.core.utils import mj_jntname2qposid, mj_jntname2qvelid
from loco_mujoco.core.utils.math import quat_scalarfirst2scalarlast

COMPONENTS = ("survival", "track/stance_pos", "track/stance_yaw", "track/touchdown", "track/contact_match",
              "track/swing_clearance", "track/upper_posture", "track/pelvis_pos", "track/pelvis_yaw",
              "track/swing_target", "pen/stuck_foot", "pen/fall", "pen/action_bound", "pen/upper_dev",
              "pen/base_height", "pen/orientation", "pen/torque",
              "pen/energy", "pen/z_vel", "pen/roll_pitch_vel", "pen/joint_vel", "pen/joint_acc", "pen/action_rate",
              "pen/action_acc", "pen/waist_vel", "pen/extra_step",
              "pen/joint_limit", "pen/feet_slip", "pen/feet_roll", "diag/touchdown_err_m")


@struct.dataclass
class FootstepProgramRewardState:
    prev_contact: jax.Array
    rewarded_id: jax.Array    # (2,) foothold id that already paid its touchdown reward, per foot
    last_qvel: jax.Array
    last_action: jax.Array
    last_last_action: jax.Array
    air_steps: jax.Array      # (2,) control steps each foot has been airborne (debounces extra-step events)
    reward_components: Dict[str, Any]


class FootstepProgramReward(Reward):

    def __init__(self, env: Any, goal_name: str = "FootstepProgramGoal", **kw):
        super().__init__(env, **kw)
        model = env._model
        self._goal_name = goal_name
        root = self._info_props["root_free_joint_xml_name"]
        self._root_qpos = np.array(mj_jntname2qposid(root, model))
        self._root_qvel = np.array(mj_jntname2qvelid(root, model))
        mask = np.ones(model.nv, bool)
        mask[self._root_qvel] = False
        self._joint_qvel = np.flatnonzero(mask)
        self._feet_names = self._info_props["foot_geom_names"]
        self._geom_ids = None   # resolved on first use: terrains (stepping stones) add geoms after the reward is built
        self._contact_eps = float(kw.get("contact_eps", 0.0))   # box-box resting contacts hover around dist 0
        self._sites = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, n) for n in ("left_foot", "right_foot")]
        self._foot_vel = [np.arange(model.sensor_adr[model.sensor(n).id], model.sensor_adr[model.sensor(n).id] + 3)
                          for n in ("left_foot_global_linvel", "right_foot_global_linvel")]
        lim = np.array(model.jnt_limited, bool)
        self._lim_qpos = model.jnt_qposadr[np.flatnonzero(lim)]
        rng = model.jnt_range[lim]
        scale = 0.5 * (1 - kw.get("joint_position_limit_scale", 0.98)) * (rng[:, 1] - rng[:, 0])
        self._lim_lo, self._lim_hi = rng[:, 0] + scale, rng[:, 1] - scale
        upper = kw.get("upper_body_joints", [])
        self._upper_qpos = np.concatenate([mj_jntname2qposid(n, model) for n in upper]) if upper else np.zeros(0, int)
        waist = [n for n in upper if n.startswith("waist")]
        self._waist_qvel = np.concatenate([mj_jntname2qvelid(n, model) for n in waist]) if waist else np.zeros(0, int)
        self._nominal = np.asarray(env._init_state_handler.qpos_init)
        self._root_off = jnp.array(kw.get("root_foot_offset", [-0.026, 0.0]), jnp.float32)
        g = lambda k, d=0.0: float(kw.get(k, d))  # noqa: E731
        self.w = dict(
            survival=g("survival", 0.25), stance_pos=g("stance_pos_w", 4.0), stance_yaw=g("stance_yaw_w", 2.0),
            sharp_pos=g("sharp_pos", 100.0), sharp_yaw=g("sharp_yaw", 10.0), touchdown=g("touchdown_w", 1.0),
            td_sharp=g("touchdown_sharp", 100.0), contact=g("contact_w", 2.0), clearance=g("clearance_w", 1.0),
            clear_h=g("clearance_height", 0.08), foot_rest_z=g("foot_rest_z", 0.025),
            upper=g("upper_posture_w", 2.0), upper_exp=g("upper_posture_exp", 4.0),
            pelvis_pos=g("pelvis_pos_w", 4.0), pelvis_sharp=g("pelvis_sharp", 10.0),
            pelvis_yaw=g("pelvis_yaw_w", 1.0), pelvis_yaw_sharp=g("pelvis_yaw_sharp", 2.0),
            swing_target=g("swing_target_w", 2.0), swing_sharp=g("swing_sharp", 10.0),
            stuck=g("stuck_foot_coeff", -2.0), penalty_floor=g("penalty_floor", -50.0),
            fall=g("fall_penalty", 0.0),
            # raw policy outputs drift far past the +-1 clip (no gradient beyond it): arm outputs reached |a| ~ 20
            action_bound=g("action_bound_coeff", 0.0), upper_dev=g("upper_dev_coeff", 0.0),
            base_height_target=g("base_height_target", 0.78), base_height=g("base_height_coeff", -5.0),
            orientation=g("orientation_coeff", -2.0), torque=g("joint_torque_coeff", -1e-5),
            energy=g("energy_coeff", -1e-4), z_vel=g("z_vel_coeff", 0.0), rp_vel=g("roll_pitch_vel_coeff", -0.1),
            joint_vel=g("joint_vel_coeff", -1e-4), joint_acc=g("joint_acc_coeff", -1e-7),
            action_rate=g("action_rate_coeff", -0.25), joint_limit=g("joint_position_limit_coeff", -5.0),
            action_acc=g("action_acc_coeff", 0.0), waist_vel=g("waist_vel_coeff", 0.0),
            slip=g("feet_slip_coeff", -0.1), feet_roll=g("feet_roll_coeff", -0.5),
            extra_step=g("extra_step_coeff", 0.0), min_air=g("extra_step_min_air", 3))

    def init_state(self, env, key, model, data, backend):
        return FootstepProgramRewardState(prev_contact=jnp.ones(2, bool), rewarded_id=jnp.full(2, -1, jnp.int32),
                                          last_qvel=data.qvel,
                                          last_action=jnp.zeros(env.info.action_space.shape[0]),
                                          last_last_action=jnp.zeros(env.info.action_space.shape[0]),
                                          air_steps=jnp.zeros(2, jnp.int32),
                                          reward_components={k: 0.0 for k in COMPONENTS})

    def reset(self, env, model, data, carry, backend):
        # the goal is reset first: the initial stance footholds must not pay a touchdown reward
        rs = self.init_state(env, None, model, data, backend)
        gs = getattr(carry.observation_states, self._goal_name)
        return data, carry.replace(reward_state=rs.replace(rewarded_id=gs.foothold_id))

    def _resolve_geoms(self, model):
        if self._geom_ids is None or self._geom_ids[0] != model.ngeom:
            gid = lambda n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n)  # noqa: E731
            feet = [[gid(n) for n in self._feet_names if side in n] for side in ("left", "right")]
            ground = [gid("floor")] + [i for i in range(model.ngeom) if model.geom(i).name.startswith("pillar_")]
            self._geom_ids = (model.ngeom, feet, np.array([g for g in ground if g >= 0]))
        return self._geom_ids[1], self._geom_ids[2]

    def _contacts(self, env, data, backend):
        """Per foot: any foot geom touching the floor or a stone."""
        feet, ground = self._resolve_geoms(env._model)
        g1, g2 = data.contact.geom[:, 0], data.contact.geom[:, 1]
        pen = data.contact.dist < self._contact_eps
        on_ground = jnp.isin(g1, ground) | jnp.isin(g2, ground)
        out = []
        for ids in feet:
            ids = jnp.array(ids)
            out.append(jnp.any(pen & on_ground & (jnp.isin(g1, ids) | jnp.isin(g2, ids))))
        return jnp.stack(out)

    def __call__(self, state, action, next_state, absorbing, info, env, model, data, carry, backend):
        rs = carry.reward_state
        gs = getattr(carry.observation_states, self._goal_name)
        w, dt = self.w, env.dt
        q = data.qpos[self._root_qpos]
        rot = jnp_R.from_quat(quat_scalarfirst2scalarlast(q[3:7]))
        vel = data.qvel[self._root_qvel]
        lin_local, ang_local = rot.inv().apply(vel[:3]), rot.inv().apply(vel[3:])
        contact = self._contacts(env, data, backend)

        # foothold tracking
        foot_xy = jnp.stack([data.site_xpos[s][:2] for s in self._sites])
        foot_z = jnp.stack([data.site_xpos[s][2] for s in self._sites])
        foot_eul = jnp.stack([jnp_R.from_matrix(data.site_xmat[s].reshape(3, 3)).as_euler("xyz") for s in self._sites])
        pos_err2 = jnp.sum(jnp.square(foot_xy - gs.tgt[:, :2]), 1)
        yaw_err = (foot_eul[:, 2] - gs.tgt[:, 2] + jnp.pi) % (2 * jnp.pi) - jnp.pi
        planted = (gs.cmd_contact & contact).astype(jnp.float32)
        stance_pos = jnp.sum(planted * jnp.exp(-w["sharp_pos"] * pos_err2)) / 2
        stance_yaw = jnp.sum(planted * jnp.exp(-w["sharp_yaw"] * jnp.square(yaw_err))) / 2
        # one touchdown reward per commanded foothold: landing inside the commanded contact window, new foothold id
        new_td = contact & ~rs.prev_contact & gs.cmd_contact_tol & (gs.foothold_id != rs.rewarded_id)
        rewarded_id = jnp.where(new_td, gs.foothold_id, rs.rewarded_id)
        touchdown_evt = new_td.astype(jnp.float32)
        touchdown = jnp.sum(touchdown_evt * jnp.exp(-w["td_sharp"] * pos_err2))
        td_err = jnp.sum(touchdown_evt * jnp.sqrt(pos_err2)) / jnp.maximum(jnp.sum(touchdown_evt), 1.0)

        # contact schedule (tolerant): match if robot contact equals the command now or within +-tol
        match = (contact == gs.cmd_contact) | (contact & gs.cmd_contact_tol)
        contact_match = jnp.mean(match.astype(jnp.float32))
        swing = (~gs.cmd_contact & ~contact).astype(jnp.float32)
        clearance = jnp.sum(swing * jnp.clip(foot_z - w["foot_rest_z"], 0.0, w["clear_h"]) / w["clear_h"]) / 2

        upper = jnp.exp(-w["upper_exp"] * jnp.sum(jnp.square(data.qpos[self._upper_qpos] - self._nominal[self._upper_qpos])))

        # body follows the program: pelvis (foot-midpoint frame) toward the midpoint of the current/next footholds
        yaw_r = rot.as_euler("xyz")[2]
        c, s = jnp.cos(yaw_r), jnp.sin(yaw_r)
        mid_r = q[:2] + jnp.array([c * self._root_off[0] - s * self._root_off[1],
                                   s * self._root_off[0] + c * self._root_off[1]])
        mid_t = gs.tgt[:, :2].mean(0)
        yaw_t = jnp.arctan2(jnp.sin(gs.tgt[:, 2]).sum(), jnp.cos(gs.tgt[:, 2]).sum())
        pelvis_pos = jnp.exp(-w["pelvis_sharp"] * jnp.sum(jnp.square(mid_r - mid_t)))
        pelvis_yaw = jnp.exp(-w["pelvis_yaw_sharp"] * jnp.square((yaw_r - yaw_t + jnp.pi) % (2 * jnp.pi) - jnp.pi))
        # swing foot toward its next foothold; foot left on the ground when it should be swinging
        cmd_swing = ~gs.cmd_contact_tol
        swing_target = jnp.sum(cmd_swing * jnp.exp(-w["swing_sharp"] * pos_err2)) / 2
        stuck = jnp.sum((cmd_swing & contact).astype(jnp.float32))

        # regularization
        grav = rot.inv().apply(jnp.array([0.0, 0.0, -1.0]))
        qf = data.qfrc_actuator[self._joint_qvel]
        jv = data.qvel[self._joint_qvel]
        lim_q = data.qpos[self._lim_qpos]
        slip = jnp.sum(jnp.stack([jnp.sum(jnp.square(data.sensordata[a])) for a in self._foot_vel]) * contact)
        comp = {
            "survival": w["survival"],
            "track/stance_pos": w["stance_pos"] * stance_pos,
            "track/stance_yaw": w["stance_yaw"] * stance_yaw,
            "track/contact_match": w["contact"] * contact_match,
            "track/swing_clearance": w["clearance"] * clearance,
            "track/upper_posture": w["upper"] * upper,
            "track/pelvis_pos": w["pelvis_pos"] * pelvis_pos,
            "track/pelvis_yaw": w["pelvis_yaw"] * pelvis_yaw,
            "track/swing_target": w["swing_target"] * swing_target,
            "pen/stuck_foot": w["stuck"] * stuck,
            "pen/action_bound": w["action_bound"] * jnp.sum(jnp.square(jnp.clip(jnp.abs(action) - 1.0, 0.0, 10.0))),
            "pen/upper_dev": w["upper_dev"] * jnp.sum(jnp.square(data.qpos[self._upper_qpos] - self._nominal[self._upper_qpos])),
            "pen/base_height": w["base_height"] * jnp.square(q[2] - w["base_height_target"]),
            "pen/orientation": w["orientation"] * jnp.sum(jnp.square(grav[:2])),
            "pen/torque": w["torque"] * jnp.sum(jnp.square(qf)),
            "pen/energy": w["energy"] * jnp.sum(jnp.clip(jv * qf, 0.0)),
            "pen/z_vel": w["z_vel"] * jnp.square(lin_local[2]),
            "pen/roll_pitch_vel": w["rp_vel"] * jnp.sum(jnp.square(ang_local[:2])),
            "pen/joint_vel": w["joint_vel"] * jnp.sum(jnp.square(jv)),
            "pen/joint_acc": w["joint_acc"] * jnp.sum(jnp.square((jv - rs.last_qvel[self._joint_qvel]) / dt)),
            "pen/action_rate": w["action_rate"] * jnp.sum(jnp.square(action - rs.last_action)),
            "pen/action_acc": w["action_acc"] * jnp.sum(jnp.square(action - 2 * rs.last_action + rs.last_last_action)),
            "pen/waist_vel": w["waist_vel"] * jnp.sum(jnp.square(data.qvel[self._waist_qvel])),
            "pen/joint_limit": w["joint_limit"] * jnp.sum((lim_q < self._lim_lo) | (lim_q > self._lim_hi)),
            "pen/feet_slip": w["slip"] * slip,
            "pen/feet_roll": w["feet_roll"] * jnp.sum(jnp.square(foot_eul[:, 0])),
        }
        # bound the summed penalties so a pathological state cannot dominate the return
        pen_keys = [k for k in comp if k.startswith("pen/")]
        pen_sum = sum(comp[k] for k in pen_keys)
        pen_scale = jnp.where(pen_sum < w["penalty_floor"], w["penalty_floor"] / jnp.minimum(pen_sum, -1e-6), 1.0)
        for k in pen_keys:
            comp[k] = comp[k] * pen_scale
        comp = {k: v * dt for k, v in comp.items()}
        comp["track/touchdown"] = w["touchdown"] * touchdown          # event reward, not scaled by dt
        comp["pen/fall"] = w["fall"] * jnp.asarray(absorbing, jnp.float32)   # one-off on termination
        # touchdowns that do not land a new commanded foothold (re-steps, shuffles, taps), event penalty
        landed = contact & ~rs.prev_contact & (rs.air_steps >= w["min_air"])   # airborne >= min_air steps first
        comp["pen/extra_step"] = w["extra_step"] * jnp.sum((landed & ~new_td).astype(jnp.float32))
        total = jnp.nan_to_num(sum(comp.values()), nan=0.0, posinf=0.0, neginf=w["penalty_floor"] * dt)
        comp["diag/touchdown_err_m"] = td_err                          # logged only
        rs = rs.replace(prev_contact=contact, rewarded_id=rewarded_id, last_qvel=data.qvel, last_action=action,
                        last_last_action=rs.last_action, air_steps=jnp.where(contact, 0, rs.air_steps + 1),
                        reward_components=comp)
        return total, carry.replace(reward_state=rs)
