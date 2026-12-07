"""Quick functional check (CPU by default): build the env, reset/step a few envs with zero actions, print the goal
observation, commanded contacts and reward components. python check_env.py [n_envs] [n_steps]"""
import os
import sys
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from train import register  # noqa: E402


def main():
    n_envs = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    n_steps = int(sys.argv[2]) if len(sys.argv) > 2 else 50
    from loco_mujoco import TaskFactory
    register()
    here = Path(__file__).resolve().parent
    c = OmegaConf.load(here / "lineage" / "stage1i.yaml")
    c.experiment.env_params.goal_params.bank_path = str(here / "data" / "bank_v1.npz")
    c.experiment.num_envs = n_envs
    c = OmegaConf.to_container(c, resolve=True)
    env = TaskFactory.get_factory_cls(c["experiment"]["task_factory"]["name"]).make(**c["experiment"]["env_params"])
    goal = env._goal
    print("obs dim", env.info.observation_space.shape, "action dim", env.info.action_space.shape, "goal dim", goal.dim)
    reset = jax.jit(jax.vmap(env.mjx_reset))
    step = jax.jit(jax.vmap(env.mjx_step))
    st = reset(jax.random.split(jax.random.PRNGKey(0), n_envs))
    gs = st.additional_carry.observation_states.FootstepProgramGoal
    print("kind", np.asarray(gs.kind), "t0", np.round(np.asarray(gs.t), 2))
    print("goal obs env0:", np.round(np.asarray(st.observation[0, goal.obs_ind]), 3))
    act = jnp.zeros((n_envs,) + env.info.action_space.shape)
    rews, comps = [], []
    for i in range(n_steps):
        st = step(st, act)
        rews.append(np.asarray(st.reward))
        comps.append({k: np.asarray(v) for k, v in st.additional_carry.reward_state.reward_components.items()})
    gs = st.additional_carry.observation_states.FootstepProgramGoal
    print("after", n_steps, "steps: t", np.round(np.asarray(gs.t), 2), "done", np.asarray(st.done))
    print("cmd_contact", np.asarray(gs.cmd_contact).astype(int).tolist())
    print("tgt env0", np.round(np.asarray(gs.tgt[0]), 3), "pelvis", np.round(np.asarray(st.data.qpos[0, :3]), 3))
    r = np.array(rews)
    print("reward mean/step", r.mean().round(4), "finite", np.isfinite(r).all())
    for k in comps[0]:
        v = np.array([c[k] for c in comps])
        print(f"  {k:24s} mean {v.mean(): .5f}  min {v.min(): .5f}  max {v.max(): .5f}")


if __name__ == "__main__":
    main()
