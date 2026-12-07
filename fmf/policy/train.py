"""Train the G1 FMF footstep policy (MJX PPO, loco-mujoco infrastructure), in checkpointed chunks.

  python train.py hydra.run.dir=<run>                                   # full config
  python train.py experiment.num_envs=1024 experiment.total_timesteps=5e6 experiment.chunk_timesteps=5e6   # smoke
Each chunk of experiment.chunk_timesteps resumes from the previous agent state and saves <run>/ckpt_XXX/.
If a chunk's final mean episode length drops below collapse_ratio x the best so far, training rolls back to the
best checkpoint (at most max_rollbacks times). W&B: WANDB_MODE=offline if not logged in.
"""
import json
import os
import sys
import time
import traceback
from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parent))


def register():
    from goal import FootstepProgramGoal, StonesProgramGoal
    from randomizer import RelativeArmatureRandomizer
    from reward import FootstepProgramReward
    FootstepProgramGoal.register()
    StonesProgramGoal.register()
    FootstepProgramReward.register()
    from stones import SquareStonesTerrain
    for cls in (RelativeArmatureRandomizer, SquareStonesTerrain):
        try:
            cls.register()
        except ValueError:   # already registered in this process
            pass


class OffsetRun:
    """W&B run proxy that offsets steps so chunks log on one continuous axis."""

    def __init__(self, run, offset):
        self.run, self.offset = run, offset

    def log(self, data, step=None, **kw):
        self.run.log(data, step=None if step is None else int(step) + self.offset, **kw)


@hydra.main(version_base=None, config_path="./", config_name="conf_g1_footsteps")
def main(config: DictConfig):
    try:
        os.environ.setdefault("XLA_FLAGS", "--xla_gpu_triton_gemm_any=True --xla_gpu_autotune_level=1")
        os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
        import jax
        import numpy as np
        import wandb
        from loco_mujoco import TaskFactory
        from loco_mujoco.algorithms import PPOJax

        register()
        out_dir = Path(hydra.core.hydra_config.HydraConfig.get().runtime.output_dir)
        x = config.experiment
        total, chunk = float(x.total_timesteps), float(x.get("chunk_timesteps", x.total_timesteps))
        collapse_ratio, max_rollbacks = float(x.get("collapse_ratio", 0.5)), int(x.get("max_rollbacks", 3))
        run = wandb.init(project=config.wandb.project, name=time.strftime("%Y%m%d-%H%M%S"),
                         config=OmegaConf.to_container(config, resolve=True), dir=str(out_dir))
        factory = TaskFactory.get_factory_cls(x.task_factory.name)
        env = factory.make(**x.env_params, **x.task_factory.params)
        if x.get("arm_action_scale") is not None:
            # hold the arms at the nominal pose: FMF gives no arm targets and drifting arm outputs destabilised
            # training; the PD controller multiplies actions by this per-joint scale (15 leg + waist, then arms)
            scale = np.ones(env.info.action_space.shape[0], np.float32)
            scale[int(x.get("std_legs_dims", 15)):] = float(x.arm_action_scale)
            env._control_func._action_scale = scale
            print("action scale:", scale.tolist(), flush=True)
        x.total_timesteps = chunk
        agent_conf = PPOJax.init_agent_conf(env, config)
        agent_state = None
        if x.get("resume_from_path"):
            _, agent_state = PPOJax.load_agent(x.resume_from_path)
            if x.get("std_max_legs") is not None:   # cap exploration noise grown by the entropy bonus
                import jax.numpy as jnp
                ts = agent_state.train_state
                ls = jnp.asarray(ts.params["log_std"])
                n_legs = int(x.get("std_legs_dims", 15))   # 12 leg + 3 waist actions, arms after
                cap = jnp.concatenate([jnp.full(n_legs, jnp.log(float(x.std_max_legs))),
                                       jnp.full(ls.shape[0] - n_legs, jnp.log(float(x.std_max_arms)))])
                if x.get("std_max_waist") is not None:   # actions 12-14 are the waist (yaw, roll, pitch)
                    cap = cap.at[12:15].set(jnp.log(float(x.std_max_waist)))
                params = dict(ts.params)
                params["log_std"] = jnp.minimum(ls, cap)
                agent_state = agent_state.replace(train_state=ts.replace(params=type(ts.params)(params)))
                print("capped log_std:", np.round(np.exp(np.asarray(params["log_std"])), 3).tolist(), flush=True)
        done_steps, k, best, rollbacks, log = 0.0, 0, None, 0, []
        while done_steps < total:
            t0 = time.time()
            train_fn = jax.jit(PPOJax.build_train_fn(env, agent_conf, agent_state=agent_state, mh=None,
                                                     wandb_run=OffsetRun(run, int(done_steps))))
            out = train_fn(jax.random.PRNGKey(1000 + k))
            jax.block_until_ready(out["agent_state"])
            m = out["training_metrics"]
            lens = np.asarray(m.mean_episode_length)
            rets = np.asarray(m.mean_episode_return)
            tail = max(1, len(lens) // 10)
            end_len, end_ret = float(np.nanmean(lens[-tail:])), float(np.nanmean(rets[-tail:]))
            ckpt = out_dir / f"ckpt_{k:03d}"
            ckpt.mkdir(exist_ok=True)
            path = str(PPOJax.save_agent(str(ckpt), agent_conf, out["agent_state"]))
            done_steps += chunk
            entry = dict(chunk=k, steps=done_steps, end_len=end_len, end_ret=end_ret, path=path,
                         wall_s=round(time.time() - t0, 1))
            collapsed = best is not None and end_len < collapse_ratio * best["end_len"]
            if collapsed and rollbacks < max_rollbacks:
                rollbacks += 1
                entry["rollback_to"] = best["path"]
                _, agent_state = PPOJax.load_agent(best["path"])
            else:
                agent_state = out["agent_state"]
                if best is None or end_len >= best["end_len"] * 0.98 or end_ret > best["end_ret"]:
                    best = entry
            log.append(entry)
            (out_dir / "chunks.json").write_text(json.dumps(dict(chunks=log, best=best), indent=1) + "\n")
            print(json.dumps(entry), flush=True)
            k += 1
        run.config.update({"best_checkpoint": best["path"] if best else None})
        if os.getenv("RECORD_POLICY", "true") == "true":
            PPOJax.play_policy(env, agent_conf, agent_state, deterministic=True, n_steps=1000, n_envs=1,
                               record=True, train_state_seed=0)
            run.log({"Agent Video": wandb.Video(env.video_file_path)})
        wandb.finish()
    except Exception:
        traceback.print_exc(file=sys.stderr)
        raise


if __name__ == "__main__":
    main()
