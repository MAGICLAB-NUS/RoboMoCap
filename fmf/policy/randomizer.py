"""Domain randomizer with joint armature randomized relative to each joint's model value.

loco-mujoco's CustomRandomizer samples one absolute armature range (e.g. 0.007-0.013) for every joint. On the G1 the
legs/waist have 0.0102 but the arms 0.0036-0.0043, so training saw 2-3x heavier arm joints than the robot has (an arm
D gain stable in training was unstable with the real armature). Here `joint_armature_range` is a multiplier range
(e.g. [0.8, 1.2]) applied to the model's own armature per joint.
"""
import jax
import numpy as np

from loco_mujoco.core.domain_randomizer.custom import CustomRandomizer


class RelativeArmatureRandomizer(CustomRandomizer):

    def __init__(self, env, **kwargs):
        super().__init__(env, **kwargs)
        self._armature_ref = np.array(env._model.dof_armature[6:], np.float32)   # exclude the free joint

    def _sample_joint_armature(self, model, carry, backend):
        if not self.rand_conf["randomize_joint_armature"]:
            return model.dof_armature[6:], carry
        lo, hi = self.rand_conf["joint_armature_range"]
        n = self._armature_ref.shape[0]
        if backend is np:
            u = np.random.uniform(size=(n,))
        else:
            key, k = jax.random.split(carry.key)
            u = jax.random.uniform(k, shape=(n,))
            carry = carry.replace(key=key)
        return self._armature_ref * (lo + (hi - lo) * u), carry
