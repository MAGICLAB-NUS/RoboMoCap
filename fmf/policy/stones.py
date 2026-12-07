"""Square stepping stones: AdaPillarsTerrain with box pillars (MJX has no cylinder-box collision, G1 feet are boxes).

Pillar state is set externally (evaluate.py --stones): sizes = (d/2, d/2, h/2), tops at z = 0, no floor.
Termination (HeightBasedTerminalStateHandler) treats it as adaptive terrain: falling into a gap ends the episode.
"""
import mujoco

from loco_mujoco.core.terrain import AdaPillarsTerrain


class SquareStonesTerrain(AdaPillarsTerrain):

    def modify_spec(self, spec):
        spec = super().modify_spec(spec)
        for g in spec.geoms:
            if g.name.startswith("pillar_"):
                g.type = mujoco.mjtGeom.mjGEOM_BOX
                g.size = [self.diameter / 2, self.diameter / 2, self.pillar_height / 2]   # = runtime size (MJX)
                g.rgba = [0.55, 0.55, 0.6, 1.0]
        return spec
