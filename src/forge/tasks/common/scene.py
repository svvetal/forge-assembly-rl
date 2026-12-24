"""Shared FORGE assembly scene configuration."""

import isaaclab.sim as sim_utils

from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass

from .robot import create_franka_cfg

# ---------------------------------------------------------------------
# Shared assembly workspace
# ---------------------------------------------------------------------

NOMINAL_TARGET_POS = (0.60, 0.0, 0.028)


# ---------------------------------------------------------------------
# Shared scene configuration
# ---------------------------------------------------------------------


@configclass
class ForgeBaseSceneCfg(InteractiveSceneCfg):
    """Common scene for FORGE manipulation tasks."""

    # Flat assembly surface at z = 0.
    ground = AssetBaseCfg(
        prim_path="/World/Ground",
        spawn=sim_utils.GroundPlaneCfg(),
    )

    # Scene lighting.
    dome_light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(
            intensity=2000.0,
            color=(0.75, 0.75, 0.75),
        ),
    )

    # Franka Panda.
    robot: ArticulationCfg = create_franka_cfg(
        physics_variant="mujoco",
        prim_path="{ENV_REGEX_NS}/Robot",
    )
