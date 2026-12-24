"""Shared Franka Panda configuration for FORGE assembly tasks."""

from isaaclab.assets import ArticulationCfg
from isaaclab.sim.spawners.from_files import spawn_from_usd
from isaaclab.sim.utils import get_current_stage
from isaaclab.utils import clone

from isaaclab_assets.robots.franka import FRANKA_PANDA_CFG


# ---------------------------------------------------------------------
# Initial robot configuration
# ---------------------------------------------------------------------

FRANKA_INITIAL_JOINT_POS = {
    "panda_joint1": 0.00871,
    "panda_joint2": -0.10368,
    "panda_joint3": -0.00794,
    "panda_joint4": -1.49139,
    "panda_joint5": -0.00083,
    "panda_joint6": 1.38774,
    "panda_joint7": 0.0,
    "panda_finger_joint.*": 0.04,
}


# ---------------------------------------------------------------------
# Robot without the marker between its fingers
# ---------------------------------------------------------------------


def spawn_franka(prim_path, cfg, *args, **kwargs):
    """Spawn the robot and hide the small sphere that marks the grasp point.

    The sphere belongs to the Franka model. Only its look changes, not the physics.
    """

    robot = spawn_from_usd(prim_path, cfg, *args, **kwargs)

    for prim in get_current_stage().Traverse():
        if prim.GetName() == "gripper" and prim.GetTypeName() == "Sphere":
            prim.SetActive(False)

    return robot


# ---------------------------------------------------------------------
# Shared Franka Panda configuration
# ---------------------------------------------------------------------

def create_franka_cfg(
    *,
    physics_variant: str = "mujoco",
    prim_path: str = "{ENV_REGEX_NS}/Robot",
) -> ArticulationCfg:
    """Create an independent Franka Panda configuration.

    Args:
        physics_variant: USD physics variant for the selected backend.
        prim_path: Robot path inside each simulated environment.

    Returns:
        Franka Panda articulation configuration.
    """

    if physics_variant not in {"mujoco", "physx"}:
        raise ValueError(
            f"Unsupported Franka physics variant: {physics_variant}"
        )

    # Create an independent copy of the Isaac Lab configuration.
    robot = clone(FRANKA_PANDA_CFG)

    # Robot location in the simulation scene.
    robot.prim_path = prim_path

    # Hide the marker between the fingers.
    robot.spawn.func = spawn_franka

    # Select physics and collision geometry variants.
    robot.spawn.variants = {
        "Physics": physics_variant,
        "Colliders": "primitives",
    }

    # Initial base position in metres.
    robot.init_state.pos = (0.0, 0.0, 0.0)

    # Identity quaternion in XYZW convention.
    robot.init_state.rot = (0.0, 0.0, 0.0, 1.0)

    # Initial arm and gripper joint positions.
    robot.init_state.joint_pos = FRANKA_INITIAL_JOINT_POS.copy()

    # Initialize all joint velocities to zero.
    robot.init_state.joint_vel = {".*": 0.0}

    # Retain the original actuator settings for robot inspection.
    # Torque-control settings will be introduced with the controller.

    return robot