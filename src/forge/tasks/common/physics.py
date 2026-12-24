"""Shared Newton physics settings for FORGE assembly tasks."""

from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg


def create_assembly_physics_cfg() -> NewtonCfg:
    """Create the contact settings tested in inspect_scene.py."""

    physics = NewtonCfg(
        solver_cfg=MJWarpSolverCfg(
            use_mujoco_contacts=False,
            solver="newton",
            integrator="implicitfast",
            cone="elliptic",
            impratio=10.0,
        ),
        num_substeps=8,
        collision_decimation=1,
    )

    physics.default_shape_cfg.ke = 160000.0
    physics.default_shape_cfg.kd = 800.0

    return physics
