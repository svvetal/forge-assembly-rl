"""Colors of the parts, chosen to stand out from the white robot and floor.

Isaac Lab ignores ``visual_material`` when it runs without Isaac Sim, so these spawn
functions change the color stored in the part itself. The physics stays the same.
"""

from isaaclab.sim.spawners.from_files import spawn_from_usd

# Linear RGB, so the numbers look darker than the colors on the screen.
ORANGE = (0.89, 0.13, 0.01)
DARK_BLUE = (0.01, 0.04, 0.17)
TEAL = (0.0, 0.26, 0.23)


def _spawn_painted(color, prim_path, cfg, *args, **kwargs):
    """Load a USD part and paint it in one color."""

    from pxr import Gf, Usd, UsdGeom

    part = spawn_from_usd(prim_path, cfg, *args, **kwargs)
    value = Gf.Vec3f(*color)

    for prim in Usd.PrimRange(part):
        # Color of the material, if the part has one.
        for name in ("inputs:diffuseColor", "inputs:diffuse_color_constant"):
            if prim.GetTypeName() == "Shader" and prim.HasAttribute(name):
                prim.GetAttribute(name).Set(value)

        # Color of the surface itself, used when there is no material.
        if prim.IsA(UsdGeom.Mesh):
            UsdGeom.Mesh(prim).CreateDisplayColorPrimvar("constant").Set([value])

    return part


def painted(color):
    """Spawn function that paints a part in this color (linear RGB)."""

    def spawn_painted(prim_path, cfg, *args, **kwargs):
        return _spawn_painted(color, prim_path, cfg, *args, **kwargs)

    return spawn_painted


def spawn_held(prim_path, cfg, *args, **kwargs):
    """Part in the gripper: orange."""

    return _spawn_painted(ORANGE, prim_path, cfg, *args, **kwargs)


def spawn_fixed(prim_path, cfg, *args, **kwargs):
    """Part that it goes into or onto: dark blue."""

    return _spawn_painted(DARK_BLUE, prim_path, cfg, *args, **kwargs)


def spawn_placed(prim_path, cfg, *args, **kwargs):
    """Parts that are already in place: teal."""

    return _spawn_painted(TEAL, prim_path, cfg, *args, **kwargs)
