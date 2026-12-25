"""Make the planetary gearbox parts that Isaac Lab does not have: ring, base and central gear.

All use the frame of NVIDIA's gear plate: the plate surface and the bottom of all gears
are at z = 5 mm, the tops of the pins at z = 25 mm. Dimensions below are in mm.
"""

import argparse
import math
import pathlib

import numpy as np
import shapely
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade
from shapely.geometry import Point, Polygon, box

PLANET_RADIUS = 30.5  # center distance of NVIDIA's 20 and 40 tooth gears
BOLT_RADIUS = 60.0
GRIP_RADIUS = 71.5
PLANET_ANGLES = (0.0, 120.0, 240.0)
BOLT_ANGLES = (60.0, 180.0, 300.0)

SURFACE, PIN_TOP, RING_TOP = 5.0, 25.0, 15.0
PLATE_BOTTOM = -5.0  # hides the 10 mm bolt heads

PIN, PIN_CHAMFER = 4.74, 0.5
HOLE, HOLE_CHAMFER = 8.15, 1.5  # the M16 thread has a radius of 7.84

BORE, HUB, HUB_TOP = 5.0, 15.0, 47.0

RING_TEETH = 80
RING_SCALE = 1.0125  # pitch radius 40.5 mm: the small gears sit 0.5 mm further out
RING_CLEARANCE = 0.45


def polar(radius: float, degrees: float) -> tuple[float, float]:
    a = math.radians(degrees)
    return radius * math.cos(a), radius * math.sin(a)


def circle(center, radius: float, count: int = 64) -> np.ndarray:
    a = np.linspace(0, 2 * np.pi, count, endpoint=False)
    return np.stack((center[0] + radius * np.cos(a), center[1] + radius * np.sin(a)), 1)


def gear_outline(teeth: int, root: float, tip: float, points: int = 8) -> Polygon:
    """Outline of a gear with module 1 and 20 degree involute teeth."""

    pressure = math.radians(20)
    pitch = teeth / 2
    base = pitch * math.cos(pressure)
    involute = lambda r: math.tan(math.acos(base / r)) - math.acos(base / r)
    half = lambda r: math.pi / (2 * teeth) + involute(pitch) - involute(r)
    radii = np.linspace(max(root, base), tip, points)
    outline = []
    for i in range(teeth):
        mid = 2 * math.pi * i / teeth
        outline += [(r, mid - half(r)) for r in radii]
        outline += [(r, mid + half(r)) for r in radii[::-1]]
        if root < base:
            outline.append((root, mid + half(base)))
            outline.append((root, mid + 2 * math.pi / teeth - half(base)))
    return Polygon([(r * math.cos(a), r * math.sin(a)) for r, a in outline])


def ring_cavity() -> Polygon:
    """The hole with 80 inner teeth."""

    gear = gear_outline(RING_TEETH, root=39.0, tip=41.25)
    gear = shapely.affinity.scale(gear, RING_SCALE, RING_SCALE, origin=(0, 0))
    return gear.buffer(RING_CLEARANCE, quad_segs=2).simplify(0.01)


class Mesh:
    """Collects triangles and merges equal points."""

    def __init__(self):
        self.points, self.index, self.faces = [], {}, []

    def add(self, p) -> int:
        key = tuple(round(float(x), 5) for x in p)
        if key not in self.index:
            self.index[key] = len(self.points)
            self.points.append(key)
        return self.index[key]

    def cap(self, region: Polygon, z: float, up: bool) -> None:
        for t in shapely.constrained_delaunay_triangles(region).geoms:
            t = shapely.geometry.polygon.orient(t, 1.0 if up else -1.0)
            self.faces.append([self.add((x, y, z)) for x, y in list(t.exterior.coords)[:3]])

    def wall(self, low: np.ndarray, z0: float, high: np.ndarray, z1: float, outward: bool) -> None:
        """Wall between two counterclockwise loops with the same number of points."""

        n = len(low)
        for i in range(n):
            j = (i + 1) % n
            a, b = self.add((*low[i], z0)), self.add((*low[j], z0))
            c, d = self.add((*high[j], z1)), self.add((*high[i], z1))
            for f in ((a, b, c), (a, c, d)):
                self.faces.append(list(f if outward else f[::-1]))


def loop(ring) -> np.ndarray:
    ring = np.array(ring.coords)[:-1]
    area = np.sum(ring[:, 0] * np.roll(ring[:, 1], -1) - np.roll(ring[:, 0], -1) * ring[:, 1])
    return ring if area > 0 else ring[::-1]


def make_ring() -> Mesh:
    """Inner band with teeth, outer band, three pads with bolt holes, three grip blocks."""

    body = Point(0, 0).buffer(47.5, 64)
    body = body.union(Point(0, 0).buffer(75, 64).difference(Point(0, 0).buffer(70, 64)))
    for a in BOLT_ANGLES:
        pad = Point(polar(BOLT_RADIUS, a)).buffer(14.5, 32)
        body = body.union(pad)
    # Flat blocks for the gripper, 8 mm thick.
    for a in PLANET_ANGLES:
        block = box(GRIP_RADIUS - 4, -12, GRIP_RADIUS + 4, 12)
        body = body.union(shapely.affinity.rotate(block, a, origin=(0, 0)))
    body = body.difference(ring_cavity())
    assert body.geom_type == "Polygon"
    body = shapely.geometry.polygon.orient(body.simplify(0.005))

    mesh = Mesh()
    holes = [circle(polar(BOLT_RADIUS, a), HOLE) for a in BOLT_ANGLES]
    wide = [circle(polar(BOLT_RADIUS, a), HOLE + HOLE_CHAMFER) for a in BOLT_ANGLES]
    solid = list(body.interiors)
    mesh.cap(Polygon(body.exterior, solid + [Polygon(h).exterior for h in holes]), RING_TOP, True)
    mesh.cap(Polygon(body.exterior, solid + [Polygon(h).exterior for h in wide]), SURFACE, False)
    outer = loop(body.exterior)
    mesh.wall(outer, SURFACE, outer, RING_TOP, True)
    for hole in solid:
        mesh.wall(loop(hole), SURFACE, loop(hole), RING_TOP, False)
    for low, high in zip(wide, holes):
        mesh.wall(low, SURFACE, high, SURFACE + HOLE_CHAMFER, False)
        mesh.wall(high, SURFACE + HOLE_CHAMFER, high, RING_TOP, False)
    return mesh


def make_base() -> Mesh:
    """Plate with a center pin and three pins for the small gears."""

    plate = box(-70, -70, 70, 70).buffer(10, 8)
    centers = [(0.0, 0.0)] + [polar(PLANET_RADIUS, a) for a in PLANET_ANGLES]
    pins = [circle(c, PIN, 48) for c in centers]
    mesh = Mesh()
    mesh.cap(Polygon(plate.exterior, [Polygon(p).exterior for p in pins]), SURFACE, True)
    mesh.cap(plate, PLATE_BOTTOM, False)
    edge = loop(plate.exterior)
    mesh.wall(edge, PLATE_BOTTOM, edge, SURFACE, True)
    for c, pin in zip(centers, pins):
        tip = circle(c, PIN - PIN_CHAMFER, 48)
        mesh.wall(pin, SURFACE, pin, PIN_TOP - PIN_CHAMFER, True)
        mesh.wall(pin, PIN_TOP - PIN_CHAMFER, tip, PIN_TOP, True)
        mesh.cap(Polygon(tip), PIN_TOP, True)
    return mesh


def make_center_gear() -> Mesh:
    """NVIDIA's 40 tooth gear with a longer hub.

    With the original hub, the fingers would hit the hubs of the three small gears.
    """

    teeth = shapely.geometry.polygon.orient(gear_outline(40, root=18.75, tip=21.0))
    hub, bore = circle((0, 0), HUB, 96), circle((0, 0), BORE)
    mesh = Mesh()
    mesh.cap(Polygon(teeth.exterior, [Polygon(bore).exterior]), SURFACE, False)
    mesh.cap(Polygon(teeth.exterior, [Polygon(hub).exterior]), RING_TOP, True)
    mesh.cap(Polygon(hub, [bore]), HUB_TOP, True)
    outer = loop(teeth.exterior)
    mesh.wall(outer, SURFACE, outer, RING_TOP, True)
    mesh.wall(hub, RING_TOP, hub, HUB_TOP, True)
    mesh.wall(bore, SURFACE, bore, HUB_TOP, False)
    return mesh


def write_usd(mesh: Mesh, name: str, mass: float, path: pathlib.Path) -> None:
    """Save in meters, with the same layout as NVIDIA's gear files."""

    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    root = UsdGeom.Xform.Define(stage, f"/{name}")
    stage.SetDefaultPrim(root.GetPrim())

    material = UsdShade.Material.Define(stage, f"/{name}/Looks/material")
    shader = UsdShade.Shader.Define(stage, f"/{name}/Looks/material/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.4))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.6)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")

    body = UsdGeom.Xform.Define(stage, f"/{name}/{name}")
    UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
    UsdPhysics.MassAPI.Apply(body.GetPrim()).CreateMassAttr(mass)

    points = np.array(mesh.points) * 1e-3
    for part in ("visuals", "collisions"):
        prim = UsdGeom.Mesh.Define(stage, f"/{name}/{name}/{part}")
        corners = [int(i) for f in mesh.faces for i in f]
        # Separate corners for the picture, so that the renderer keeps edges sharp.
        shown = points[corners] if part == "visuals" else points
        index = range(len(corners)) if part == "visuals" else corners
        prim.CreatePointsAttr([Gf.Vec3f(*map(float, p)) for p in shown])
        prim.CreateFaceVertexCountsAttr([3] * len(mesh.faces))
        prim.CreateFaceVertexIndicesAttr(list(index))
        prim.CreateSubdivisionSchemeAttr("none")
        prim.CreateExtentAttr([Gf.Vec3f(*map(float, points.min(0))), Gf.Vec3f(*map(float, points.max(0)))])
        if part == "visuals":
            UsdShade.MaterialBindingAPI.Apply(prim.GetPrim()).Bind(material)
        else:
            prim.CreatePurposeAttr(UsdGeom.Tokens.guide)
            UsdPhysics.CollisionAPI.Apply(prim.GetPrim())
            UsdPhysics.MeshCollisionAPI.Apply(prim.GetPrim()).CreateApproximationAttr("sdf")
    stage.GetRootLayer().Save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    for name, make, mass in (
        ("gearbox_ring", make_ring, 0.050),
        ("gearbox_base", make_base, 0.200),
        ("gearbox_center_gear", make_center_gear, 0.025),
    ):
        part = make()
        (out / f"{name}.usd").unlink(missing_ok=True)
        write_usd(part, name, mass, out / f"{name}.usd")
        print(name, len(part.points), "points", len(part.faces), "triangles")
