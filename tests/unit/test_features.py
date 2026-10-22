import math

import numpy as np
import pytest

from automate.features import make_surface, same_surface
from automate.model import Surface

Z = np.array([0.0, 0, 1])


def test_plane_normal_made_outward():
    s = make_surface("plane", {"point": np.zeros(3), "normal": -Z}, np.zeros(3), Z, np.zeros(3))
    assert s.direction == pytest.approx(Z) and s.convexity == 0


def test_cylinder_convexity_from_normal():
    prm = {"point": np.zeros(3), "axis": Z, "radius": 4.0}
    P = np.array([4.0, 0, 1])
    shaft = make_surface("cylinder", prm, P, np.array([1.0, 0, 0]), P)
    hole = make_surface("cylinder", prm, P, np.array([-1.0, 0, 0]), P)
    assert (shaft.convexity, hole.convexity) == (1, -1)
    assert shaft.size == 4.0


def test_cone_axis_points_from_apex_to_face():
    prm = {"apex": np.zeros(3), "axis": -Z, "half_angle": math.radians(30)}
    centroid = np.array([0.5, 0, 2.0])
    P = np.array([np.tan(math.radians(30)) * 2, 0, 2.0])
    s = make_surface("cone", prm, P, np.array([1.0, 0, -0.5]), centroid)
    assert s.direction == pytest.approx(Z) and s.convexity == 1


def test_same_surface():
    a = Surface("cylinder", np.zeros(3), Z, 4.0, 1)
    b = Surface("cylinder", np.array([0, 0, 7.0]), -Z, 4.0, 1)
    c = Surface("cylinder", np.array([0.1, 0, 0]), Z, 4.0, 1)
    assert same_surface(a, b, 0.005, math.radians(0.5))
    assert not same_surface(a, c, 0.005, math.radians(0.5))
    p1 = Surface("plane", np.zeros(3), Z, None, 0)
    p2 = Surface("plane", np.array([5.0, 0, 0]), Z, None, 0)
    p3 = Surface("plane", np.array([0, 0, 1.0]), Z, None, 0)
    assert same_surface(p1, p2, 0.005, 0.01) and not same_surface(p1, p3, 0.005, 0.01)


from build123d import Box, Cone, Cylinder, Sphere  # noqa: E402

from automate.config import load_config  # noqa: E402
from automate.features import featurise_shape  # noqa: E402

CFG = load_config()


def _feat(shape):
    return featurise_shape(shape.wrapped, CFG, CFG.lin_tol)


def test_box_with_hole_features():
    feats, logical, f2l = _feat(Box(20, 20, 20) - Cylinder(4, 30))
    kinds = sorted(l.surface.stype for l in logical)
    assert kinds.count("plane") == 6 and kinds.count("cylinder") == 1
    hole = [l for l in logical if l.surface.stype == "cylinder"][0]
    assert hole.surface.convexity == -1 and hole.surface.size == pytest.approx(4.0)
    for f in feats:
        assert f.weights.sum() == pytest.approx(f.area, rel=1e-6)
        assert len(f.samples) <= CFG.n_samples_per_face
        c = f.verts[f.tris].mean(axis=1)
        tn = np.cross(f.verts[f.tris[:, 1]] - f.verts[f.tris[:, 0]], f.verts[f.tris[:, 2]] - f.verts[f.tris[:, 0]])
        ref = f.normals.mean(axis=0) if f.surface.stype == "plane" else None
        if ref is not None:
            assert np.all(tn @ ref > 0)            # triangles wound outward
    assert set(f2l) == {f.face_id for f in feats}


def test_shaft_cone_sphere_convexity():
    _, lc, _ = _feat(Cylinder(5, 20))
    assert [l.surface.convexity for l in lc if l.surface.stype == "cylinder"] == [1]
    _, lk, _ = _feat(Cone(10, 4, 12))
    cone = [l for l in lk if l.surface.stype == "cone"][0]
    assert cone.surface.convexity == 1 and cone.surface.size == pytest.approx(math.atan(6 / 12))
    _, ls, _ = _feat(Sphere(5))
    assert ls[0].surface.stype == "sphere" and ls[0].surface.convexity == 1


def test_disjoint_coplanar_faces_not_merged():
    # two separate blind holes on the same face: their floors are coplanar but not adjacent
    from build123d import Pos

    shape = Box(40, 20, 10) - Pos(-10, 0, 3) * Box(6, 6, 6) - Pos(10, 0, 3) * Box(6, 6, 6)
    _, logical, _ = _feat(shape)
    floors = [l for l in logical if l.surface.stype == "plane" and l.surface.direction[2] > 0.99
              and abs(l.surface.point[2] - 0.0) < 1e-6]
    assert len(floors) == 2


def test_mesh_adjacency_matches_brep_adjacency():
    from build123d import Pos

    from automate import occ
    from automate.features import mesh_adjacency

    shapes = [Box(20, 20, 20) - Cylinder(4, 30), Cylinder(5, 20), Cone(10, 4, 12), Sphere(5),
              Box(40, 20, 10) - Pos(-10, 0, 3) * Box(6, 6, 6) - Pos(10, 0, 3) * Box(6, 6, 6)]
    for s in shapes:
        feats, _, _ = _feat(s)
        assert mesh_adjacency(feats) == occ.face_adjacency(s.wrapped)


@pytest.mark.lathe
def test_mesh_adjacency_matches_brep_adjacency_on_lathe(lathe_instances):
    from automate import occ
    from automate.features import mesh_adjacency

    seen = set()
    for inst in lathe_instances:
        if inst.shape_key in seen or len(inst.faces) > 150:   # BRep adjacency is ~O(n^2): keep it quick
            continue
        seen.add(inst.shape_key)
        assert mesh_adjacency(inst.faces) == occ.face_adjacency(inst.shape), inst.instance_id
