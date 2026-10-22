import numpy as np
import pytest
from build123d import Box, Cone, Cylinder, Location, Sphere, export_step, Compound

from automate import occ


def test_smoke_versions():
    v = occ.versions()
    assert v["cadquery-ocp-novtk"].startswith("8.0")


def test_box_faces_have_outward_normals():
    shape = Box(10, 20, 30).wrapped
    fs = occ.faces(shape)
    assert len(fs) == 6
    for f in fs:
        P, N = occ.face_point_normal(f)
        _, c = occ.face_area_centroid(f)
        assert N @ c > 0           # box centred at origin: outward normal points away from centre
        stype, prm = occ.face_surface(f, 0.01)
        assert stype == "plane"


def test_surface_types_and_params():
    hole_box = (Box(20, 20, 20) - Cylinder(4, 30)).wrapped
    kinds = sorted(occ.face_surface(f, 0.01)[0] for f in occ.faces(hole_box))
    assert kinds.count("cylinder") >= 1 and kinds.count("plane") == 6
    cyl = [occ.face_surface(f, 0.01) for f in occ.faces(hole_box) if occ.face_surface(f, 0.01)[0] == "cylinder"][0]
    assert cyl[1]["radius"] == pytest.approx(4.0)
    cone_prm = [occ.face_surface(f, 0.01)[1] for f in occ.faces(Cone(10, 5, 10).wrapped)
                if occ.face_surface(f, 0.01)[0] == "cone"][0]
    assert cone_prm["half_angle"] == pytest.approx(np.arctan(5 / 10), abs=1e-9)
    sph = [occ.face_surface(f, 0.01) for f in occ.faces(Sphere(5).wrapped)][0]
    assert sph[0] == "sphere" and sph[1]["radius"] == pytest.approx(5.0)


def test_mesh_triangles_and_adjacency():
    shape = (Box(20, 20, 20) - Cylinder(4, 30)).wrapped
    occ.mesh_shape(shape, 0.1, 0.3)
    v, t = occ.face_triangles(occ.faces(shape)[0])
    assert v.shape[1] == 3 and t.shape[1] == 3 and len(t) >= 2
    adj = occ.face_adjacency(shape)
    assert all(i < j for i, j in adj) and len(adj) >= 12


def test_step_roundtrip_preserves_face_order(tmp_path):
    shape = (Box(20, 20, 20) - Cylinder(4, 30)).wrapped
    p = tmp_path / "p.step"
    occ.write_step(shape, p)
    back = occ.read_part(p)
    a = [round(occ.face_area_centroid(f)[0], 6) for f in occ.faces(shape)]
    b = [round(occ.face_area_centroid(f)[0], 6) for f in occ.faces(back)]
    assert a == b


def test_read_assembly_paths_unique_and_world(tmp_path):
    body = Box(30, 30, 10)
    body.label = "Body"
    k1 = Cylinder(2, 10).moved(Location((50, 0, 0)))
    k1.label = "Pin"
    k2 = Cylinder(2, 10).moved(Location((80, 0, 0)))
    k2.label = "Pin"
    p = tmp_path / "a.step"
    export_step(Compound(label="Asm", children=[body, k1, k2]), str(p))
    leaves = occ.read_assembly(p)
    ids = [lf.path for lf in leaves]
    assert ids == ["Body", "Pin", "Pin#2"]
    xs = sorted(lf.world[0, 3] + occ.face_area_centroid(occ.faces(lf.shape)[0])[1][0] for lf in leaves[1:])
    assert xs[0] == pytest.approx(50.0, abs=2.5) and xs[1] == pytest.approx(80.0, abs=2.5)


def test_booleans_classify_distance():
    a = Box(20, 20, 20).wrapped
    b = Box(20, 20, 20).moved(Location((5, 0, 0))).wrapped
    assert occ.common_volume(a, b) == pytest.approx(15 * 20 * 20, rel=1e-6)
    inside = occ.points_inside(a, np.array([[0, 0, 0], [50, 0, 0]]))
    assert inside.tolist() == [True, False]
    assert occ.distance_to(a, np.array([[0.0, 0, 0]]))[0] == pytest.approx(10.0)
    T = np.eye(4)
    T[:3, 3] = [100, 0, 0]
    moved = occ.transform_shape(a, T)
    lo, hi = occ.bbox(moved)
    assert lo[0] == pytest.approx(90, abs=1e-6)


def test_common_bbox_and_boundary_distance_inside():
    a = Box(20, 20, 20).wrapped
    b = Box(20, 20, 20).moved(Location((5, 0, 0))).wrapped
    vol, (lo, hi) = occ.common(a, b)
    assert vol == pytest.approx(6000, rel=1e-6) and lo[0] == pytest.approx(-5, abs=1e-5) and hi[0] == pytest.approx(10, abs=1e-5)
    far = Box(1, 1, 1).moved(Location((50, 0, 0))).wrapped
    assert occ.common(a, far) == (0.0, None)
    d = occ.distance_to(occ.face_compound(a), np.array([[0.0, 0, 9.5], [0, 0, 0], [30, 0, 0]]))
    assert d == pytest.approx([0.5, 10.0, 20.0])            # inside points: distance to the boundary


def test_shape_stats():
    s = occ.shape_stats(Box(10, 10, 10).wrapped)
    assert s["n_faces"] == 6 and s["n_solids"] == 1 and s["volume"] == pytest.approx(1000)
