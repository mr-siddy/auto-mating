import numpy as np
import pytest

from automate.geometry import (
    analytic_normals, complement_lf, complement_surface, line_distance, make_T, perpendicular_basis,
    project_to_surface, rotation_about, surface_distance, transform_lf, transform_points, transform_surface,
)
from automate.model import Surface
from tests.helpers import lf_from_surface

Z = np.array([0.0, 0.0, 1.0])


def test_cylinder_distance_sign_hole_vs_shaft():
    shaft = Surface("cylinder", np.zeros(3), Z, 5.0, +1)
    hole = Surface("cylinder", np.zeros(3), Z, 5.2, -1)
    pts = np.array([[5.0, 0, 0], [5.1, 0, 0]])
    # shaft: outside the material is rho > r
    assert surface_distance(shaft, pts) == pytest.approx([0.0, 0.1])
    # hole: outside the material is rho < r (towards the axis)
    assert surface_distance(hole, pts) == pytest.approx([0.2, 0.1])


def test_plane_and_sphere_and_cone_distance():
    plane = Surface("plane", np.zeros(3), Z, None, 0)
    assert surface_distance(plane, np.array([[1, 2, 0.3]])) == pytest.approx([0.3])
    ball = Surface("sphere", np.zeros(3), None, 2.0, +1)
    assert surface_distance(ball, np.array([[0, 0, 3.0]])) == pytest.approx([1.0])
    cone = Surface("cone", np.zeros(3), Z, np.radians(45), +1)          # apex at origin, opening +z
    p_on = np.array([[1.0, 0, 1.0]])
    assert surface_distance(cone, p_on) == pytest.approx([0.0], abs=1e-12)


def test_analytic_normals_point_outward():
    hole = Surface("cylinder", np.zeros(3), Z, 5.0, -1)
    n = analytic_normals(hole, np.array([[5.0, 0, 3]]))
    assert n[0] == pytest.approx([-1, 0, 0])
    ball = Surface("sphere", np.zeros(3), None, 1.0, +1)
    assert analytic_normals(ball, np.array([[0, 2.0, 0]]))[0] == pytest.approx([0, 1, 0])


def test_project_to_surface_lands_on_surface():
    hole = Surface("cylinder", np.zeros(3), Z, 5.0, -1)
    q = project_to_surface(hole, np.array([[3.0, 4.0, 7.0], [1.0, 0, 0]]))
    assert np.linalg.norm(q[:, :2], axis=1) == pytest.approx([5.0, 5.0])


def test_transform_and_complement():
    R = rotation_about(np.array([1.0, 0, 0]), np.pi / 2)
    T = make_T(R, np.array([1.0, 2, 3]))
    plane = Surface("plane", np.zeros(3), Z, None, 0)
    moved = transform_surface(plane, T)
    assert moved.direction == pytest.approx([0, -1, 0])
    assert moved.point == pytest.approx([1, 2, 3])
    assert complement_surface(plane).direction == pytest.approx([0, 0, -1])
    shaft = Surface("cylinder", np.zeros(3), Z, 5.0, +1)
    assert complement_surface(shaft).convexity == -1
    lf = lf_from_surface(plane, lid=0)
    clf = complement_lf(lf)
    assert clf.normals[0] == pytest.approx([0, 0, -1])
    tlf = transform_lf(lf, T)
    assert tlf.samples == pytest.approx(transform_points(T, lf.samples))


def test_line_distance_and_basis():
    assert line_distance(np.zeros(3), Z, np.array([3.0, 4, 0]), Z) == pytest.approx(5.0)
    assert line_distance(np.zeros(3), Z, np.array([0, 0, 1.0]), np.array([1.0, 0, 0])) == pytest.approx(0.0)
    e1, e2 = perpendicular_basis(Z)
    assert abs(e1 @ Z) < 1e-12 and abs(e2 @ Z) < 1e-12 and abs(e1 @ e2) < 1e-12
