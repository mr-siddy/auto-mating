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
