"""The ONLY module that imports OCP (OpenCascade). Everything returned is numpy / plain Python,
except opaque TopoDS_Shape handles that callers pass back in."""
from __future__ import annotations

import importlib.metadata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from OCP.BRep import BRep_Builder, BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex, BRepBuilderAPI_Transform
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from OCP.BRepExtrema import BRepExtrema_DistShapeShape
from OCP.BRepGProp import BRepGProp, BRepGProp_Face
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.BRepTools import BRepTools
from OCP.Bnd import Bnd_Box
from OCP.collections import (
    IndexedDataMap_TopoDS_Shape_List_TopoDS_Shape_TopTools_ShapeMapHasher as EdgeFaceMap,
    IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher as ShapeMap,
    Sequence_TDF_Label,
)
from OCP.GeomAbs import GeomAbs_SurfaceType as ST
from OCP.GProp import GProp_GProps
from OCP.gp import gp_Cone, gp_Cylinder, gp_Pln, gp_Pnt, gp_Sphere, gp_Trsf, gp_Vec
from OCP.IFSelect import IFSelect_RetDone
from OCP.ShapeAnalysis import ShapeAnalysis_CanonicalRecognition
from OCP.Standard import Standard_Failure
from OCP.STEPCAFControl import STEPCAFControl_Reader
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Reader, STEPControl_Writer
from OCP.TCollection import TCollection_ExtendedString
from OCP.TDataStd import TDataStd_Name
from OCP.TDF import TDF_Label
from OCP.TDocStd import TDocStd_Document
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_IN, TopAbs_REVERSED, TopAbs_SOLID
from OCP.TopExp import TopExp
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS, TopoDS_Compound
from OCP.XCAFDoc import XCAFDoc_DocumentTool


class OccError(RuntimeError):
    pass


@dataclass
class RawLeaf:
    path: str           # unique path below the root (component names joined by "/", "#n" on repeats)
    product: str        # name of the referred shape (part) label
    shape: Any          # TopoDS_Shape located at identity (part frame)
    world: np.ndarray   # (4,4) part -> world


def versions() -> dict[str, str]:
    return {p: importlib.metadata.version(p) for p in ("cadquery-ocp-novtk", "build123d", "numpy", "scipy", "shapely", "trimesh")}


# ---------------------------------------------------------------- reading / writing

def _v(p) -> np.ndarray:
    return np.array([p.X(), p.Y(), p.Z()], dtype=float)


def _loc_matrix(loc: TopLoc_Location) -> np.ndarray:
    t = loc.Transformation()
    M = np.eye(4)
    for i in range(3):
        for j in range(4):
            M[i, j] = t.Value(i + 1, j + 1)
    return M


def _name(label: TDF_Label) -> str:
    attr = TDataStd_Name()
    if label.FindAttribute(TDataStd_Name.GetID_s(), attr):
        return attr.Get().ToExtString()
    return "?"


def read_assembly(path: str | Path) -> list[RawLeaf]:
    """All leaf shapes of a STEP file with world transforms. Paths exclude the root's own name."""
    doc = TDocStd_Document(TCollection_ExtendedString("automate"))
    reader = STEPCAFControl_Reader()
    reader.SetNameMode(True)
    if reader.ReadFile(str(path)) != IFSelect_RetDone:
        raise OccError(f"cannot read STEP file: {path}")
    if not reader.Transfer(doc):
        raise OccError(f"cannot transfer STEP file: {path}")
    tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    leaves: list[RawLeaf] = []

    def walk(label: TDF_Label, loc: TopLoc_Location, names: list[str]) -> None:
        if tool.IsAssembly_s(label):
            comps = Sequence_TDF_Label()
            tool.GetComponents_s(label, comps)
            for i in range(1, comps.Length() + 1):
                comp = comps.Value(i)
                ref = TDF_Label()
                tool.GetReferredShape_s(comp, ref)
                walk(ref, loc.Multiplied(tool.GetLocation_s(comp)), names + [_name(comp)])
        else:
            shape = tool.GetShape_s(label)
            world = _loc_matrix(loc.Multiplied(shape.Location()))
            leaves.append(RawLeaf("/".join(names) or _name(label), _name(label), shape.Located(TopLoc_Location()), world))

    roots = Sequence_TDF_Label()
    tool.GetFreeShapes(roots)
    for i in range(1, roots.Length() + 1):
        walk(roots.Value(i), TopLoc_Location(), [])
    seen: Counter[str] = Counter()
    for leaf in leaves:
        seen[leaf.path] += 1
        if seen[leaf.path] > 1:
            leaf.path = f"{leaf.path}#{seen[leaf.path]}"
    return leaves


def read_part(path: str | Path):
    """Single-part STEP: the root shape whose MapShapes(FACE) order defines face IDs."""
    reader = STEPControl_Reader()
    if reader.ReadFile(str(path)) != IFSelect_RetDone:
        raise OccError(f"cannot read STEP file: {path}")
    reader.TransferRoots()
    shape = reader.OneShape()
    if shape.IsNull():
        raise OccError(f"no shape in STEP file: {path}")
    return shape


def write_step(shape, path: str | Path) -> None:
    writer = STEPControl_Writer()
    writer.Transfer(shape, STEPControl_AsIs)
    if writer.Write(str(path)) != IFSelect_RetDone:
        raise OccError(f"cannot write STEP file: {path}")


# ---------------------------------------------------------------- topology / properties

def faces(shape) -> list:
    m = ShapeMap()
    TopExp.MapShapes_s(shape, TopAbs_FACE, m)
    return [TopoDS.Face(m.FindKey(i)) for i in range(1, m.Extent() + 1)]


def face_adjacency(shape) -> list[tuple[int, int]]:
    """Pairs (i, j), i < j, of 0-based face IDs sharing at least one edge."""
    fmap = ShapeMap()
    TopExp.MapShapes_s(shape, TopAbs_FACE, fmap)
    emap = EdgeFaceMap()
    TopExp.MapShapesAndAncestors_s(shape, TopAbs_EDGE, TopAbs_FACE, emap)
    pairs = set()
    for e in range(1, emap.Extent() + 1):
        ids = sorted({fmap.FindIndex(f) - 1 for f in emap.FindFromIndex(e)})
        for a in range(len(ids)):
            for b in range(a + 1, len(ids)):
                pairs.add((ids[a], ids[b]))
    return sorted(pairs)


def shape_stats(shape) -> dict[str, float]:
    sm = ShapeMap()
    TopExp.MapShapes_s(shape, TopAbs_SOLID, sm)
    g = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, g)
    ga = GProp_GProps()
    BRepGProp.SurfaceProperties_s(shape, ga)
    return {"n_faces": len(faces(shape)), "n_solids": sm.Extent(), "volume": abs(g.Mass()), "area": ga.Mass()}


def model_tolerance(shape) -> float:
    return max((BRep_Tool.Tolerance_s(f) for f in faces(shape)), default=0.0)


def bbox(shape) -> tuple[np.ndarray, np.ndarray] | None:
    b = Bnd_Box()
    BRepBndLib.Add_s(shape, b)
    if b.IsVoid():
        return None
    return _v(b.CornerMin()), _v(b.CornerMax())


def face_area_centroid(face) -> tuple[float, np.ndarray]:
    g = GProp_GProps()
    BRepGProp.SurfaceProperties_s(face, g)
    return g.Mass(), _v(g.CentreOfMass())


def face_point_normal(face) -> tuple[np.ndarray, np.ndarray]:
    """A point on the face's surface (UV centre) and the OUTWARD unit normal there."""
    u0, u1, v0, v1 = BRepTools.UVBounds_s(face)
    P, N = gp_Pnt(), gp_Vec()
    BRepGProp_Face(face).Normal((u0 + u1) / 2, (v0 + v1) / 2, P, N)
    n = _v(N)
    return _v(P), n / (np.linalg.norm(n) or 1.0)


def face_surface(face, tol_canonical: float) -> tuple[str, dict]:
    """Surface type and raw parameters. B-spline-like faces are recognised as analytic when possible.

    plane: point, normal (NOT necessarily outward) | cylinder: point, axis, radius
    cone: apex, axis (OCCT axis, sign arbitrary), half_angle (>0) | sphere: center, radius
    torus / freeform: {}
    """
    ad = BRepAdaptor_Surface(face)
    t = ad.GetType()
    if t == ST.GeomAbs_Plane:
        return _plane(ad.Plane())
    if t == ST.GeomAbs_Cylinder:
        return _cylinder(ad.Cylinder())
    if t == ST.GeomAbs_Cone:
        return _cone(ad.Cone())
    if t == ST.GeomAbs_Sphere:
        return _sphere(ad.Sphere())
    if t == ST.GeomAbs_Torus:
        return "torus", {}
    try:
        cr = ShapeAnalysis_CanonicalRecognition(face)
        pln, cyl, con, sph = gp_Pln(), gp_Cylinder(), gp_Cone(), gp_Sphere()
        if cr.IsPlane(tol_canonical, pln):
            return _plane(pln)
        if cr.IsCylinder(tol_canonical, cyl):
            return _cylinder(cyl)
        if cr.IsCone(tol_canonical, con):
            return _cone(con)
        if cr.IsSphere(tol_canonical, sph):
            return _sphere(sph)
    except Standard_Failure:
        pass
    return "freeform", {}


def _plane(p) -> tuple[str, dict]:
    ax = p.Axis()
    return "plane", {"point": _v(ax.Location()), "normal": _v(ax.Direction())}


def _cylinder(c) -> tuple[str, dict]:
    ax = c.Axis()
    return "cylinder", {"point": _v(ax.Location()), "axis": _v(ax.Direction()), "radius": c.Radius()}


def _cone(c) -> tuple[str, dict]:
    return "cone", {"apex": _v(c.Apex()), "axis": _v(c.Axis().Direction()), "half_angle": abs(c.SemiAngle())}


def _sphere(s) -> tuple[str, dict]:
    return "sphere", {"center": _v(s.Location()), "radius": s.Radius()}


# ---------------------------------------------------------------- meshing

def mesh_shape(shape, linear_deflection: float, angular_deflection: float) -> None:
    BRepMesh_IncrementalMesh(shape, linear_deflection, False, angular_deflection, True)


def face_triangles(face) -> tuple[np.ndarray, np.ndarray]:
    """Triangulation of a meshed face: (verts (n,3), tris (m,3) 0-based). Winding follows the face
    orientation (callers re-orient against analytic normals). Empty arrays if not meshed."""
    loc = TopLoc_Location()
    tri = BRep_Tool.Triangulation_s(face, loc)
    if tri is None:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=int)
    T = loc.Transformation()
    verts = np.array([_v(tri.Node(i).Transformed(T)) for i in range(1, tri.NbNodes() + 1)])
    tris = np.array([tri.Triangle(i).Get() for i in range(1, tri.NbTriangles() + 1)], dtype=int) - 1
    if face.Orientation() == TopAbs_REVERSED:
        tris = tris[:, [0, 2, 1]]
    return verts, tris


# ---------------------------------------------------------------- transforms / booleans / queries

def transform_shape(shape, T: np.ndarray):
    trsf = gp_Trsf()
    trsf.SetValues(*[float(T[i, j]) for i in range(3) for j in range(4)])
    return BRepBuilderAPI_Transform(shape, trsf, True).Shape()


def volume(shape) -> float:
    g = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, g)
    return abs(g.Mass())


def common(a, b) -> tuple[float, tuple[np.ndarray, np.ndarray] | None]:
    """Volume and bounding box (None if empty) of the boolean common of two solids."""
    op = BRepAlgoAPI_Common(a, b)
    if not op.IsDone():
        raise OccError("boolean common failed")
    s = op.Shape()
    v = volume(s)
    return v, (bbox(s) if v > 0 else None)


def common_volume(a, b) -> float:
    return common(a, b)[0]


def face_compound(shape):
    """The faces of a shape as a plain compound: distances to it are distances to the boundary,
    also for points inside a solid."""
    comp = TopoDS_Compound()
    builder = BRep_Builder()
    builder.MakeCompound(comp)
    for f in faces(shape):
        builder.Add(comp, f)
    return comp


def points_inside(solid, pts: np.ndarray, tol: float = 1e-6) -> np.ndarray:
    cl = BRepClass3d_SolidClassifier(solid)
    out = np.zeros(len(pts), dtype=bool)
    for i, p in enumerate(np.asarray(pts, float)):
        cl.Perform(gp_Pnt(*p), tol)
        out[i] = cl.State() == TopAbs_IN
    return out


def distance_to(shape, pts: np.ndarray) -> np.ndarray:
    out = np.zeros(len(pts))
    for i, p in enumerate(np.asarray(pts, float)):
        d = BRepExtrema_DistShapeShape(BRepBuilderAPI_MakeVertex(gp_Pnt(*p)).Vertex(), shape)
        d.Perform()
        out[i] = d.Value()
    return out
