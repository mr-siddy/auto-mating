import numpy as np
import pytest
from build123d import Box, Compound, Cylinder, Location, export_step

from automate.load import extract_instance, find_self_instances, inspect_part, load_assembly, load_part
from tests.conftest import KEY_ID, KEY_TIP_FACES, PINIONS


@pytest.fixture
def small_asm(tmp_path):
    body = Box(30, 30, 10) - Cylinder(4, 20)
    body.label = "Body"
    pin1 = Cylinder(3.9, 30).moved(Location((60, 0, 0)))
    pin1.label = "Pin"
    pin2 = Cylinder(3.9, 30).moved(Location((90, 0, 0), (90, 0, 0)))
    pin2.label = "Pin"
    p = tmp_path / "asm.step"
    export_step(Compound(label="Asm", children=[body, pin1, pin2]), str(p))
    return p


def test_load_assembly_instances_and_world(small_asm, cfg):
    inst = load_assembly(small_asm, cfg)
    assert [i.instance_id for i in inst] == ["Body", "Pin", "Pin#2"]
    pin2 = inst[2]
    cyl = [l for l in pin2.logical if l.surface.stype == "cylinder"][0]
    world_axis = pin2.world[:3, :3] @ cyl.surface.direction
    assert abs(world_axis[1]) == pytest.approx(1.0, abs=1e-6)   # rotated 90 deg about x: z -> -y
    assert pin2.shape_key == inst[1].shape_key                  # same geometry, featurised once
    assert inst[1].faces is inst[2].faces


def test_part_and_self_instances(small_asm, tmp_path, cfg):
    out = tmp_path / "pin.step"
    extract_instance(small_asm, "Pin", out)
    part = load_part(out, cfg)
    assert part.instance_id == "PART" and np.allclose(part.world, np.eye(4))
    assert find_self_instances(part, load_assembly(small_asm, cfg)) == ["Pin", "Pin#2"]


def test_inspect_lists_faces(small_asm, tmp_path, cfg):
    out = tmp_path / "body.step"
    extract_instance(small_asm, "Body", out)
    rows = inspect_part(out, cfg)
    assert {r["type"] for r in rows} == {"plane", "cylinder"}
    assert rows[0]["freecad"] == "Face1" and rows[0]["face_id"] == 0


def test_extract_unknown_instance(small_asm, tmp_path):
    with pytest.raises(KeyError, match="Pin"):
        extract_instance(small_asm, "Nope", tmp_path / "x.step")


@pytest.mark.lathe
def test_lathe_key_tip_and_pinion_socket(lathe_instances, lathe_key_part, cfg):
    ids = {i.instance_id for i in lathe_instances}
    assert KEY_ID in ids and all(p in ids for p in PINIONS)
    assert not any(i.instance_id.endswith("Main Body_Duplicated_4.1") for i in lathe_instances)  # face-less, skipped
    motor = [i for i in lathe_instances if "M90S" in i.instance_id][0]
    assert motor.is_sheet
    _, key = lathe_key_part
    flats = [key.logical[key.face_to_lid[f]] for f in KEY_TIP_FACES]
    assert all(l.surface.stype == "plane" for l in flats)
    n0, n2 = flats[0].surface, flats[2].surface   # faces 1 and 15 are opposite
    assert n0.direction @ n2.direction == pytest.approx(-1.0, abs=1e-6)
    width = n0.direction @ (n0.point - n2.point)
    assert width == pytest.approx(7.8, abs=1e-3)
    pin = [i for i in lathe_instances if i.instance_id == PINIONS[0]][0]
    walls = [pin.logical[pin.face_to_lid[f]].surface for f in (3, 7)]
    assert walls[0].direction @ (walls[1].point - walls[0].point) == pytest.approx(8.2, abs=1e-3)


@pytest.mark.lathe
def test_lathe_self_instance_is_the_key(lathe_instances, lathe_key_part):
    _, key = lathe_key_part
    assert find_self_instances(key, lathe_instances) == [KEY_ID]
