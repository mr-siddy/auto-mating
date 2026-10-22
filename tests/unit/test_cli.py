import pytest

from automate.cli import build_parser, parse_face_ids


def test_parse_faces_plain_and_freecad():
    assert parse_face_ids("1,3,15,17", None) == [1, 3, 15, 17]
    assert parse_face_ids(None, "Face2,Face4") == [1, 3]
    with pytest.raises(ValueError):
        parse_face_ids(None, None)


def test_match_arguments():
    a = build_parser().parse_args(["match", "--part", "k.step", "--faces", "1,3", "--assembly", "a.step", "--out", "o"])
    assert a.cmd == "match" and a.faces == "1,3" and a.render is True


def test_subcommands_exist():
    p = build_parser()
    for argv in (["inspect", "--part", "x"], ["extract", "--assembly", "a", "--instance", "i", "--out", "o"],
                 ["fixtures", "--out", "d"], ["eval", "--fixtures", "d", "--out", "o"]):
        assert p.parse_args(argv).cmd == argv[0]
