"""Command line: inspect | extract | match | fixtures | eval."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def parse_face_ids(faces: str | None, faces_freecad: str | None) -> list[int]:
    if faces:
        return [int(x) for x in faces.split(",") if x.strip()]
    if faces_freecad:
        return [int(x.strip().removeprefix("Face")) - 1 for x in faces_freecad.split(",") if x.strip()]
    raise ValueError("give --faces or --faces-freecad")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="automate", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("inspect", help="list a part's faces with IDs, types and sizes")
    s.add_argument("--part", required=True)
    s.add_argument("--config")

    s = sub.add_parser("extract", help="write one assembly instance as a part STEP")
    s.add_argument("--assembly", required=True)
    s.add_argument("--instance", required=True)
    s.add_argument("--out", required=True)

    s = sub.add_parser("match", help="find every place the selected faces fit or mate")
    s.add_argument("--part", required=True)
    s.add_argument("--faces")
    s.add_argument("--faces-freecad")
    s.add_argument("--assembly", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--config")
    s.add_argument("--no-render", dest="render", action="store_false")

    s = sub.add_parser("fixtures", help="generate the scenario assemblies with ground truth")
    s.add_argument("--out", required=True)
    s.add_argument("--seed", type=int, default=0)

    s = sub.add_parser("eval", help="run every scenario and write metrics")
    s.add_argument("--fixtures", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--lathe")
    s.add_argument("--config")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    from automate.config import load_config

    if args.cmd == "inspect":
        from automate.load import inspect_part

        for row in inspect_part(args.part, load_config(args.config)):
            print(json.dumps(row))
        return 0
    if args.cmd == "extract":
        from automate.load import extract_instance

        extract_instance(args.assembly, args.instance, args.out)
        print(args.out)
        return 0
    if args.cmd == "match":
        from automate.pipeline import run_match

        result = run_match(args.part, parse_face_ids(args.faces, args.faces_freecad), args.assembly,
                           Path(args.out), load_config(args.config), render=args.render)
        print(json.dumps({"status": result.status.value, "matches": len(result.matches), "out": str(args.out)}))
        return 0 if result.status.value in ("OK", "NO_MATCH", "DEGENERATE_SELECTION") else 2
    if args.cmd == "fixtures":
        from automate.fixtures import build_all

        for d in build_all(Path(args.out), seed=args.seed):
            print(d)
        return 0
    if args.cmd == "eval":
        from automate.evaluate import run_eval

        metrics = run_eval(Path(args.fixtures), Path(args.out), lathe=args.lathe, cfg=load_config(args.config))
        print(json.dumps(metrics["summary"]))
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
