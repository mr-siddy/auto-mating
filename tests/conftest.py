import os
from pathlib import Path

import pytest

from automate.config import load_config

LATHE = Path(os.environ.get("AUTOMATE_LATHE", "/Users/sidgraph/cad_design/lathe-wm290-1.snapshot.7/WM290V_RedrawStart.stp"))
KEY_ID = "TOS Svitavy 125.1/Assem1.1/Key.1"
KEY_TIP_FACES = [1, 3, 15, 17]
PINIONS = [f"TOS Svitavy 125.1/Assem1.1/Pinion M1.8 10T.{k}" for k in (1, 2, 3)]


@pytest.fixture(scope="session")
def cfg():
    return load_config()


@pytest.fixture(scope="session")
def lathe_path():
    if not LATHE.exists():
        pytest.skip(f"lathe STEP not found at {LATHE}")
    return LATHE


@pytest.fixture(scope="session")
def lathe_instances(lathe_path, cfg):
    from automate.load import load_assembly  # created in T01

    return load_assembly(lathe_path, cfg)


@pytest.fixture(scope="session")
def lathe_key_part(lathe_path, cfg, tmp_path_factory):
    from automate.load import extract_instance, load_part  # created in T01

    out = tmp_path_factory.mktemp("key") / "key.step"
    extract_instance(lathe_path, KEY_ID, out)
    return out, load_part(out, cfg)
