import copy
from pathlib import Path

import pytest

from adalloc.economics import Econ
from adalloc.pipeline import generate, load_logs, make_world
from adalloc.world import load_config

ROOT = Path(__file__).resolve().parents[1]


def small_cfg(**over):
    cfg = load_config(ROOT / "configs" / "ci.yaml")
    cfg = copy.deepcopy(cfg)
    cfg["world_file"] = str(ROOT / "configs" / "world.yaml")
    cfg["data"].update(opps_per_day=1200, train_days=9, val_days=3, test_days=3)
    cfg["sequential"].update(seeds=2, days=1, n_jobs=1)
    cfg["sweeps"].update(partner_price_mult=[0.5, 1.5], service_margin_mult=[0.5, 2.0], budget_mult=[0.1], seeds=1)
    cfg["failure"].update(train_days=[4, 9], seeds=1)
    for k, v in over.items():
        cfg[k] = v
    return cfg


@pytest.fixture(scope="session")
def cfg():
    return small_cfg()


@pytest.fixture(scope="session")
def world(cfg):
    return make_world(cfg)


@pytest.fixture(scope="session")
def econ(world):
    return Econ.from_world(world)


@pytest.fixture(scope="session")
def data_dir(cfg, tmp_path_factory):
    d = tmp_path_factory.mktemp("data")
    generate(cfg, d, verbose=False)
    return d


@pytest.fixture(scope="session")
def logs(data_dir):
    return load_logs(data_dir)
