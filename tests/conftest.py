from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pytest
import torch
from src.utils.seed import set_seed


@pytest.fixture(autouse=True)
def reproducible():
    set_seed(42)
    torch.set_num_threads(4)


def pytest_addoption(parser):
    parser.addoption('--data-root', required=True)
    parser.addoption('--formal-smoke-output', default=None)
