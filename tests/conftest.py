import sys
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


@pytest.fixture(autouse=True)
def _deterministic_cpu():
    """Single-threaded CPU and deterministic kernels for reproducible results."""
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    yield
