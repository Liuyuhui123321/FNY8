"""pytest 共享夹具：统一 sys.path 与物理先验。"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture(scope='session')
def priors():
    from src.core.config import physical_priors
    return physical_priors()


@pytest.fixture(scope='session')
def unc(priors):
    return priors.get('uncertainty', {})


@pytest.fixture(scope='session')
def nutri_table():
    from src.core.nutrition import load_table
    return load_table()