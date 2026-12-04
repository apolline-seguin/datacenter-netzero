"""Quick sanity tests: `python -m pytest -q` from the project root."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import model  # noqa: E402


def test_lmdi_is_exact():
    """LMDI effects must add up exactly to the total change (no unexplained residual)."""
    E0, E1 = 100.0, 180.0
    s0, s1 = np.array([0.6, 0.4]), np.array([0.5, 0.5])
    I0, I1 = np.array([0.4, 0.1]), np.array([0.35, 0.08])
    act, loc, grid = model._lmdi_lb(E0, E1, s0, s1, I0, I1)
    total = (E1 * s1 * I1).sum() - (E0 * s0 * I0).sum()
    assert np.isclose(act + loc + grid, total)


def test_lmdi_handles_new_sites():
    """A site that did not exist in the base year (share 0) must not break the decomposition."""
    act, loc, grid = model._lmdi_lb(100, 150, np.array([1.0, 0.0]), np.array([0.8, 0.2]),
                                    np.array([0.4, 0.3]), np.array([0.4, 0.3]))
    total = 150 * (0.8 * 0.4 + 0.2 * 0.3) - 100 * 0.4
    assert np.isclose(act + loc + grid, total, rtol=1e-6)
