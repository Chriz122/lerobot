import numpy as np
import pytest

from openarm_src.grasp.pinn import Stable13


@pytest.mark.parametrize(
    ("seed", "expected"),
    [
        (124, [0.07984982, 0.14915862, 0.31963828]),
        (386, [0.07956588, 0.14928355, 0.31902033]),
        (791, [0.07994169, 0.14910538, 0.31982402]),
    ],
)
def test_depth_network(seed: int, expected: list[float]) -> None:
    np.testing.assert_allclose(Stable13(seed).compensate(np.array([0.08, 0.15, 0.32])), expected, atol=1e-8)


@pytest.mark.parametrize("side", [-1, 1])
def test_transverse_only(side: int) -> None:
    model = Stable13(124)
    forward = np.array([side, 0.0, 0.0])
    camera = np.column_stack(([0.0, -side, 0.0], [0.0, 0.0, -1.0], forward))
    error = np.array([0.0, 0.004, -0.003])
    for depth in (0.069, 0.070, 0.15, 0.43, np.nan):
        result = model.align(
            np.array([0.0, 0.0, depth]), camera, forward, error, 0.06, np.array([215.0, 215.0])
        )
        if depth == 0.15:
            assert result is not None and result @ forward == 0
            assert 0 < np.linalg.norm(result - error) < 0.002
            assert result @ error > 0
        else:
            assert result is None
