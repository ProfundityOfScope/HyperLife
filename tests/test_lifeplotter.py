import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from hyperlife import Conway
from hyperlife.lifeplotter import figure_to_image, view_world


@pytest.mark.parametrize("ndim", [2, 3, 4])
def test_view_world_draws_each_dimension(ndim: int) -> None:
    life = Conway(shape=(4,) * ndim, prob=0.3, rule="B3/S23", seed=0)
    image = figure_to_image(view_world(life.world))
    assert image.ndim == 3
    assert image.shape[2] == 3
    assert image.dtype == np.uint8
    assert plt.get_fignums() == []


def test_view_world_rejects_other_dimensions() -> None:
    with pytest.raises(ValueError, match="no view"):
        view_world(np.zeros((3,) * 5, dtype=np.uint8))
