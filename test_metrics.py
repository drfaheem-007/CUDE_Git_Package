import numpy as np
from cude.metrics import expected_calibration_error


def test_ece_range():
    y = np.array([0, 1, 1, 0])
    p = np.array([[0.9, 0.1], [0.2, 0.8], [0.4, 0.6], [0.7, 0.3]])
    ece = expected_calibration_error(y, p, n_bins=5)
    assert 0.0 <= ece <= 1.0
