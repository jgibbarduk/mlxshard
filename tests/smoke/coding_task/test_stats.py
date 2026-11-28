import pytest
from stats import mean, median, stdev, variance


def test_mean_basic():
    assert mean([1, 2, 3]) == 2


def test_mean_empty_raises():
    with pytest.raises(ValueError):
        mean([])


def test_variance_sample():
    # sample variance divides by n-1
    assert variance([1, 2, 3, 4]) == pytest.approx(1.6667, abs=1e-4)


def test_stdev_matches_variance():
    values = [2, 4, 4, 4, 5, 5, 7, 9]
    assert stdev(values) == pytest.approx(2.1381, abs=1e-3)


def test_median_even_count():
    assert median([1, 2, 3, 4]) == 2.5


def test_median_odd_count():
    assert median([5, 1, 3]) == 3
