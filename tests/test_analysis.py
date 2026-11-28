"""Tests for the statistics in analysis.py, on small series with known answers."""
import numpy as np
import pandas as pd
import pytest

import analysis


def test_spearman_perfect_positive():
    x = pd.Series([1, 2, 3, 4, 5, 6, 7, 8])
    y = pd.Series([10, 20, 25, 40, 41, 60, 100, 200])      # same order, different spacing
    rho, p_value, n = analysis.spearman(x, y)
    assert rho == pytest.approx(1.0)
    assert n == 8
    # 8! orderings, so a perfect match should almost never happen by chance
    assert p_value < 0.01


def test_spearman_perfect_negative():
    x = pd.Series([1, 2, 3, 4, 5, 6, 7, 8])
    rho, _, _ = analysis.spearman(x, -x ** 3)
    assert rho == pytest.approx(-1.0)


def test_spearman_known_value():
    # Ranks differ by d = (0, 0, 1, -1, 0): rho = 1 - 6*sum(d^2) / (n(n^2-1)) = 1 - 12/120 = 0.9
    x = pd.Series([1, 2, 3, 4, 5])
    y = pd.Series([1, 2, 4, 3, 5])
    rho, _, _ = analysis.spearman(x, y)
    assert rho == pytest.approx(0.9)


def test_spearman_drops_missing_pairs():
    x = pd.Series([1, 2, np.nan, 4, 5])
    y = pd.Series([1, 2, 3, np.nan, 5])
    rho, _, n = analysis.spearman(x, y)
    assert n == 3
    assert rho == pytest.approx(1.0)


def test_spearman_too_few_points():
    rho, p_value, n = analysis.spearman(pd.Series([1, 2]), pd.Series([2, 1]))
    assert np.isnan(rho) and np.isnan(p_value) and n == 2


def test_spearman_is_reproducible():
    rng = np.random.default_rng(1)
    x, y = pd.Series(rng.normal(size=30)), pd.Series(rng.normal(size=30))
    assert analysis.spearman(x, y) == analysis.spearman(x, y)


def test_hit_rate_all_match():
    # Median sentiment is 0.25: the two above it are up days, the two below are down days
    sentiment = pd.Series([0.1, 0.2, 0.3, 0.4])
    returns = pd.Series([-1.0, -2.0, 1.5, 0.5])
    assert analysis.hit_rate(sentiment, returns) == pytest.approx(1.0)


def test_hit_rate_none_match():
    sentiment = pd.Series([0.1, 0.2, 0.3, 0.4])
    returns = pd.Series([1.0, 2.0, -1.5, -0.5])
    assert analysis.hit_rate(sentiment, returns) == pytest.approx(0.0)


def test_hit_rate_compares_to_median_not_zero():
    # All sentiment is positive, but only above-median days should count as "above normal"
    sentiment = pd.Series([0.5, 0.6, 0.7, 0.8])
    returns = pd.Series([-1.0, 1.0, 1.0, 1.0])
    assert analysis.hit_rate(sentiment, returns) == pytest.approx(0.75)


def test_hit_rate_ignores_flat_days():
    sentiment = pd.Series([0.1, 0.2, 0.3, 0.4, 0.9])
    returns = pd.Series([-1.0, -2.0, 1.5, 0.5, 0.0])    # last day is flat and is dropped
    assert analysis.hit_rate(sentiment, returns) == pytest.approx(1.0)
