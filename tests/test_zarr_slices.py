"""Tests de la logique temporelle pure (imas_zarr_slices)."""

import numpy as np
import pytest

from imas_zarr_slices import (
    CLOSEST_INTERP,
    LINEAR_INTERP,
    PREVIOUS_INTERP,
    sample_aos_indices,
    sample_leaf,
    select_aos_indices,
    select_index,
    slice_leaf,
)

T = np.array([0.0, 1.0, 2.0, 3.0])
DATA = np.array([10.0, 20.0, 30.0, 40.0])


def test_select_index_closest():
    assert select_index(T, 1.4, CLOSEST_INTERP) == 1
    assert select_index(T, 1.6, CLOSEST_INTERP) == 2
    assert select_index(T, -5.0, CLOSEST_INTERP) == 0
    assert select_index(T, 99.0, CLOSEST_INTERP) == 3


def test_select_index_previous():
    assert select_index(T, 1.0, PREVIOUS_INTERP) == 1
    assert select_index(T, 1.9, PREVIOUS_INTERP) == 1
    assert select_index(T, -1.0, PREVIOUS_INTERP) == 0  # avant le début
    assert select_index(T, 99.0, PREVIOUS_INTERP) == 3


def test_select_index_rejects_linear():
    with pytest.raises(ValueError):
        select_index(T, 1.5, LINEAR_INTERP)


def test_slice_linear_and_closest():
    data, t_out = slice_leaf(DATA, T, 1.5, LINEAR_INTERP)
    np.testing.assert_array_equal(data, [25.0])
    np.testing.assert_array_equal(t_out, [1.5])
    data, t_out = slice_leaf(DATA, T, 1.5, CLOSEST_INTERP)
    np.testing.assert_array_equal(data, [20.0])  # argmin |t-1.5| -> index 1 (tie: premier)
    np.testing.assert_array_equal(t_out, [1.0])


def test_slice_linear_out_of_bounds_clamps():
    data, t_out = slice_leaf(DATA, T, -1.0, LINEAR_INTERP)
    np.testing.assert_array_equal(data, [10.0])
    np.testing.assert_array_equal(t_out, [-1.0])
    data, t_out = slice_leaf(DATA, T, 99.0, LINEAR_INTERP)
    np.testing.assert_array_equal(data, [40.0])
    np.testing.assert_array_equal(t_out, [99.0])


def test_slice_2d_first_axis_is_time():
    data = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]])
    out, t_out = slice_leaf(data, T, 2.5, LINEAR_INTERP)
    np.testing.assert_array_equal(out, [[6.0, 7.0]])
    np.testing.assert_array_equal(t_out, [2.5])


def test_sample_raw_range():
    out, t_out = sample_leaf(DATA, T, 1.0, 2.0, None, None)
    np.testing.assert_array_equal(out, [20.0, 30.0])
    np.testing.assert_array_equal(t_out, [1.0, 2.0])


def test_sample_grid_scalar_dtime():
    out, t_out = sample_leaf(DATA, T, 0.0, 2.0, 0.5, PREVIOUS_INTERP)
    np.testing.assert_array_equal(t_out, [0.0, 0.5, 1.0, 1.5, 2.0])
    np.testing.assert_array_equal(out, [10.0, 10.0, 20.0, 20.0, 30.0])


def test_sample_grid_linear():
    out, t_out = sample_leaf(DATA, T, 0.0, 2.0, 0.5, LINEAR_INTERP)
    np.testing.assert_array_equal(out, [10.0, 15.0, 20.0, 25.0, 30.0])
    np.testing.assert_array_equal(t_out, [0.0, 0.5, 1.0, 1.5, 2.0])


def test_sample_grid_explicit_array():
    out, t_out = sample_leaf(DATA, T, 0.0, 0.0, np.array([0.2, 1.7]), CLOSEST_INTERP)
    np.testing.assert_array_equal(out, [10.0, 30.0])  # 1.7 est plus proche de 2.0
    np.testing.assert_array_equal(t_out, [0.2, 1.7])


def test_non_monotonic_timebase_rejected():
    with pytest.raises(ValueError):
        slice_leaf(DATA, np.array([0.0, 2.0, 1.0]), 1.5, LINEAR_INTERP)


def test_select_aos_indices_closest_and_previous():
    assert select_aos_indices(T, 1.6, CLOSEST_INTERP) == (2, 2, 0.0)
    assert select_aos_indices(T, 1.9, PREVIOUS_INTERP) == (1, 1, 0.0)
    assert select_aos_indices(T, -1.0, PREVIOUS_INTERP) == (0, 0, 0.0)


def test_select_aos_indices_linear():
    lo, hi, frac = select_aos_indices(T, 1.5, LINEAR_INTERP)
    assert (lo, hi) == (1, 2)
    assert frac == pytest.approx(0.5)
    assert select_aos_indices(T, -1.0, LINEAR_INTERP) == (0, 0, 0.0)
    assert select_aos_indices(T, 99.0, LINEAR_INTERP) == (3, 3, 0.0)


def test_sample_aos_indices_raw_range():
    assert sample_aos_indices(T, 1.0, 2.0, None, None) == [(1, 1, 0.0), (2, 2, 0.0)]


def test_sample_aos_indices_grid_linear():
    result = sample_aos_indices(T, 0.0, 2.0, 0.5, LINEAR_INTERP)
    assert result[0] == (0, 0, 0.0)
    assert result[1][0] == 0 and result[1][1] == 1 and result[1][2] == pytest.approx(0.5)
    # t=1.0 : frac=0, mais hi=lo+1 (interpolation identité).
    assert result[2][0] == 1 and result[2][2] == 0.0
    assert result[3][0] == 1 and result[3][1] == 2 and result[3][2] == pytest.approx(0.5)
    assert result[-1][0] == 2 and result[-1][2] == 0.0
