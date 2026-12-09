"""
tests/test_matrix
~~~~~~~~~~~~~~~~~
"""

import numpy as np
import pandas as pd
import pytest

from himalayas import Matrix


@pytest.mark.api
def test_matrix_labels_unique():
    """
    Ensures matrix labels are preserved when unique.
    """
    # Build a simple square matrix with unique labels
    df = pd.DataFrame(
        [[1.0, 0.0], [0.0, 1.0]],
        index=["a", "b"],
        columns=["a", "b"],
    )
    matrix = Matrix(df)
    assert matrix.labels.tolist() == ["a", "b"]


@pytest.mark.api
def test_matrix_duplicate_labels_raise():
    """
    Ensures duplicate matrix labels raise a ValueError.

    Raises:
        ValueError: If matrix labels are not unique.
    """
    # Construct a matrix with duplicate row labels
    df = pd.DataFrame(
        [[1.0, 0.0], [0.0, 1.0]],
        index=["a", "a"],
        columns=["x", "y"],
    )
    with pytest.raises(ValueError):
        Matrix(df)


@pytest.mark.api
def test_matrix_rejects_non_numeric_values():
    """
    Ensures Matrix rejects non-numeric values.

    Raises:
        ValueError: If matrix values are not numeric.
    """
    df = pd.DataFrame([["x"], ["y"]], index=["a", "b"], columns=["v"])
    with pytest.raises(ValueError):
        Matrix(df)


@pytest.mark.api
def test_matrix_rejects_empty():
    """
    Ensures empty matrices are rejected.

    Raises:
        ValueError: If the input matrix has zero rows or columns.
    """
    df = pd.DataFrame([], index=[], columns=[])
    with pytest.raises(ValueError):
        Matrix(df)


@pytest.mark.api
@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_matrix_rejects_nonfinite_values(value):
    """
    Ensures nonfinite matrix values are rejected without changing the input.

    Args:
        value (float): Nonfinite value to reject.
    """
    df = pd.DataFrame([[1.0, value], [0.0, 2.0]], index=["a", "b"], columns=["x", "y"])
    original = df.copy()

    with pytest.raises(ValueError, match="Matrix values must be finite"):
        Matrix(df)

    pd.testing.assert_frame_equal(df, original)
