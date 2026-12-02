"""
himalayas/core/matrix
~~~~~~~~~~~~~~~~~~~~~
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd


class Matrix:
    """
    Class for holding a validated matrix with labeled rows for clustering and plotting.
    """

    def __init__(self, df: pd.DataFrame, *, axis: str = "rows") -> None:
        """
        Initializes the Matrix instance.

        Args:
            df (pd.DataFrame): Finite numeric input data with labeled rows.

        Kwargs:
            axis (str): Row/column orientation of labels. Defaults to "rows".

        Raises:
            ValueError: If the matrix is empty, labels are not unique, or values are non-numeric
                or nonfinite.
        """
        # Defensive copy: Matrix contents are treated as immutable downstream.
        self.df = df.copy()
        self.values = self.df.values
        self.labels = self.df.index.to_numpy(dtype=object)
        self.axis = axis
        # Only Results-created subsets carry an inherited enrichment universe.
        self._background_labels: Optional[np.ndarray] = None

        self._validate()

    def _validate(self) -> None:
        """
        Validates matrix contents and properties.

        Raises:
            ValueError: If matrix is invalid.
        """
        # Validation
        if self.df.shape[0] == 0 or self.df.shape[1] == 0:
            raise ValueError("Matrix must have at least one row and one column")
        if self.df.index.has_duplicates:
            raise ValueError("Matrix labels must be unique")
        if not np.issubdtype(self.df.values.dtype, np.number):
            raise ValueError("Matrix values must be numeric")
        if not np.isfinite(self.values).all():
            raise ValueError(
                "Matrix values must be finite. Handle missing or infinite values before creating Matrix."
            )
