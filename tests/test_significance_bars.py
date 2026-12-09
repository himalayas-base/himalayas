"""
tests/test_significance_bars
~~~~~~~~~~~~~~~~~~~~~~~~~~~
"""

import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import Normalize

from conftest import use_agg_backend
from himalayas import Results
from himalayas.plot import plot_dendrogram_condensed
from himalayas.plot.renderers.cluster_bar import _scale_cluster_values


@pytest.mark.parametrize("norm", [None, Normalize(0, 20, clip=True)])
def test_zero_scores_have_maximum_bar_intensity(norm):
    """Keeps underflowed p-values strongest without altering raw statistics or missing data."""
    values = np.array([0.0, 1e-320, 0.01, 1.0, np.nan, -0.01, np.inf, 1.1])
    original = values.copy()
    scaled = _scale_cluster_values(values, norm=norm)
    assert scaled[0] == pytest.approx(1.0)
    assert scaled[0] >= scaled[1] > scaled[2] > scaled[3]
    assert np.isnan(scaled[4:]).all()
    np.testing.assert_array_equal(values, original)


@pytest.mark.parametrize("rank_by", ["p", "q"])
@pytest.mark.parametrize("norm", [None, Normalize(0, 20, clip=True)])
def test_condensed_zero_scores_use_maximum_color(toy_results, rank_by, norm):
    """Renders zero p- or q-values at maximum significance without changing enrichment rows."""
    plt = use_agg_backend()
    df = toy_results.df.copy()
    column = "pval" if rank_by == "p" else "qval"
    first = df.cluster.iloc[0]
    df[column] = np.where(df.cluster == first, 0.0, 0.01)
    result = Results(
        df,
        matrix=toy_results.matrix,
        clusters=toy_results.clusters,
        layout=toy_results.cluster_layout(),
    )
    original = result.df.copy(deep=True)
    try:
        plot = plot_dendrogram_condensed(
            result, rank_by=rank_by, sigbar_cmap="viridis", sigbar_norm=norm
        )
        colors = [patch.get_facecolor() for patch in plot.ax_sig.patches]
        assert sum(color == pytest.approx(plt.get_cmap("viridis")(1.0)) for color in colors) == 1
        pd.testing.assert_frame_equal(result.df, original)
    finally:
        plt.close("all")
