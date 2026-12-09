"""
tests/test_enrichment
~~~~~~~~~~~~~~~~~~~~~
"""

import gc
import weakref

import numpy as np
import pandas as pd
import pytest
from scipy.stats import hypergeom

from himalayas import Analysis, Annotations, Matrix
from himalayas.core import run_cluster_hypergeom
from himalayas.core.clustering import cluster
from himalayas.core.enrichment import _count_intersection_sorted


@pytest.mark.api
def test_run_cluster_hypergeom_basic():
    """
    Ensures hypergeometric enrichment returns expected counts.
    """
    # Create a minimal matrix/annotation setup
    df = pd.DataFrame(
        [[0.0], [1.0], [2.0], [3.0]],
        index=["a", "b", "c", "d"],
        columns=["x"],
    )
    matrix = Matrix(df)
    clusters = cluster(matrix, linkage_threshold=100.0)
    annotations = Annotations({"t1": ["a", "b"], "t2": ["c", "d"]}, matrix)
    results = run_cluster_hypergeom(matrix, clusters, annotations)

    assert set(results.df["term"].tolist()) == {"t1", "t2"}
    row_t1 = results.df[results.df["term"] == "t1"].iloc[0]
    assert row_t1["K"] == 2
    assert row_t1["k"] == 2
    assert row_t1["n"] == 4
    assert row_t1["N"] == 4


@pytest.mark.api
def test_merge_small_clusters_false_skips_underpowered_clusters():
    """
    Ensures merge_small_clusters=False excludes clusters smaller than min_cluster_size from
    enrichment reporting, while larger clusters still produce enrichment rows normally.
    """
    df = pd.DataFrame(
        [[0.0], [0.1], [5.0], [5.1], [10.0]],
        index=["a", "b", "c", "d", "e"],
        columns=["x"],
    )
    matrix = Matrix(df)
    clusters = cluster(
        matrix,
        linkage_threshold=0.5,
        min_cluster_size=2,
        merge_small_clusters=False,
    )
    singleton_cid = clusters.label_to_cluster["e"]
    assert clusters.cluster_sizes[singleton_cid] == 1

    annotations = Annotations({"t1": ["a", "b"], "t2": ["c", "d"], "t3": ["e"]}, matrix)
    results = run_cluster_hypergeom(matrix, clusters, annotations)

    # The singleton cluster is excluded entirely; larger clusters still report normally.
    assert singleton_cid not in set(results.df["cluster"].tolist())
    assert set(results.df["term"].tolist()) == {"t1", "t2"}
    assert len(results.df) == 2


@pytest.mark.api
def test_merge_small_clusters_true_keeps_default_enrichment_behavior():
    """
    Ensures the default merge_small_clusters=True does not change enrichment behavior:
    small clusters are merged upward before enrichment ever sees them.
    """
    df = pd.DataFrame(
        [[0.0], [0.1], [5.0], [5.1], [10.0]],
        index=["a", "b", "c", "d", "e"],
        columns=["x"],
    )
    matrix = Matrix(df)
    clusters = cluster(matrix, linkage_threshold=0.5, min_cluster_size=2)
    assert all(sz >= 2 for sz in clusters.cluster_sizes.values())

    annotations = Annotations({"t1": ["a", "b"], "t2": ["c", "d"], "t3": ["e"]}, matrix)
    results = run_cluster_hypergeom(matrix, clusters, annotations)

    # No cluster is small enough to be treated as underpowered; "e" is merged upward.
    assert set(results.df["cluster"].tolist()).issubset(set(clusters.unique_clusters.tolist()))


@pytest.mark.api
def test_run_cluster_hypergeom_empty_rows_schema(toy_matrix):
    """
    Ensures empty enrichments return the expected schema.

    Args:
        toy_matrix (Matrix): Toy matrix fixture.
    """
    clusters = cluster(toy_matrix, linkage_threshold=1.0)
    annotations = Annotations({"t1": ["a", "b", "c", "d"]}, toy_matrix)
    results = run_cluster_hypergeom(
        toy_matrix,
        clusters,
        annotations,
        min_overlap=3,
    )

    assert results.df.empty
    assert results.df.columns.tolist() == ["cluster", "term", "k", "K", "n", "N", "pval"]


@pytest.mark.api
def test_run_cluster_hypergeom_background_mismatch_raises(toy_matrix):
    """
    Ensures background matrix must contain all analysis labels.

    Args:
        toy_matrix (Matrix): Toy matrix fixture.

    Raises:
        ValueError: If background is missing labels from the analysis matrix.
    """
    # Construct a background missing analysis labels to trigger universe validation.
    clusters = cluster(toy_matrix, linkage_threshold=1.0)
    annotations = Annotations({"t1": ["a", "b"]}, toy_matrix)
    background_df = toy_matrix.df.loc[["a", "b"]]
    background = Matrix(background_df)
    with pytest.raises(ValueError):
        run_cluster_hypergeom(
            toy_matrix,
            clusters,
            annotations,
            background=background,
        )


@pytest.mark.api
def test_subset_rebind_respects_global_and_local_universe_counts():
    """
    Ensures subset enrichment keeps global counts with background and local counts
    without background when annotations were rebound to the subset matrix.
    """
    df = pd.DataFrame(
        [
            [0.0, 0.0],
            [0.1, 0.0],
            [0.0, 0.1],
            [0.1, 0.1],
            [10.0, 10.0],
            [10.1, 10.0],
            [10.0, 10.1],
            [10.1, 10.1],
        ],
        index=["a", "b", "c", "d", "e", "f", "g", "h"],
        columns=["x", "y"],
    )
    full = Matrix(df)
    annotations = Annotations({"termX": ["a", "b", "e", "f"]}, full)

    parent = Analysis(full, annotations).cluster(linkage_threshold=1.0).enrich().finalize()
    cid = int(parent.clusters.label_to_cluster["a"])
    parent_row = parent.results.df.query("cluster == @cid and term == 'termX'").iloc[0]

    subset_matrix = parent.results.subset(cluster=cid).matrix
    subset_annotations = annotations.rebind(subset_matrix)
    subset = (
        Analysis(subset_matrix, subset_annotations)
        .cluster(linkage_threshold=10.0)
        .enrich(background=full)
        .finalize()
    )
    subset_row = subset.results.df[subset.results.df["term"] == "termX"].iloc[0]

    assert int(subset_row["k"]) == int(parent_row["k"])
    assert int(subset_row["K"]) == int(parent_row["K"])
    assert int(subset_row["n"]) == int(parent_row["n"])
    assert int(subset_row["N"]) == int(parent_row["N"])
    assert float(subset_row["pval"]) == pytest.approx(float(parent_row["pval"]))
    assert float(subset_row["qval"]) == pytest.approx(float(parent_row["qval"]))
    subset_local = (
        Analysis(subset_matrix, subset_annotations)
        .cluster(linkage_threshold=10.0)
        .enrich(background=subset_matrix)
    )
    subset_local_row = subset_local.results.df[subset_local.results.df["term"] == "termX"].iloc[0]
    assert int(subset_local_row["K"]) == 2
    assert int(subset_local_row["N"]) == 4


@pytest.fixture
def zoom_inputs():
    """
    Provides two parent clusters, source memberships and a larger custom universe.
    """
    matrix = Matrix(
        pd.DataFrame({"x": [0.0, 0.1, 1.0, 1.1, 10.0, 10.1, 11.0, 11.1]}, index=list("abcdefgh"))
    )
    annotations = Annotations({"X": list("abefij"), "Y": list("cdkl")}, matrix)
    background = Matrix(pd.DataFrame({"x": range(12)}, index=list("abcdefghijkl")))
    return matrix, annotations, background


@pytest.mark.api
@pytest.mark.parametrize("custom", [False, True])
@pytest.mark.parametrize("explicit_none", [False, True])
def test_zoom_inherits_background_counts_and_pvalues(zoom_inputs, custom, explicit_none):
    """
    Ensures omitted/None backgrounds inherit the effective universe through nested zooms.
    """
    matrix, annotations, background = zoom_inputs
    parent = (
        Analysis(matrix, annotations)
        .cluster(linkage_threshold=3.0)
        .enrich(background=background if custom else None)
        .finalize()
        .results
    )
    view = parent.subset(parent.clusters.label_to_cluster["a"])
    N, K = (12, 6) if custom else (8, 4)
    for threshold, n in [(100.0, 4), (0.5, 2)]:
        rebound = annotations.rebind(view.matrix)
        analysis = Analysis(view.matrix, rebound).cluster(linkage_threshold=threshold)
        results = (analysis.enrich(background=None) if explicit_none else analysis.enrich()).results
        row = results.df[results.df["term"] == "X"].iloc[0]
        assert (row["N"], row["K"], row["k"], row["n"]) == (N, K, 2, n)
        assert row["pval"] == pytest.approx(hypergeom.sf(1, N, K, n))
    inner = results.subset(results.clusters.label_to_cluster["a"])
    nested = (
        Analysis(inner.matrix, rebound.rebind(inner.matrix))
        .cluster(linkage_threshold=100.0)
        .enrich()
        .results
    )
    row = nested.df[nested.df["term"] == "X"].iloc[0]
    assert (row["N"], row["K"], row["k"], row["n"]) == (N, K, 2, 2)
    assert row["pval"] == pytest.approx(hypergeom.sf(1, N, K, 2))


@pytest.mark.api
def test_zoom_overrides_and_shared_matrix_independence(zoom_inputs):
    """
    Ensures explicit universes override inheritance without affecting other analyses.
    """
    matrix, annotations, background = zoom_inputs
    parent = (
        Analysis(matrix, annotations)
        .cluster(linkage_threshold=3.0)
        .enrich(background=background)
        .results
    )
    local_parent = Analysis(matrix, annotations).cluster(linkage_threshold=3.0).enrich().results
    assert local_parent.df["N"].eq(8).all()
    view = parent.subset(parent.clusters.label_to_cluster["a"])
    rebound = annotations.rebind(view.matrix)
    for override, N, K in [(view.matrix, 4, 2), (matrix, 8, 4), (background, 12, 6), (None, 12, 6)]:
        analysis = Analysis(view.matrix, rebound).cluster(linkage_threshold=100.0)
        results = analysis.enrich(background=override).results
        row = results.df[results.df["term"] == "X"].iloc[0]
        assert (row["N"], row["K"], row["k"], row["n"]) == (N, K, 2, 4)
        assert row["pval"] == pytest.approx(hypergeom.sf(1, N, K, 4))
        # A subsequent zoom inherits this analysis's override, not the matrix's old context.
        child = results.subset(results.clusters.label_to_cluster["a"])
        rerun = (
            Analysis(child.matrix, rebound.rebind(child.matrix))
            .cluster(linkage_threshold=100.0)
            .enrich()
            .results
        )
        pd.testing.assert_frame_equal(rerun.df, results.df)
    bad_background = Matrix(matrix.df.loc[list("ac")])
    with pytest.raises(ValueError, match="must contain all labels"):
        Analysis(view.matrix, rebound).cluster().enrich(background=bad_background)
    assert matrix.labels.tolist() == list("abcdefgh")
    assert background.labels.tolist() == list("abcdefghijkl")


@pytest.mark.api
def test_union_zoom_and_manual_slice_backgrounds(zoom_inputs):
    """
    Ensures union subsets inherit custom backgrounds while manual Matrix copies remain local.
    """
    matrix, annotations, background = zoom_inputs
    parent = (
        Analysis(matrix, annotations)
        .cluster(linkage_threshold=3.0)
        .enrich(background=background)
        .results
    )
    union = parent.subset_clusters(parent.clusters.unique_clusters).matrix
    result = (
        Analysis(union, annotations.rebind(union)).cluster(linkage_threshold=100.0).enrich().results
    )
    row = result.df[result.df["term"] == "X"].iloc[0]
    assert (row["N"], row["K"], row["k"], row["n"]) == (12, 6, 4, 8)
    assert row["pval"] == pytest.approx(hypergeom.sf(3, 12, 6, 8))
    view = parent.subset(parent.clusters.label_to_cluster["a"])
    for manual in [Matrix(view.matrix.df), Matrix(matrix.df.loc[list("abcd")])]:
        result = (
            Analysis(manual, annotations.rebind(manual))
            .cluster(linkage_threshold=100.0)
            .enrich()
            .results
        )
        row = result.df[result.df["term"] == "X"].iloc[0]
        assert (row["N"], row["K"], row["k"], row["n"]) == (4, 2, 2, 4)
        assert row["pval"] == pytest.approx(hypergeom.sf(1, 4, 2, 4))


@pytest.mark.api
@pytest.mark.parametrize(
    "transform",
    [
        "raw",
        "filter",
        "empty_filter",
        "redundancy",
        "effects",
        "q_global",
        "q_per_cluster",
        "finalize",
    ],
)
def test_zoom_background_survives_results_transformations(zoom_inputs, transform):
    """
    Ensures result transformations preserve the effective custom universe for subsetting.
    """
    matrix, annotations, background = zoom_inputs
    analysis = (
        Analysis(matrix, annotations).cluster(linkage_threshold=3.0).enrich(background=background)
    )
    result = analysis.results
    if transform == "filter":
        result = result.filter("k >= 1")
    elif transform == "empty_filter":
        result = result.filter("k < 0")
    elif transform == "redundancy":
        result = result.drop_redundant(annotations)
    elif transform == "effects":
        result = result.with_effect_sizes()
    elif transform.startswith("q_"):
        result = result.with_qvalues(method=transform[2:])
    elif transform == "finalize":
        result = analysis.finalize().results
    view = result.subset(result.clusters.label_to_cluster["a"])
    zoom = (
        Analysis(view.matrix, annotations.rebind(view.matrix))
        .cluster(linkage_threshold=100.0)
        .enrich()
        .results
    )
    row = zoom.df[zoom.df["term"] == "X"].iloc[0]
    assert (row["N"], row["K"], row["k"], row["n"]) == (12, 6, 2, 4)
    assert row["pval"] == pytest.approx(hypergeom.sf(1, 12, 6, 4))


@pytest.mark.api
@pytest.mark.parametrize("min_overlap", [3, 100])
def test_empty_enrichment_keeps_background_for_zoom(zoom_inputs, min_overlap):
    """
    Ensures both empty enrichment return paths preserve the universe through finalize.
    """
    matrix, annotations, background = zoom_inputs
    parent = (
        Analysis(matrix, annotations)
        .cluster(linkage_threshold=3.0)
        .enrich(background=background, min_overlap=min_overlap)
        .finalize()
        .results
    )
    assert parent.df.empty
    view = parent.subset(parent.clusters.label_to_cluster["a"])
    result = (
        Analysis(view.matrix, annotations.rebind(view.matrix))
        .cluster(linkage_threshold=100.0)
        .enrich()
        .results
    )
    assert result.df["N"].eq(12).all()
    assert not result.df.empty


@pytest.mark.api
def test_inherited_universe_resolves_source_terms_and_size_limits(zoom_inputs):
    """
    Ensures inherited and explicit universes apply identical source-term size filtering.
    """
    matrix, annotations, _ = zoom_inputs
    parent = Analysis(matrix, annotations).cluster(linkage_threshold=3.0).enrich().results
    view = parent.subset(parent.clusters.label_to_cluster["a"])
    mapping = {"kept": list("ab"), "small": ["a"], "global": list("aef"), "expanded": list("abef")}
    local_annotations = Annotations(mapping, view.matrix, min_term_size=2, max_term_size=3)
    analysis = Analysis(view.matrix, local_annotations).cluster(linkage_threshold=100.0)
    inherited = analysis.enrich().results
    explicit = analysis.enrich(background=matrix).results
    pd.testing.assert_frame_equal(inherited.df, explicit.df)
    assert set(inherited.df["term"]) == {"kept", "global"}
    local = analysis.enrich(background=view.matrix).results
    assert set(local.df["term"]) == {"kept", "expanded"}
    # Rebind still starts from visible candidates, rather than resurrecting hidden ones.
    rebound = local_annotations.rebind(view.matrix)
    selected = Analysis(view.matrix, rebound).cluster(linkage_threshold=100.0).enrich().results
    assert set(selected.df["term"]) == {"kept"}


@pytest.mark.api
def test_shared_zoom_background_does_not_pool_bh(zoom_inputs):
    """
    Ensures shared population counts do not combine independent BH correction families.
    """
    matrix, annotations, _ = zoom_inputs
    parent = (
        Analysis(matrix, annotations).cluster(linkage_threshold=3.0).enrich().finalize().results
    )
    cid = parent.clusters.label_to_cluster["a"]
    view = parent.subset(cid)
    child = (
        Analysis(view.matrix, annotations.rebind(view.matrix))
        .cluster(linkage_threshold=100.0)
        .enrich()
        .finalize()
        .results
    )
    before = parent.df[(parent.df["cluster"] == cid) & (parent.df["term"] == "Y")].iloc[0]
    after = child.df[child.df["term"] == "Y"].iloc[0]
    assert after["pval"] == pytest.approx(before["pval"])
    assert before["qval"] == pytest.approx(before["pval"] * 3)
    assert after["qval"] == pytest.approx(after["pval"] * 2)
    assert after["qval"] != before["qval"]


@pytest.mark.api
def test_zoom_universe_snapshot_does_not_retain_parent_results(zoom_inputs):
    """
    Ensures a zoom matrix retains labels without retaining a parent Results chain.
    """
    matrix, annotations, background = zoom_inputs
    # The mutation below needs an owned array; pandas may expose a read-only view.
    background.labels = background.labels.copy()
    parent = (
        Analysis(matrix, annotations)
        .cluster(linkage_threshold=3.0)
        .enrich(background=background)
        .finalize()
        .results
    )
    parent_ref = weakref.ref(parent)
    view = parent.subset(parent.clusters.label_to_cluster["a"])
    zoom_matrix = view.matrix
    del parent, view
    gc.collect()
    assert parent_ref() is None
    # Changing the original background's label array cannot alter the saved universe.
    background.labels[0] = "changed"
    result = (
        Analysis(zoom_matrix, annotations.rebind(zoom_matrix))
        .cluster(linkage_threshold=100.0)
        .enrich()
        .results
    )
    row = result.df[result.df["term"] == "X"].iloc[0]
    assert (row["N"], row["K"], row["k"], row["n"]) == (12, 6, 2, 4)


@pytest.mark.api
def test_pval_matches_hypergeom_sf():
    """
    Ensures reported p-values are mathematically correct against scipy.stats.hypergeom.sf.
    """
    df = pd.DataFrame(
        [[0.0], [0.1], [0.2], [10.0], [10.1], [10.2]],
        index=["a", "b", "c", "d", "e", "f"],
        columns=["x"],
    )
    matrix = Matrix(df)
    clusters = cluster(matrix, linkage_threshold=1.0)
    annotations = Annotations({"termA": ["a", "b"]}, matrix)
    results = run_cluster_hypergeom(matrix, clusters, annotations)

    row = results.df[results.df["term"] == "termA"].iloc[0]
    k, K, n, N = int(row["k"]), int(row["K"]), int(row["n"]), int(row["N"])
    expected_pval = float(hypergeom.sf(k - 1, N, K, n))
    assert float(row["pval"]) == pytest.approx(expected_pval)


@pytest.mark.api
def test_count_intersection_sorted_correctness():
    """
    Ensures _count_intersection_sorted matches numpy intersect1d for all edge cases.
    """
    cases = [
        ([], []),
        ([0, 1, 2], [3, 4, 5]),
        ([0, 1, 2], [0, 1, 2]),
        ([0, 1, 3], [1, 2, 3]),
        ([], [0, 1]),
        ([0], [0]),
    ]
    for a_list, b_list in cases:
        a = np.array(a_list, dtype=np.int32)
        b = np.array(b_list, dtype=np.int32)
        expected = len(np.intersect1d(a, b))
        assert _count_intersection_sorted(a, b) == expected, f"failed for {a_list} ∩ {b_list}"


@pytest.mark.api
def test_background_matrix_expands_N_and_K():
    """
    Ensures a valid background matrix larger than the analysis matrix sets N and K
    to background-universe sizes, not analysis-matrix sizes.
    """
    analysis_df = pd.DataFrame(
        [[0.0], [0.1], [5.0], [5.1]],
        index=["a", "b", "c", "d"],
        columns=["x"],
    )
    bg_df = pd.DataFrame(
        [[0.0], [0.1], [5.0], [5.1], [9.0], [9.1], [9.2], [9.3]],
        index=["a", "b", "c", "d", "e", "f", "g", "h"],
        columns=["x"],
    )
    matrix = Matrix(analysis_df)
    background = Matrix(bg_df)
    # Term covers 2 analysis labels + 2 background-only labels.
    annotations = Annotations({"termA": ["a", "b", "e", "f"]}, matrix)
    clusters = cluster(matrix, linkage_threshold=100.0)

    results = run_cluster_hypergeom(matrix, clusters, annotations, background=background)

    row = results.df[results.df["term"] == "termA"].iloc[0]
    assert int(row["N"]) == 8
    assert int(row["K"]) == 4


@pytest.mark.api
def test_repeated_rebind_preserves_source_counts_and_visible_terms():
    """
    Ensures repeated zooms preserve global memberships without reviving hidden terms.
    """
    full = Matrix(pd.DataFrame({"x": range(8)}, index=list("abcdefgh")))
    matrix = Matrix(full.df.loc[list("abcd")])
    annotations = Annotations(
        {"target": list("abef"), "dropped": list("cdgh")}, matrix
    )
    for labels in ["abc", "ab"]:
        matrix = Matrix(matrix.df.loc[list(labels)])
        annotations = annotations.rebind(matrix)
        assert annotations.term_to_labels == {"target": {"a", "b"}}
        clusters = cluster(matrix, linkage_threshold=100.0)
        for background, N, K in [(full, 8, 4), (None, len(labels), 2)]:
            results = run_cluster_hypergeom(
                matrix, clusters, annotations, background=background
            )
            expected_terms = (
                {"target", "dropped"} if background is full and labels == "abc" else {"target"}
            )
            assert set(results.df["term"]) == expected_terms
            row = results.df[results.df["term"] == "target"].iloc[0]
            assert (row["N"], row["K"], row["k"], row["n"]) == (N, K, 2, len(labels))
            assert row["pval"] == pytest.approx(hypergeom.sf(1, N, K, len(labels)))


@pytest.mark.api
def test_explicit_background_applies_term_size_limits_in_selected_universe():
    """
    Ensures both size bounds apply to background counts, including global zooms.
    """
    full = Matrix(pd.DataFrame({"x": range(8)}, index=list("abcdefgh")))
    matrix = Matrix(full.df.loc[list("abcd")])
    annotations = Annotations(
        {
            "small": ["a"],
            "kept": list("ab"),
            "large": list("abc"),
            "global": list("aef"),
            "expanded": list("abef"),
        },
        matrix,
        min_term_size=2,
        max_term_size=3,
    )
    clusters = cluster(matrix, linkage_threshold=100.0)
    local = run_cluster_hypergeom(matrix, clusters, annotations)
    explicit = run_cluster_hypergeom(matrix, clusters, annotations, background=matrix)
    pd.testing.assert_frame_equal(local.df, explicit.df)
    global_results = run_cluster_hypergeom(matrix, clusters, annotations, background=full)
    assert set(global_results.df["term"]) == {"kept", "large", "global"}
    row = global_results.df[global_results.df["term"] == "global"].iloc[0]
    assert (row["N"], row["K"], row["k"], row["n"]) == (8, 3, 1, 4)
    assert row["pval"] == pytest.approx(hypergeom.sf(0, 8, 3, 4))


@pytest.mark.api
def test_explicit_same_background_does_not_revive_large_terms():
    """
    Ensures an explicit analysis matrix does not bypass the maximum term size.
    """
    matrix = Matrix(pd.DataFrame({"x": range(4)}, index=list("abcd")))
    annotations = Annotations(
        {"kept": list("ab"), "large": list("abc")}, matrix, max_term_size=2
    )
    clusters = cluster(matrix, linkage_threshold=100.0)
    local = run_cluster_hypergeom(matrix, clusters, annotations)
    explicit = run_cluster_hypergeom(matrix, clusters, annotations, background=matrix)
    pd.testing.assert_frame_equal(local.df, explicit.df)


@pytest.mark.api
def test_subset_background_must_cover_all_subset_labels():
    """
    Ensures subset + background enrichment validates that the background covers
    the full subset matrix label universe.
    """
    df = pd.DataFrame(
        [[0.0, 0.0], [0.1, 0.0], [10.0, 10.0], [10.1, 10.0]],
        index=["a", "b", "c", "d"],
        columns=["x", "y"],
    )
    full = Matrix(df)
    annotations = Annotations({"termX": ["a", "b", "c"]}, full)

    subset_matrix = Matrix(full.df.loc[["a", "b"]])
    subset_annotations = annotations.rebind(subset_matrix)
    background_missing_label = Matrix(full.df.loc[["a", "c", "d"]])

    with pytest.raises(ValueError):
        (
            Analysis(subset_matrix, subset_annotations)
            .cluster(linkage_threshold=1.0)
            .enrich(background=background_missing_label)
        )
