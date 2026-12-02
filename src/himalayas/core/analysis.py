"""
himalayas/core/analysis
~~~~~~~~~~~~~~~~~~~~~~~
"""

from __future__ import annotations

from dataclasses import replace
from typing import Optional, Tuple, Union

import numpy as np

from .annotations import Annotations
from .clustering import cut_linkage, compute_linkage, _resolve_auto_threshold
from .enrichment import run_cluster_hypergeom
from .layout import col_order_from_linkage, compute_col_linkage, compute_col_order
from .matrix import Matrix
from .results import Results


class Analysis:
    """
    Class for orchestrating clustering, enrichment, and layout over a matrix and annotations.
    """

    def __init__(self, matrix: Matrix, annotations: Annotations) -> None:
        """
        Initializes the Analysis instance.

        Args:
            matrix (Matrix): Matrix to analyze.
            annotations (Annotations): Annotations aligned to the matrix.
        """
        self.matrix = matrix
        self.annotations = annotations
        self.clusters = None
        self.layout = None
        self.results = None
        self._cluster_linkage_method = "ward"
        self._cluster_linkage_metric = "euclidean"
        self._cluster_optimal_ordering = False
        self._col_order_cache = {}
        self._col_linkage_cache = {}
        self._row_linkage_cache = {}

    def cluster(
        self,
        linkage_method: str = "ward",
        linkage_metric: str = "euclidean",
        linkage_threshold: Union[float, str] = 0.7,
        *,
        optimal_ordering: bool = False,
        min_cluster_size: int = 1,
        merge_small_clusters: bool = True,
    ) -> Analysis:
        """
        Performs clustering on the analysis matrix.

        Args:
            linkage_method (str): Linkage method for hierarchical clustering. Defaults to "ward".
            linkage_metric (str): Distance metric for hierarchical clustering. Defaults to "euclidean".
            linkage_threshold (Union[float, str]): Distance threshold for cutting the dendrogram,
                or "auto" to automatically select a threshold over raw dendrogram cuts that
                balances silhouette quality with cluster diversity (linkage method and metric
                are not optimized). If `min_cluster_size` > 1 and `merge_small_clusters` is
                False and the selected cut would leave fewer than 2 reportable clusters, falls
                back to the cut maximizing reportable coverage and diversity instead. Defaults
                to 0.7.

        Kwargs:
            optimal_ordering (bool): Whether to optimize leaf ordering in the linkage output.
                Defaults to False.
            min_cluster_size (int): Minimum cluster size floor. By default, clusters below
                this size are merged upward along the dendrogram. Values <= 1 disable the
                floor. See `merge_small_clusters` to preserve small clusters structurally
                while applying the floor at enrichment reporting. Defaults to 1.
            merge_small_clusters (bool): If True (default), merges undersized clusters upward
                along the dendrogram, preserving historical behavior. If False, preserves small
                dendrogram-cut clusters structurally; `min_cluster_size` is still applied, but
                by excluding clusters below it from enrichment reporting rather than merging
                them away. Defaults to True.

        Returns:
            Analysis: The Analysis instance (for method chaining).

        Raises:
            ValueError: If linkage_threshold is a bool, or a string other than "auto". If
                linkage_threshold="auto", also raised when no candidate threshold yields a
                scoreable partition, or when the reportability fallback applies but no
                candidate has at least 2 reportable clusters.
        """
        if isinstance(linkage_threshold, bool) or (
            isinstance(linkage_threshold, str) and linkage_threshold != "auto"
        ):
            raise ValueError(
                f"linkage_threshold must be a float or 'auto'. Received: {linkage_threshold!r}"
            )

        self.results = None
        self.layout = None
        self._cluster_linkage_method = linkage_method
        self._cluster_linkage_metric = linkage_metric
        self._cluster_optimal_ordering = bool(optimal_ordering)
        row_cache_key = (
            self._cluster_linkage_method,
            self._cluster_linkage_metric,
            self._cluster_optimal_ordering,
        )
        linkage_matrix = self._row_linkage_cache.get(row_cache_key)
        if linkage_matrix is None:
            linkage_matrix = compute_linkage(
                self.matrix,
                linkage_method=self._cluster_linkage_method,
                linkage_metric=self._cluster_linkage_metric,
                optimal_ordering=self._cluster_optimal_ordering,
            )
            self._row_linkage_cache[row_cache_key] = linkage_matrix
        if linkage_threshold == "auto":
            linkage_threshold = _resolve_auto_threshold(
                linkage_matrix,
                self.matrix,
                self._cluster_linkage_metric,
                min_cluster_size=min_cluster_size,
                merge_small_clusters=merge_small_clusters,
            )
        self.clusters = cut_linkage(
            linkage_matrix,
            self.matrix.labels,
            linkage_threshold=linkage_threshold,
            min_cluster_size=min_cluster_size,
            merge_small_clusters=merge_small_clusters,
        )
        return self

    def enrich(
        self,
        *,
        min_overlap: int = 1,
        background: Optional[Matrix] = None,
    ) -> Analysis:
        """
        Performs enrichment analysis on the clustered matrix.

        Kwargs:
            min_overlap (int): Minimum required overlap count (k) between a cluster and a term
                for that pair to be tested and included in the results. Pairs with k below this
                threshold are excluded. Defaults to 1. (Separate from `Annotations`'
                `min_term_size`.)
            background (Optional[Matrix]): Background matrix defining enrichment universe.
                Annotation size limits are reapplied to source term memberships in this
                universe, allowing locally excluded terms to qualify in a larger background.
                None inherits the effective background of a Results-created subset when
                available, otherwise uses the current matrix. Pass `background=self.matrix`
                to explicitly select the local universe. Defaults to None.

        Returns:
            Analysis: The Analysis instance (for method chaining).

        Raises:
            RuntimeError: If cluster() has not been called.
        """
        # Validation
        if self.clusters is None:
            raise RuntimeError("cluster() must be called before enrich()")
        self.results = run_cluster_hypergeom(
            self.matrix,
            self.clusters,
            self.annotations,
            min_overlap=min_overlap,
            background=background,
        )
        return self

    def finalize(
        self,
        *,
        col_cluster: bool = False,
        col_dendrogram: bool = False,
        fdr_scope: str = "global",
    ) -> Analysis:
        """
        Finalizes the analysis by computing a layout, attaching context, and adding effect sizes
        and q-values to produce a presentation-ready Results object. This step is required for
        plotting and downstream visualization, but may be skipped if only raw enrichment statistics
        are needed.

        Kwargs:
            col_cluster (bool): Whether to compute column order by clustering. Defaults to False.
            col_dendrogram (bool): Whether to also keep the column linkage on the layout, for
                `Plotter.plot_col_dendrogram`. Requires `col_cluster=True`. Defaults to False.
            fdr_scope (str): BH-FDR correction scope, one of {"global", "per_cluster"};
                "per_cluster" does not control FDR across the full result set. Defaults to "global".

        Returns:
            Analysis: The Analysis instance (for method chaining).

        Raises:
            RuntimeError: If cluster() or enrich() has not been called.
            ValueError: If `col_dendrogram` is True and `col_cluster` is False.
        """
        # Validation
        if self.clusters is None or self.results is None:
            raise RuntimeError("cluster() and enrich() must be called before finalize()")
        if col_dendrogram and not col_cluster:
            raise ValueError("col_dendrogram=True requires col_cluster=True")

        # Resolve column order (and optionally its linkage), then construct finalized Results.
        col_order, col_linkage = self._resolve_col_layout(
            col_cluster=col_cluster,
            col_dendrogram=col_dendrogram,
        )
        self.layout = self.clusters.layout(col_order=col_order)
        if col_linkage is not None:
            self.layout = replace(self.layout, col_linkage=col_linkage)
        self.results = Results(
            self.results.df,
            matrix=self.matrix,
            clusters=self.clusters,
            layout=self.layout,
            parent=self.results.parent,
            background_labels=self.results._background_labels,
            annotation_terms=self.results._annotation_terms,
        )
        self.results = self.results.with_effect_sizes().with_qvalues(method=fdr_scope)

        return self

    def _resolve_col_layout(
        self,
        *,
        col_cluster: bool,
        col_dendrogram: bool,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Resolves the column order, and optionally the column linkage, for the current linkage
        settings. Results are cached per linkage settings.

        Kwargs:
            col_cluster (bool): Whether to cluster columns.
            col_dendrogram (bool): Whether to also return the column linkage.

        Returns:
            Tuple[Optional[np.ndarray], Optional[np.ndarray]]: (column order, column linkage).
                Each is None when not requested; the linkage is also None for fewer than two
                columns.
        """
        if not col_cluster:
            return None, None
        cache_key = (
            self._cluster_linkage_method,
            self._cluster_linkage_metric,
            self._cluster_optimal_ordering,
        )
        if col_dendrogram:
            col_linkage = self._col_linkage_cache.get(cache_key)
            if col_linkage is None:
                col_linkage = compute_col_linkage(
                    self.matrix,
                    linkage_method=self._cluster_linkage_method,
                    linkage_metric=self._cluster_linkage_metric,
                    optimal_ordering=self._cluster_optimal_ordering,
                )
                self._col_linkage_cache[cache_key] = col_linkage
            return col_order_from_linkage(col_linkage, int(self.matrix.df.shape[1])), col_linkage
        cached = self._col_order_cache.get(cache_key)
        if cached is None:
            cached = compute_col_order(
                self.matrix,
                linkage_method=self._cluster_linkage_method,
                linkage_metric=self._cluster_linkage_metric,
                optimal_ordering=self._cluster_optimal_ordering,
            )
            self._col_order_cache[cache_key] = cached
        return cached, None
