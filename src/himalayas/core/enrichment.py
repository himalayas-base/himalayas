"""
himalayas/core/enrichment
~~~~~~~~~~~~~~~~~~~~~~~~~
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import hypergeom

from .annotations import Annotations
from .clustering import Clusters
from .matrix import Matrix
from .results import Results


def _encode_label_indices(labels: np.ndarray) -> Dict[Any, int]:
    """
    Maps label to dense integer index for fast set operations.

    Args:
        labels (np.ndarray): Array of unique labels.

    Returns:
        Dict[Any, int]: Mapping from label to integer index.
    """
    # Labels are validated to be unique already.
    return {lab: i for i, lab in enumerate(labels.tolist())}


def _count_intersection_sorted(a: np.ndarray, b: np.ndarray) -> int:
    """
    Counts intersection size between two sorted, unique int arrays (two-pointer, no allocations).

    Args:
        a (np.ndarray): First sorted array of integers.
        b (np.ndarray): Second sorted array of integers.

    Returns:
        int: Size of the intersection between a and b.
    """
    # Initialize pointers and count.
    i = 0
    j = 0
    na = int(a.size)
    nb = int(b.size)
    c = 0
    # Two-pointer scan
    while i < na and j < nb:
        av = int(a[i])
        bv = int(b[j])
        if av == bv:
            c += 1
            i += 1
            j += 1
        elif av < bv:
            i += 1
        else:
            j += 1

    return c


def _validate_background(
    matrix: Matrix, background_labels: Optional[np.ndarray]
) -> Tuple[np.ndarray, int]:
    """
    Validates universe coverage and determines universe labels and size.

    Args:
        matrix (Matrix): Analysis matrix.
        background_labels (Optional[np.ndarray]): Explicit or inherited universe labels.
            None uses the analysis matrix labels.

    Returns:
        Tuple[np.ndarray, int]: Background labels and universe size N.

    Raises:
        ValueError: If background matrix does not contain all analysis matrix labels.
    """
    # Resolve universe labels and validate background coverage.
    bg_labels = background_labels if background_labels is not None else matrix.labels
    N = int(bg_labels.shape[0])
    if background_labels is not None:
        if not set(matrix.labels).issubset(set(bg_labels)):
            raise ValueError(
                "background matrix must contain all labels present in the analysis matrix"
            )
    # Validation
    if N == 0:
        raise ValueError("Enrichment universe is empty (N=0)")

    return bg_labels, N


def _encode_terms(
    term_to_labels: Dict[str, Any], label_to_idx: Dict[Any, int], *, min_overlap: int
) -> List[Tuple[str, np.ndarray, int]]:
    """
    Pre-encodes term label sets as sorted unique int arrays.

    Args:
        term_to_labels (Dict[str, Any]): Mapping of term IDs to label collections already
            intersected to the target universe.
        label_to_idx (Dict[Any, int]): Mapping from label to integer index.

    Kwargs:
        min_overlap (int): Minimum overlap (k) to report.

    Returns:
        List[Tuple[str, np.ndarray, int]]: List of tuples (term, idx_array, K).
    """
    term_items: List[Tuple[str, np.ndarray, int]] = []  # (term, idx_array, K).
    for term, term_labels in term_to_labels.items():
        # term_labels are intersected with the selected universe before encoding.
        idx = np.fromiter(
            (label_to_idx[label] for label in term_labels),
            dtype=np.int32,
        )
        idx.sort()
        # De-dup defensively (should already be unique).
        if idx.size > 1:
            idx = np.unique(idx)
        K = int(idx.size)
        if K < int(min_overlap):
            continue
        term_items.append((term, idx, K))
    return term_items


def _encode_clusters(
    clusters: Clusters, label_to_idx: Dict[Any, int], *, min_overlap: int
) -> Dict[int, Tuple[np.ndarray, int]]:
    """
    Pre-encodes clusters as sorted unique int arrays. When `clusters.merge_small_clusters` is
    False, clusters smaller than `clusters.min_cluster_size` are treated as underpowered for
    enrichment and skipped: they were preserved structurally rather than merged upward, so they
    remain real dendrogram branches but are excluded from enrichment testing here.

    Args:
        clusters (Clusters): Clustering results aligned to the matrix.
        label_to_idx (Dict[Any, int]): Mapping from label to integer index.

    Kwargs:
        min_overlap (int): Minimum overlap (k) to report.

    Returns:
        Dict[int, Tuple[np.ndarray, int]]: Mapping cluster_id → (cidx, n).

    Raises:
        RuntimeError: If a cluster has zero label indices after validation.
    """
    cluster_dict: Dict[int, Tuple[np.ndarray, int]] = {}
    cluster_ids = clusters.unique_clusters
    skip_underpowered = not clusters.merge_small_clusters
    # Encode each cluster as a sorted index array.
    for cid in cluster_ids:
        cid_int = int(cid)
        cluster_labels = clusters.cluster_to_labels[cid_int]
        n = int(clusters.cluster_sizes[cid_int])
        if n <= 0 or n < int(min_overlap):
            continue
        if skip_underpowered and n < int(clusters.min_cluster_size):
            continue

        # Build and de-duplicate cluster index list.
        cidx = np.fromiter(
            (label_to_idx[label] for label in cluster_labels),
            dtype=np.int32,
        )
        cidx.sort()
        if cidx.size > 1:
            cidx = np.unique(cidx)
        # Validation
        if cidx.size == 0:
            raise RuntimeError("Cluster with zero label indices encountered after validation")

        cluster_dict[cid_int] = (cidx, n)

    return cluster_dict


def run_cluster_hypergeom(
    matrix: Matrix,
    clusters: Clusters,
    annotations: Annotations,
    *,
    min_overlap: int = 1,
    background: Optional[Matrix] = None,
) -> Results:
    """
    Performs cluster-by-term enrichment using the hypergeometric test. An explicit `background`
    overrides the inherited universe of a Results-created subset. Without either, the universe
    defaults to the analysis matrix.

    Args:
        matrix (Matrix): Analysis matrix.
        clusters (Clusters): Clustering results aligned to the matrix.
        annotations (Annotations): Annotations aligned to the matrix.

    Kwargs:
        min_overlap (int): Minimum required overlap count (k) between a cluster and a term for
            that pair to be tested and included in the results. Pairs with k below this
            threshold are excluded. Defaults to 1. (Separate from `Annotations`'
            `min_term_size`.)
        background (Optional[Matrix]): Background matrix defining enrichment universe. Annotation
            size limits are applied to source term memberships in this universe; terms excluded
            locally may qualify globally. Supplying the analysis matrix preserves its size
            filtering for a local analysis. None inherits the background of a Results-created
            subset when available, otherwise uses the current matrix. Pass the analysis matrix
            explicitly to select a local universe. Defaults to None.

    Returns:
        Results: Enrichment results with the following columns: cluster, term, k, K, n, N, pval

    Raises:
        ValueError: If background matrix does not contain all analysis matrix labels.
    """
    result_columns = ["cluster", "term", "k", "K", "n", "N", "pval"]
    # Resolve once so counts and annotation filtering use the same effective universe.
    background_labels = background.labels if background is not None else matrix._background_labels
    bg_labels, N = _validate_background(matrix, background_labels)
    label_to_idx = _encode_label_indices(bg_labels)
    term_to_labels = (
        annotations.term_to_labels
        if background_labels is None
        else annotations.labels_for_universe(bg_labels.tolist(), filter_sizes=True)
    )
    term_items = _encode_terms(term_to_labels, label_to_idx, min_overlap=min_overlap)
    # Early exit if no terms pass filtering.
    if not term_items:
        return Results(
            pd.DataFrame(columns=result_columns),
            matrix=matrix,
            clusters=clusters,
            background_labels=bg_labels,
            annotation_terms=term_to_labels,
        )

    # Encode clusters as index arrays.
    cluster_dict = _encode_clusters(clusters, label_to_idx, min_overlap=min_overlap)
    rows: List[Dict[str, Any]] = []
    for cid_int, (cidx, n) in cluster_dict.items():
        # Cache hypergeom.sf for this cluster (N and n fixed).
        sf_cache: Dict[Tuple[int, int], float] = {}
        # Test all terms.
        for term, tidx, K in term_items:
            # Fast intersection size; skip if below min_overlap.
            k = _count_intersection_sorted(cidx, tidx)
            if k < int(min_overlap):
                continue
            # Compute p-value with caching.
            key = (K, k)
            pval = sf_cache.get(key)
            if pval is None:
                # P(X >= k) under Hypergeom(N population, K successes, n draws).
                pval = float(hypergeom.sf(k - 1, N, K, n))
                sf_cache[key] = pval
            # Record result row.
            rows.append(
                {
                    "cluster": cid_int,
                    "term": term,
                    "k": int(k),
                    "K": int(K),
                    "n": int(n),
                    "N": int(N),
                    "pval": pval,
                }
            )

    # Assemble results DataFrame.
    df = pd.DataFrame(rows, columns=result_columns)
    if not df.empty:
        df = df.sort_values(["pval", "cluster", "term"], kind="mergesort").reset_index(drop=True)
        # Reduce memory footprint (safe downcasts for typical biology sizes).
        # Use int32 universally if you anticipate >32767 labels/terms.
        df = df.astype(
            {
                "cluster": "int32",
                "k": "int32",
                "K": "int32",
                "n": "int32",
                "N": "int32",
                "pval": "float64",
            }
        )

    return Results(
        df,
        matrix=matrix,
        clusters=clusters,
        background_labels=bg_labels,
        annotation_terms=term_to_labels,
    )
