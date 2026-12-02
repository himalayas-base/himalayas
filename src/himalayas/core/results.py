"""
himalayas/core/results
~~~~~~~~~~~~~~~~~~~~~~
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Hashable
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from .clustering import Clusters
from .layout import ClusterLayout
from .matrix import Matrix

if TYPE_CHECKING:
    from .annotations import Annotations

_TERM_FIELD = "term"
_CLUSTER_FIELD = "cluster"
_TERM_NAME_FIELD = "term_name"
_CLUSTER_LABEL_OUTPUT_FIELDS = ["cluster", "label", "pval", "qval", "score", "n", "term", "fe"]


def _summarize_terms(
    words: Iterable[str],
    weights: Optional[Iterable[float]] = None,
    *,
    max_words: int = 6,
) -> str:
    """
    Compresses term phrases into a short representative label.
    Uses NLTK tokenization/stopwords/lemmatization when available and falls back to regex
    tokenization otherwise.

    Args:
        words (Iterable[str]): Term phrases.
        weights (Optional[Iterable[float]]): Optional term weights. Defaults to None.

    Kwargs:
        max_words (int): Maximum number of tokens in the output. Defaults to 6.

    Returns:
        str: Space-separated representative label.

    Raises:
        ValueError: If weights length does not match words length.
    """
    # Align optional weights to terms and validate equal lengths.
    counts = Counter()
    words_iter = list(words)
    if weights is None:
        weights = [1.0] * len(words_iter)
    else:
        weights = list(weights)
        if len(weights) != len(words_iter):
            raise ValueError("weights length must match words length")

    # Prefer richer NLTK normalization; fallback to regex-only tokenization.
    try:
        from nltk.corpus import stopwords
        from nltk.stem import WordNetLemmatizer
        from nltk.tokenize import word_tokenize

        stop_words = set(stopwords.words("english"))
        lemmatizer = WordNetLemmatizer()

        def tokenize(text: str) -> List[str]:
            return word_tokenize(text)

        def normalize(tok: str) -> Optional[str]:
            tok = re.sub(r"[^\w\-]", "", tok.lower())
            if not tok or tok in stop_words:
                return None
            return lemmatizer.lemmatize(tok)

    # Keep labeling usable even when NLTK or corpora are unavailable.
    except (ImportError, LookupError):

        def tokenize(text: str) -> List[str]:
            return re.split(r"\s+", text)

        def normalize(tok: str) -> Optional[str]:
            tok = re.sub(r"[^\w\-]", "", tok.lower())
            return tok or None

    # Aggregate weighted token frequencies across all phrases.
    for phrase, weight in zip(words_iter, weights):
        for token in tokenize(str(phrase)):
            token = normalize(token)
            if token is None:
                continue
            counts[token] += weight

    # Return a stable placeholder when no usable tokens remain.
    if not counts:
        return "N/A"

    top_tokens = [tok for tok, _ in counts.most_common(max_words)]
    return " ".join(top_tokens)


def _cluster_size_from_rows(sub: pd.DataFrame) -> Optional[int]:
    """
    Resolves cluster size from enrichment rows when available.

    Args:
        sub (pd.DataFrame): Per-cluster subset.

    Returns:
        Optional[int]: Cluster size, if available.
    """
    if "n" not in sub.columns:
        return None
    n_vals = sub["n"].dropna()
    if n_vals.empty:
        return None
    try:
        return int(n_vals.iloc[0])
    except (TypeError, ValueError):
        return None


def _as_optional_float(value: Any) -> Optional[float]:
    """
    Converts a scalar value to float when present and numeric.

    Args:
        value (Any): Input scalar.

    Returns:
        Optional[float]: Parsed float or None when missing/non-numeric.
    """
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except TypeError:
        pass
    except ValueError:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _resolve_rank_spec(
    *,
    rank_by: str = "p",
) -> str:
    """
    Resolves the score column used for ranking cluster terms.

    Kwargs:
        rank_by (str): Semantic ranking target, one of {"p", "q"}.
            Defaults to "p".

    Returns:
        str: Score column name ("pval" or "qval") for ranking.

    Raises:
        ValueError: If rank_by is unsupported.
    """
    if rank_by not in {"p", "q"}:
        raise ValueError("rank_by must be one of {'p', 'q'}")
    return "pval" if rank_by == "p" else "qval"


def _jaccard(a: Set[Any], b: Set[Any]) -> float:
    """
    Computes the Jaccard index of two sets.

    Args:
        a (Set[Any]): First set.
        b (Set[Any]): Second set.

    Returns:
        float: Size of the intersection over the size of the union (0.0 when both are empty).
    """
    union = len(a | b)
    return len(a & b) / union if union else 0.0


def _select_distinct_rows(
    ranked: pd.DataFrame,
    members: Dict[str, Set[Any]],
    *,
    jaccard: float,
) -> Set[Hashable]:
    """
    Selects the rows to keep, walking from most to least significant. A row is dropped when a row
    already kept in its cluster has a Jaccard index with it that is above zero and at least
    `jaccard`.

    Args:
        ranked (pd.DataFrame): Results rows ordered from most to least significant.
        members (Dict[str, Set[Any]]): Term to member labels.

    Kwargs:
        jaccard (float): Jaccard index from which a term counts as a repeat.

    Returns:
        Set[Hashable]: Index labels of the rows to keep.
    """
    kept: Set[Hashable] = set()
    kept_terms: Dict[Any, List[str]] = {}
    for idx, cid, term in zip(ranked.index, ranked[_CLUSTER_FIELD], ranked[_TERM_FIELD]):
        # Compare against the terms already kept in the same cluster.
        repeats = any(
            0.0 < _jaccard(members[term], members[other]) >= jaccard
            for other in kept_terms.get(cid, [])
        )
        if not repeats:
            kept.add(idx)
            kept_terms.setdefault(cid, []).append(term)
    return kept


def _select_best_term_index(
    sub: pd.DataFrame,
    *,
    score_col: str,
) -> Hashable:
    """
    Selects a deterministic best-row index for a per-cluster term subset.
    Ranking priority:
      1) selected score column (pval or qval)
      2) p-value (when present)
      3) term id lexical order

    Args:
        sub (pd.DataFrame): Per-cluster subset.

    Kwargs:
        score_col (str): Primary score column name.

    Returns:
        Hashable: Row index label for the selected representative term.
    """
    # Normalize score keys to numeric so invalid values are pushed to the end.
    order = pd.DataFrame(index=sub.index)
    order["_score"] = pd.to_numeric(sub[score_col], errors="coerce")
    if "pval" in sub.columns:
        order["_pval"] = pd.to_numeric(sub["pval"], errors="coerce")
    else:
        order["_pval"] = np.nan
    # Add a stable lexical tie-breaker when numeric keys are identical.
    order["_term"] = sub[_TERM_FIELD].astype(str)
    ordered = order.sort_values(
        by=["_score", "_pval", "_term"],
        kind="mergesort",
        na_position="last",
    )
    return ordered.index[0]


class Results:
    """
    Class for holding analysis results and attached context for plotting or subsetting.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        *,
        matrix: Optional[Matrix] = None,
        clusters: Optional[Clusters] = None,
        layout: Optional[ClusterLayout] = None,
        parent: Optional[Results] = None,
        background_labels: Optional[np.ndarray] = None,
    ) -> None:
        """
        Initializes the Results instance.

        Args:
            df (pd.DataFrame): Results table.

        Kwargs:
            matrix (Optional[Matrix]): Matrix associated with these results. Defaults to None.
            clusters (Optional[Clusters]): Clusters associated with these results. Defaults to None.
            layout (Optional[ClusterLayout]): Cached layout for plotting. Defaults to None.
            parent (Optional[Results]): Parent results for provenance. Defaults to None.
            background_labels (Optional[np.ndarray]): Effective enrichment universe labels.
                Defaults to the matrix's inherited universe, or its own labels.
        """
        self.df = df
        self.matrix = matrix
        self.clusters = clusters
        self.parent = parent
        self._layout = layout
        if background_labels is None and matrix is not None:
            background_labels = matrix._background_labels
            if background_labels is None:
                background_labels = matrix.labels
        # A label snapshot preserves the universe without retaining a parent analysis.
        self._background_labels = (
            background_labels.copy() if background_labels is not None else None
        )

    def filter(self, expr, **kwargs) -> Results:
        """
        Returns a Results object filtered by a DataFrame query expression.

        Args:
            expr (str): DataFrame query expression.

        Kwargs:
            **kwargs: Additional keyword arguments for pd.DataFrame.query. Defaults to {}.

        Returns:
            Results: New Results object with filtered DataFrame.
        """
        filtered_df = self.df.query(expr, **kwargs)
        return Results(
            filtered_df,
            matrix=self.matrix,
            clusters=self.clusters,
            layout=self._layout,
            parent=self,
            background_labels=self._background_labels,
        )

    def drop_redundant(
        self,
        annotations: Annotations,
        *,
        jaccard: float = 0.5,
        rank_by: str = "p",
    ) -> Results:
        """
        Returns a Results object without near-duplicate terms. Within each cluster, rows are
        walked from most to least significant, and a term is dropped when a term already kept in
        that cluster shares at least `jaccard` of its labels (Jaccard index over the terms' labels
        in the matrix). Enrichment statistics are not recomputed.

        Args:
            annotations (Annotations): Annotations that define each term's labels.

        Kwargs:
            jaccard (float): Jaccard index, between 0 and 1, from which a term counts as a repeat
                of a more significant one. Defaults to 0.5.
            rank_by (str): Statistic that orders terms, one of {"p", "q"}. Ties break by p-value,
                then term. Defaults to "p".

        Returns:
            Results: New Results object with the distinct rows, in their original order.

        Raises:
            KeyError: If required columns are missing.
            ValueError: If jaccard is outside [0, 1], if the matrix is not attached, or if a
                term is not in `annotations`.
        """
        # Validation
        if not 0.0 <= jaccard <= 1.0:
            raise ValueError("jaccard must be between 0 and 1")
        if self.matrix is None:
            raise ValueError("Results must have matrix to drop redundant terms")
        for column in (_CLUSTER_FIELD, _TERM_FIELD):
            if column not in self.df.columns:
                raise KeyError(f"Missing column: {column}")
        score_col = _resolve_rank_spec(rank_by=rank_by)
        if score_col not in self.df.columns:
            raise KeyError(f"Missing column required for rank_by={rank_by!r}: {score_col}")
        members = annotations.labels_for_universe(self.matrix.labels)
        unknown = set(self.df[_TERM_FIELD]) - set(members)
        if unknown:
            raise ValueError(f"Terms not found in annotations: {sorted(unknown)[:5]}")

        # Order by significance, then keep the distinct rows in the original order.
        sort_cols = [score_col]
        sort_cols += [c for c in ("pval", _TERM_FIELD) if c in self.df.columns and c != score_col]
        ranked = self.df.sort_values(sort_cols, kind="mergesort")
        kept = _select_distinct_rows(ranked, members, jaccard=jaccard)
        return Results(
            self.df[self.df.index.isin(kept)],
            matrix=self.matrix,
            clusters=self.clusters,
            layout=self._layout,
            parent=self,
            background_labels=self._background_labels,
        )

    def _subset_from_labels(self, labels: Iterable[Hashable]) -> Results:
        """
        Returns a subset Results view from an explicit row-label collection.

        Args:
            labels (Iterable[Hashable]): Row labels to retain in the subset matrix.

        Returns:
            Results: New Results object with subset matrix attached.

        Raises:
            ValueError: If matrix is not attached.
        """
        # Validation
        if self.matrix is None:
            raise ValueError("Results must have matrix to subset")

        # Subset rows by label while preserving matrix row order.
        label_list = list(labels)
        df_sub = self.matrix.df.loc[label_list]
        sub_matrix = Matrix(
            df_sub,
            axis=self.matrix.axis,
        )
        sub_matrix._background_labels = (
            self._background_labels.copy()
            if self._background_labels is not None
            else self.matrix.labels.copy()
        )
        return Results(
            df=pd.DataFrame(),
            matrix=sub_matrix,
            clusters=None,
            layout=None,
            parent=self,
            background_labels=self._background_labels,
        )

    def subset(
        self,
        cluster: int,
    ) -> Results:
        """
        Returns a Results object restricted to a single cluster. The subset matrix inherits
        the effective enrichment universe for subsequent analyses.

        Args:
            cluster (int): Cluster id to subset.

        Returns:
            Results: New Results object restricted to the cluster.

        Raises:
            ValueError: If matrix or clusters are not attached.
            KeyError: If the cluster id is not found.
        """
        return self.subset_clusters([cluster])

    def subset_clusters(
        self,
        clusters: Iterable[int],
    ) -> Results:
        """
        Returns a Results object restricted to the union of one or more clusters. The subset
        matrix inherits the effective enrichment universe for subsequent analyses.

        Args:
            clusters (Iterable[int]): Cluster ids to subset.

        Returns:
            Results: New Results object restricted to the selected clusters.

        Raises:
            ValueError: If matrix or clusters are not attached, or if no cluster ids
                are provided.
            KeyError: If one or more cluster ids are not found.
        """
        # Validation
        if self.matrix is None or self.clusters is None:
            raise ValueError("Results must have matrix and clusters to subset")

        # Deduplicate cluster ids while preserving order.
        cluster_ids: List[int] = []
        seen: Set[int] = set()
        for cid in clusters:
            cid_int = int(cid)
            if cid_int in seen:
                continue
            seen.add(cid_int)
            cluster_ids.append(cid_int)
        if not cluster_ids:
            raise ValueError("clusters must contain at least one cluster id")

        # Validate cluster ids and resolve to label sets.
        cluster_to_labels = self.clusters.cluster_to_labels
        missing = [cid for cid in cluster_ids if cid not in cluster_to_labels]
        if missing:
            if len(missing) == 1:
                raise KeyError(f"Cluster {missing[0]} not found")
            raise KeyError(f"Clusters not found: {missing}")

        # Subset rows by union of selected cluster labels while preserving matrix row order.
        selected_labels = set().union(*(cluster_to_labels[cid] for cid in cluster_ids))
        labels = [lab for lab in self.matrix.df.index if lab in selected_labels]
        return self._subset_from_labels(labels)

    @staticmethod
    def _bh_fdr(pvals: np.ndarray) -> np.ndarray:
        """
        Performs Benjamini–Hochberg FDR correction.

        Args:
            pvals (np.ndarray): Array of p-values.

        Returns:
            np.ndarray: FDR-adjusted q-values aligned to input order.

        Raises:
            ValueError: If p-values are non-finite or outside [0, 1].
        """
        pvals = np.asarray(pvals, dtype=float)
        if pvals.size == 0:
            return pvals

        # Validation
        if np.any((pvals < 0) | (pvals > 1) | ~np.isfinite(pvals)):
            raise ValueError("p-values must be finite and in [0, 1]")

        # Compute BH q-values and restore original order.
        m = pvals.size
        order = np.argsort(pvals)
        ranked = pvals[order]
        q = ranked * (m / (np.arange(1, m + 1)))
        q = np.minimum.accumulate(q[::-1])[::-1]
        q = np.clip(q, 0.0, 1.0)
        out = np.empty_like(q)
        out[order] = q

        return out

    def with_effect_sizes(self, fe_col: str = "fe") -> Results:
        """
        Returns a new Results with fold enrichment added as `fe_col`. Does not mutate
        the original Results.

        Fold enrichment is computed as:
            FE = (k / n) / (K / N) = (k * N) / (n * K)

        Args:
            fe_col (str): Column name for fold enrichment. Defaults to "fe".

        Returns:
            Results: New Results object with fold enrichment added.

        Raises:
            KeyError: If required overlap/count columns are missing.
        """
        # Validation
        required_cols = ["k", "K", "n", "N"]
        missing = [col for col in required_cols if col not in self.df.columns]
        if missing:
            raise KeyError(f"Missing columns required for fold enrichment: {missing}")

        # Compute FE while preserving row alignment.
        df2 = self.df.copy()
        k = pd.to_numeric(df2["k"], errors="coerce").to_numpy(dtype=float)
        K = pd.to_numeric(df2["K"], errors="coerce").to_numpy(dtype=float)
        n = pd.to_numeric(df2["n"], errors="coerce").to_numpy(dtype=float)
        N = pd.to_numeric(df2["N"], errors="coerce").to_numpy(dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            fe = (k * N) / (n * K)
        fe[~np.isfinite(fe)] = np.nan
        df2[fe_col] = fe

        return Results(
            df2,
            matrix=self.matrix,
            clusters=self.clusters,
            layout=self._layout,
            parent=self,
            background_labels=self._background_labels,
        )

    def with_qvalues(self, *, method: str = "global") -> Results:
        """
        Returns a new Results with BH-FDR q-values added as "qval". Does not mutate
        the original Results.

        Kwargs:
            method (str): Correction scope — "global" applies BH across all cluster-term
                pairs; "per_cluster" applies BH independently within each cluster.
                Defaults to "global".

        Returns:
            Results: New Results object with q-values added.

        Raises:
            KeyError: If the "pval" column is missing.
            ValueError: If method is not one of {"global", "per_cluster"}.
        """
        # Validation
        if method not in {"global", "per_cluster"}:
            raise ValueError("method must be one of {'global', 'per_cluster'}")
        if "pval" not in self.df.columns:
            raise KeyError("Missing column: 'pval'")

        # Preserve row alignment: NaN p-values yield NaN q-values.
        df2 = self.df.copy()
        qvals = np.full(len(df2), np.nan, dtype=float)

        if method == "global":
            # Apply BH correction across all cluster-term pairs.
            pvals = df2["pval"].to_numpy(dtype=float)
            finite = np.isfinite(pvals)
            if finite.any():
                qvals[finite] = self._bh_fdr(pvals[finite])
        else:
            # Validation
            if "cluster" not in df2.columns:
                raise KeyError("Missing column: 'cluster' (required for method='per_cluster')")
            # Apply BH correction independently within each cluster.
            for _, group in df2.groupby("cluster", sort=False):
                pvals_group = group["pval"].to_numpy(dtype=float)
                qvals_group = np.full(len(pvals_group), np.nan, dtype=float)
                finite = np.isfinite(pvals_group)
                if finite.any():
                    qvals_group[finite] = self._bh_fdr(pvals_group[finite])
                qvals[group.index.to_numpy()] = qvals_group

        df2["qval"] = qvals

        return Results(
            df2,
            matrix=self.matrix,
            clusters=self.clusters,
            layout=self._layout,
            parent=self,
            background_labels=self._background_labels,
        )

    def cluster_layout(self) -> ClusterLayout:
        """
        Returns the authoritative clustering layout for downstream plotting.

        Returns:
            ClusterLayout: Attached cluster layout object.

        Raises:
            ValueError: If no ClusterLayout is attached.
        """
        if self._layout is None:
            raise ValueError("Results has no attached ClusterLayout")
        return self._layout

    def cluster_labels(
        self,
        *,
        rank_by: str = "p",
        label_mode: str = "top_term",
        max_words: int = 6,
    ) -> pd.DataFrame:
        """
        Builds per-cluster textual labels for plotting.

        Kwargs:
            rank_by (str): Ranking statistic for representative terms, one of {"p", "q"}.
                Defaults to "p".
            label_mode (str): One of {"top_term", "compressed"}. Defaults to "top_term".
            max_words (int): Maximum words for compressed labels. Defaults to 6.

        Returns:
            pd.DataFrame: Columns ["cluster", "label", "pval", "qval", "score", "n", "term", "fe"].

        Raises:
            KeyError: If required columns are missing.
            ValueError: If label_mode is unsupported.
        """
        # Validation
        if _TERM_FIELD not in self.df.columns:
            raise KeyError(f"Missing column: {_TERM_FIELD}")
        if _CLUSTER_FIELD not in self.df.columns:
            raise KeyError(f"Missing column: {_CLUSTER_FIELD}")
        if label_mode not in {"top_term", "compressed"}:
            raise ValueError("label_mode must be one of {'top_term', 'compressed'}")
        score_col = _resolve_rank_spec(rank_by=rank_by)
        if score_col not in self.df.columns:
            raise KeyError(f"Missing column required for rank_by={rank_by!r}: {score_col}")

        # Resolve display label source with optional human-readable fallback.
        label_source = _TERM_NAME_FIELD if _TERM_NAME_FIELD in self.df.columns else _TERM_FIELD

        # Precompute compressed-mode weights.
        df = self.df.copy()
        if label_mode == "compressed":
            df["_weight"] = -np.log10(df[score_col].clip(lower=1e-300))

        # Build one canonical label row per cluster.
        rows = []
        for cid, sub in df.groupby(_CLUSTER_FIELD, sort=False):
            cid_int = int(cid)
            best_idx = None
            if label_mode == "top_term":
                best_idx = _select_best_term_index(sub, score_col=score_col)
                best_row = df.loc[best_idx]
                label_val = best_row[label_source]
                if label_source != _TERM_FIELD and (label_val is None or pd.isna(label_val)):
                    label_val = best_row[_TERM_FIELD]
                label = str(label_val)
                best_term = str(best_row[_TERM_FIELD])
            else:
                if label_source != _TERM_FIELD:
                    labels = sub[label_source].where(pd.notna(sub[label_source]), sub[_TERM_FIELD])
                    labels = labels.tolist()
                else:
                    labels = sub[_TERM_FIELD].tolist()
                label = _summarize_terms(
                    labels,
                    sub["_weight"].tolist(),
                    max_words=max_words,
                )
                best_idx = _select_best_term_index(sub, score_col=score_col)
                best_term = str(sub.loc[best_idx, _TERM_FIELD])
            best_pval = None
            best_qval = None
            best_score = None
            best_fe = None
            if best_idx is not None:
                best_row = df.loc[best_idx]
                best_pval = _as_optional_float(best_row.get("pval", None))
                best_qval = _as_optional_float(best_row.get("qval", None))
                best_score = _as_optional_float(best_row.get(score_col, None))
                best_fe = _as_optional_float(best_row.get("fe", None))

            # Prefer explicit enrichment `n`; otherwise infer from attached clusters.
            n_members = _cluster_size_from_rows(sub)
            if n_members is None and self.clusters is not None:
                labels_for_cluster = self.clusters.cluster_to_labels.get(cid_int, None)
                if labels_for_cluster is not None:
                    n_members = int(len(labels_for_cluster))

            rows.append(
                {
                    "cluster": cid_int,
                    "label": label,
                    "pval": best_pval,
                    "qval": best_qval,
                    "score": best_score,
                    "n": n_members,
                    "term": best_term,
                    "fe": best_fe,
                }
            )

        if not rows:
            return pd.DataFrame(columns=_CLUSTER_LABEL_OUTPUT_FIELDS)

        return pd.DataFrame(rows).sort_values("cluster").reset_index(drop=True)
