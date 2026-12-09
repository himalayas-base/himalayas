"""
tests/test_compressed_labels
~~~~~~~~~~~~~~~~~~~~~~~~~~~~
"""

import sys
from types import ModuleType, SimpleNamespace

import pandas as pd
import pytest

from himalayas import Analysis, Annotations, Matrix, Results
from himalayas.core._labels import _summarize_terms, _word_rarity


@pytest.fixture
def nltk_resources(monkeypatch):
    """Provides deterministic NLTK resources without downloads or installed corpora."""
    corpus = ModuleType("nltk.corpus")
    corpus.stopwords = SimpleNamespace(words=lambda language: ["into", "in", "of"])
    stem = ModuleType("nltk.stem")
    stem.WordNetLemmatizer = lambda: SimpleNamespace(
        lemmatize=lambda word: {"cells": "cell"}.get(word, word)
    )
    tokenize = ModuleType("nltk.tokenize")
    tokenize.word_tokenize = str.split
    for name, module in [("corpus", corpus), ("stem", stem), ("tokenize", tokenize)]:
        monkeypatch.setitem(sys.modules, "nltk." + name, module)
    monkeypatch.setitem(sys.modules, "nltk", ModuleType("nltk"))
    return corpus, stem, tokenize


def _library():
    """Provides enough background terms to identify shared boilerplate."""
    return ["regulation of filler{}".format(i) for i in range(54)] + [
        "regulation of ribosome biogenesis assembly",
        "regulation of peroxisome organization",
        "regulation of telomere maintenance",
        "regulation of kinetochore assembly",
        "regulation of autophagy initiation",
        "regulation of glycolysis",
    ]


def test_compressed_labels_clean_words_and_preserve_case(nltk_resources):
    """Keeps biological casing while removing stopwords and annotation boilerplate."""
    label = _summarize_terms(
        ["Into RNA metabolic process", "Involved in RNA splicing via spliceosome"]
    )
    assert set(label.split()) == {"RNA", "metabolic", "splicing", "spliceosome"}
    assert _summarize_terms(["cells cell"]) == "cell"


def test_compressed_labels_favor_specific_words_and_phrase_order(nltk_resources):
    """Matches RISK's representative-phrase behavior despite a stronger generic term."""
    label = _summarize_terms(
        ["regulation of peroxisome organization", "regulation of ribosome biogenesis assembly"],
        [5.0, 1.0],
        word_rarity=_word_rarity(_library()),
    )
    assert label == "ribosome biogenesis assembly peroxisome organization"


def test_small_libraries_keep_significance_weighting(nltk_resources):
    """Does not infer rarity from a small annotation library."""
    phrases = ["regulation of RNA splicing", "RNA metabolic process"]
    assert _summarize_terms(phrases, [3.0, 1.0], word_rarity=_word_rarity(_library()[:29])) == (
        _summarize_terms(phrases, [3.0, 1.0])
    )
    assert _summarize_terms(phrases, [3.0, 1.0], max_words=1) == "RNA"


@pytest.mark.parametrize("missing", ["package", "stopwords", "tokenizer", "wordnet"])
def test_missing_nltk_resources_fall_back_for_the_whole_label(nltk_resources, monkeypatch, missing):
    """Handles missing resources during setup or lazy tokenization and lemmatization."""
    corpus, stem, tokenize = nltk_resources

    def unavailable(*args):
        raise LookupError("missing resource")

    if missing == "package":
        monkeypatch.setitem(sys.modules, "nltk.corpus", None)
    elif missing == "stopwords":
        corpus.stopwords.words = unavailable
    elif missing == "tokenizer":

        def lazy_failure(text):
            if "cells" in text:
                raise LookupError("missing tokenizer")
            return text.split()

        tokenize.word_tokenize = lazy_failure
    else:
        stem.WordNetLemmatizer = lambda: SimpleNamespace(lemmatize=unavailable)
    assert _summarize_terms(["Into RNA process", "Involved in cells via RNA"]) == "RNA cells"


def test_compressed_labels_empty_terms_and_weight_validation(nltk_resources):
    """Keeps the empty-label placeholder and rejects misaligned weights."""
    assert _summarize_terms([]) == "N/A"
    assert _summarize_terms(["Involved in process"]) == "N/A"
    with pytest.raises(ValueError, match="weights length"):
        _summarize_terms(["RNA"], [])


def test_library_rarity_survives_result_transformations(nltk_resources):
    """Uses the full eligible library even after filtering to two enrichment rows."""
    matrix = Matrix(pd.DataFrame({"x": [0.0, 0.1, 10.0, 10.1]}, index=["a", "b", "c", "d"]))
    members = {term: ["a", "b"] for term in _library()}
    annotations = Annotations(members, matrix)
    analysis = Analysis(matrix, annotations).cluster(linkage_threshold=1.0).enrich().finalize()
    result = analysis.results
    selected = [_library()[54], _library()[55]]
    filtered = result.filter("term in @selected", local_dict={"selected": selected})
    expected = "ribosome biogenesis assembly peroxisome organization"
    variants = [
        filtered,
        filtered.with_effect_sizes(),
        filtered.with_qvalues(),
    ]
    for variant in variants:
        assert variant.cluster_labels(label_mode="compressed").iloc[0]["label"] == expected
    distinct = filtered.drop_redundant(annotations, jaccard=1.0)
    assert distinct.cluster_labels(label_mode="compressed").iloc[0]["label"] == (
        "peroxisome organization"
    )
    pd.testing.assert_frame_equal(analysis.results.df, result.df)
    assert result.cluster_labels().iloc[0]["label"] in _library()


def test_manual_results_use_distinct_terms_for_rarity(nltk_resources):
    """Does not count repetitions across clusters as additional library terms."""
    df = pd.DataFrame({"cluster": range(60), "term": ["RNA process"] * 60, "pval": 0.01})
    result = Results(df)
    assert result.cluster_labels(label_mode="compressed")["label"].eq("RNA").all()


def test_compressed_labels_support_display_names(nltk_resources):
    """Uses human-readable names rather than opaque identifiers in compressed labels."""
    result = Results(
        pd.DataFrame(
            {
                "cluster": [1, 1],
                "term": ["GO:1", "GO:2"],
                "term_name": ["RNA splicing process", None],
                "pval": [0.001, 0.1],
            }
        )
    )
    label = result.cluster_labels(label_mode="compressed").iloc[0]["label"]
    assert label == "RNA splicing GO2"


def test_rarity_starts_at_thirty_library_terms(nltk_resources):
    """Uses RISK's minimum library size rather than estimating rarity from a tiny sample."""
    phrases = [
        "regulation of ribosome biogenesis assembly",
        "regulation of peroxisome organization",
    ]
    small = _library()[:27] + phrases
    large = _library()[:28] + phrases
    assert "regulation" in _summarize_terms(phrases, word_rarity=_word_rarity(small)).split()
    assert "regulation" not in _summarize_terms(phrases, word_rarity=_word_rarity(large)).split()
    assert _summarize_terms(phrases, [0.0, 0.0], word_rarity=_word_rarity(large)) == (
        "ribosome biogenesis assembly peroxisome organization"
    )


def test_compressed_labels_keep_numeric_and_hyphenated_tokens(nltk_resources):
    """Retains meaningful biological number-word combinations and pure numbers."""
    assert _summarize_terms(["4-alpha cells 2 process"]) == "4-alpha cell 2"
