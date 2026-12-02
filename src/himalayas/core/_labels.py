"""
himalayas/core/_labels
~~~~~~~~~~~~~~~~~~~~~~
"""

import re
from collections import Counter
from typing import Dict, Iterable, List, Optional

import numpy as np


# Keep common linking words out of labels even without NLTK data.
_STOP_WORDS = set(
    "a an and are as at be been being by for from in into is it of on or that the "
    "their these this those to was were with".split()
) | {"via", "involved", "process"}


def _tokenize_terms(terms: List[str]) -> List[List[str]]:
    """
    Cleans term tokens, using NLTK when its optional resources are available.
    Falls back for the whole batch so a missing corpus never mixes normalization rules.

    Args:
        terms (List[str]): Annotation phrases.

    Returns:
        List[List[str]]: Tokens for each phrase, preserving casing and word order.
    """

    def clean(tokens: Iterable[str], stop_words: set) -> List[str]:
        words = [re.sub(r"[^\w\-]", "", token) for token in tokens]
        return [word for word in words if word and word.lower() not in stop_words]

    try:
        from nltk.corpus import stopwords
        from nltk.stem import WordNetLemmatizer
        from nltk.tokenize import word_tokenize

        stop_words = _STOP_WORDS | set(stopwords.words("english"))
        lemmatizer = WordNetLemmatizer()
        return [
            [lemmatizer.lemmatize(word) for word in clean(word_tokenize(term), stop_words)]
            for term in terms
        ]
    except (ImportError, LookupError):
        return [clean(term.split(), _STOP_WORDS) for term in terms]


def _word_rarity(terms: List[str]) -> Dict[str, float]:
    """
    Scores words by their rarity across a filtered annotation library.

    Args:
        terms (List[str]): Distinct filtered library terms.

    Returns:
        Dict[str, float]: Squared log rarity, or no weights for fewer than 30 terms.
    """
    if len(terms) < 30:
        return {}
    counts = Counter(word for term in _tokenize_terms(terms) for word in set(term))
    return {
        word: max(0.0, float(np.log(len(terms) / (1 + count)))) ** 2
        for word, count in counts.items()
    }


def _representative_words(counts: Dict[str, float], max_words: int) -> List[str]:
    """
    Selects the heaviest words, omitting near-duplicates by character-set overlap.

    Args:
        counts (Dict[str, float]): Weighted token counts.
        max_words (int): Maximum number of selected words.

    Returns:
        List[str]: Selected words in descending weight order.
    """
    selected = []
    for word in sorted(counts, key=counts.get, reverse=True):
        letters = set(word)
        if any(len(letters & set(other)) / len(letters | set(other)) >= 0.8 for other in selected):
            continue
        selected.append(word)
    return selected[:max_words]


def _summarize_terms(
    words: Iterable[str],
    weights: Optional[Iterable[float]] = None,
    *,
    max_words: int = 6,
    word_rarity: Optional[Dict[str, float]] = None,
) -> str:
    """
    Compresses phrases into a significance- and rarity-weighted representative label.

    Args:
        words (Iterable[str]): Term phrases contributing to the label.
        weights (Optional[Iterable[float]]): Significance weights. Defaults to equal weights.

    Kwargs:
        max_words (int): Maximum output words. Defaults to 6.
        word_rarity (Optional[Dict[str, float]]): Precomputed library word rarity.
            Defaults to rarity across the distinct contributing phrases.

    Returns:
        str: Representative label, or "N/A" when no usable tokens remain.

    Raises:
        ValueError: If weights length does not match words length.
    """
    phrases = [str(word) for word in words]
    weights = [1.0] * len(phrases) if weights is None else list(weights)
    if len(weights) != len(phrases):
        raise ValueError("weights length must match words length")
    # Uniform zero significance (p=1) still needs a meaningful descriptive label.
    if not any(weight > 0 for weight in weights):
        weights = [1.0] * len(phrases)
    phrase_tokens = _tokenize_terms(phrases)
    rarity = _word_rarity(list(dict.fromkeys(phrases))) if word_rarity is None else word_rarity
    counts = Counter()
    for term, weight in zip(phrase_tokens, weights):
        for word in term:
            counts[word] += weight
    if not counts:
        return "N/A"

    specific_counts = {word: count * rarity.get(word, 0.0) for word, count in counts.items()}
    specific_counts = {word: count for word, count in specific_counts.items() if count > 0}
    selected = _representative_words(specific_counts or counts, max_words)
    if specific_counts:
        # Use the phrase covering the most selected words, breaking ties by significance.
        best = max(
            range(len(phrases)),
            key=lambda i: (len(set(selected) & set(phrase_tokens[i])), weights[i], -i),
        )
        ordered = [word for word in dict.fromkeys(phrase_tokens[best]) if word in selected]
        selected = ordered + [word for word in selected if word not in ordered]
    return " ".join(selected)
