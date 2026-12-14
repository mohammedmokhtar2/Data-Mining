"""Text preprocessing shared by every part of NewsSim.

One function, :func:`tokenize`, is the single source of truth for how a piece
of text becomes a list of tokens. The corpus, user queries, the evaluation
script, the API and the notebook all call it, so a query is always processed
exactly like the articles it is compared with.

Pipeline: lower-case -> keep alphabetic runs only -> drop very short tokens ->
drop stop words.
"""

from __future__ import annotations

import re
from typing import Iterable

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# Alphabetic runs only. Digits ("2004", "11bn") are dropped because in news
# text they are mostly dates and amounts, which link unrelated stories.
TOKEN_PATTERN = re.compile(r"[a-z]+")

# scikit-learn's list (318 words) plus fragments produced by the dataset's
# removed punctuation, e.g. "ocean s twelve" (from "Ocean's Twelve") and
# "don t" (from "don't").
STOP_WORDS: frozenset[str] = frozenset(ENGLISH_STOP_WORDS) | {
    "s", "t", "said", "says", "mr", "mrs", "ms", "ll", "ve", "re", "d", "m",
}

MIN_TOKEN_LENGTH = 2


def tokenize(text: str, remove_stopwords: bool = True) -> list[str]:
    """Turn raw text into a list of normalised tokens (order is kept).

    >>> tokenize("The U.S. economy grew 3% in 2004, analysts said.")
    ['economy', 'grew', 'analysts']
    """
    tokens = TOKEN_PATTERN.findall(str(text).lower())
    tokens = [t for t in tokens if len(t) >= MIN_TOKEN_LENGTH]
    if remove_stopwords:
        tokens = [t for t in tokens if t not in STOP_WORDS]
    return tokens


def shingles(tokens: list[str], k: int = 2) -> list[str]:
    """Word k-shingles (contiguous k-grams), joined with an underscore.

    Shingles keep some word order, which plain word sets throw away.

    >>> shingles(["bank", "raises", "interest", "rates"], 2)
    ['bank_raises', 'raises_interest', 'interest_rates']
    """
    if k <= 1:
        return list(tokens)
    return ["_".join(tokens[i : i + k]) for i in range(len(tokens) - k + 1)]


def preview(text: str, n_words: int = 10) -> str:
    """First words of an article, used as a display headline.

    The BBC CSV has no title column and its headline is glued to the body,
    so the opening words are the best available preview.
    """
    words = str(text).split()
    head = " ".join(words[:n_words])
    return head + ("…" if len(words) > n_words else "")


def as_sets(token_lists: Iterable[list[str]]) -> list[set[str]]:
    """Set-based representation: each document becomes its set of distinct terms."""
    return [set(tokens) for tokens in token_lists]
