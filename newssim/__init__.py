"""NewsSim: comparing Jaccard and cosine similarity on BBC news articles."""

from .corpus import MEASURES, Corpus, Query
from .preprocessing import shingles, tokenize
from .similarity import (MinHasher, cosine, jaccard, ochiai, pairwise_cosine,
                         pairwise_jaccard, weighted_jaccard)

__all__ = ["Corpus", "Query", "MEASURES", "tokenize", "shingles", "jaccard", "cosine",
           "ochiai", "weighted_jaccard", "pairwise_jaccard", "pairwise_cosine", "MinHasher"]
__version__ = "2.0.0"
