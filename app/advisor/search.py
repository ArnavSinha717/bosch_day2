"""BM25 keyword ranking over the Advisor's reference passages (no model is loaded).

Reads a list of texts; returns a score per text for a query. Standard Okapi BM25 with a light English tokenizer.
"""
from __future__ import annotations

import math
import re
from collections import Counter

K1 = 1.5     # term-frequency saturation: the usual Okapi default
B = 0.75     # length normalisation: the usual Okapi default
TOKEN = re.compile(r"[a-z0-9]+")
# Words that say nothing about the content of a question or a passage.
STOPWORDS = frozenset(
    "a an and are as at be been but by can could did do does for from had has have how i if in into is it its "
    "me my no not of on or our so that the their them there these they this those to was we were what when "
    "where which who why will with would you your".split())


def tokens(text: str) -> list[str]:
    """Lower-case word stems without stopwords ('errors' -> 'error', 'timeouts' -> 'timeout')."""
    words = TOKEN.findall(text.lower())
    return [_stem(word) for word in words if word not in STOPWORDS]


def _stem(word: str) -> str:
    """Strip a plural ending so singular and plural forms match."""
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


class Bm25:
    """A BM25 index over a fixed list of texts."""

    def __init__(self, texts: list[str]):
        self.docs = [Counter(tokens(text)) for text in texts]
        self.lengths = [sum(doc.values()) for doc in self.docs]
        self.mean_length = (sum(self.lengths) / len(self.lengths)) if self.lengths else 0.0
        document_frequency = Counter(term for doc in self.docs for term in doc)
        total = len(self.docs)
        self.idf = {}
        for term, containing in document_frequency.items():
            self.idf[term] = math.log(1 + (total - containing + 0.5) / (containing + 0.5))

    def scores(self, query: str) -> list[float]:
        """The BM25 score of every text for the query (0 when no query word occurs)."""
        terms = set(tokens(query))
        return [self._score(doc, length, terms) for doc, length in zip(self.docs, self.lengths)]

    def _score(self, doc: Counter, length: int, terms: set[str]) -> float:
        """One text's score: each query term's rarity times its saturated, length-normalised frequency."""
        norm = K1
        if self.mean_length:
            norm = K1 * (1 - B + B * length / self.mean_length)
        total = 0.0
        for term in terms & doc.keys():
            frequency = doc[term]
            total += self.idf[term] * frequency * (K1 + 1) / (frequency + norm)
        return total
