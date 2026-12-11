"""
Evaluate a Lucene `query_string` search query against a reference's title and abstract.

The DESTINY repository searches references with Elasticsearch `query_string` over the
`title` and `abstract` fields (standard analyzer). This module reproduces those
semantics locally, so a robot can decide whether a reference matches a long Boolean
search query without depending on the repository's search endpoint or on robot
automation percolation (which cannot see abstract text, and cannot AND across title
and abstract because they are separate nested enhancements).

Supported syntax (what systematic-review search strings use): AND / OR / NOT,
parentheses, single terms, "exact phrases" and "proximity phrases"~N.

Mixing different operators at the same level without parentheses (e.g. `a OR b AND c`,
`a b AND c`) is rejected: Lucene's classic parser does not apply the usual precedence
rules there (Elasticsearch's docs recommend parentheses), so a local evaluation could
silently disagree with the repository's search.

Semantics follow Elasticsearch/Lucene:
- Text is tokenised roughly like the standard tokenizer (Unicode word segmentation,
  lowercased, no stemming, no stopwords).
- A term matches if it occurs in any field (so terms joined by AND may sit in
  different fields, e.g. one in the title and one in the abstract).
- A phrase must occur within a single field. With slop N, Lucene's sloppy phrase rule
  applies: for term positions p_i at phrase offsets i, the span
  max(p_i - i) - min(p_i - i) must be <= N (so reversed adjacent terms need N >= 2).
"""

import itertools
import re
from collections import defaultdict
from dataclasses import dataclass, field
from functools import cached_property

from luqum.parser import parser
from luqum.tree import (
    AndOperation,
    FieldGroup,
    Group,
    Item,
    Not,
    OrOperation,
    Phrase,
    Plus,
    Prohibit,
    Proximity,
    UnknownOperation,
    Word,
)

# Letters/digits joined by in-word punctuation stay one token, like the standard tokenizer
# ("farmer's", "u.s", "3.5"); hyphens, slashes and other punctuation split tokens.
_TOKEN = re.compile(r"\w+(?:(?:['\u2019.:]|(?<=\d),(?=\d))\w+)*", re.UNICODE)
# Brute-force guard for sloppy phrase matching on pathological inputs.
_MAX_COMBINATIONS = 200_000


def tokenize(text: str | None) -> list[str]:
    """Split text into lowercase tokens, approximating Elasticsearch's standard analyzer."""
    return [token.lower() for token in _TOKEN.findall(text or "")]


@dataclass
class FieldIndex:
    """Term -> sorted positions for one field."""

    positions: dict[str, list[int]] = field(default_factory=lambda: defaultdict(list))

    @classmethod
    def from_text(cls, text: str | None) -> "FieldIndex":
        index = cls()
        for position, token in enumerate(tokenize(text)):
            index.positions[token].append(position)
        return index

    def has_term(self, term: str) -> bool:
        return term in self.positions

    def has_phrase(self, terms: list[str], slop: int) -> bool:
        if not terms:
            return False
        if any(term not in self.positions for term in terms):
            return False
        if len(terms) == 1:
            return True
        if slop == 0:
            return any(all(start + offset in self.positions[term] for offset, term in enumerate(terms)) for start in self.positions[terms[0]])
        candidates = [self.positions[term] for term in terms]
        n_combinations = 1
        for positions in candidates:
            n_combinations *= len(positions)
        if n_combinations > _MAX_COMBINATIONS:
            msg = f"Phrase {terms!r} has too many position combinations to evaluate"
            raise ValueError(msg)
        for combination in itertools.product(*candidates):
            if len(set(combination)) < len(combination):
                continue  # two phrase terms cannot occupy the same position
            adjusted = [position - offset for offset, position in enumerate(combination)]
            if max(adjusted) - min(adjusted) <= slop:
                return True
        return False


class LuceneQuery:
    """A parsed search query that can be tested against title/abstract text."""

    def __init__(self, query: str) -> None:
        self.query = query
        tree = parser.parse(query)
        if tree is None:
            msg = f"Could not parse search query: {query!r}"
            raise ValueError(msg)
        self.tree: Item = tree
        self._check_unambiguous(self.tree)

    @staticmethod
    def _check_unambiguous(node: Item) -> None:
        """Reject different Boolean operators mixed at one level without parentheses."""
        operations = (AndOperation, OrOperation, UnknownOperation)
        if isinstance(node, operations):
            for child in node.children:
                if isinstance(child, operations) and type(child) is not type(node):
                    msg = f"Ambiguous operator precedence near {str(child).strip()[:80]!r}: add parentheses around each AND/OR group"
                    raise ValueError(msg)
        for child in node.children:
            LuceneQuery._check_unambiguous(child)

    @cached_property
    def size(self) -> dict[str, int]:
        """Count of terms, exact phrases and proximity phrases (for logging)."""
        counts = {"terms": 0, "phrases": 0, "proximity_phrases": 0}

        def walk(node: Item) -> None:
            if isinstance(node, Proximity):
                counts["proximity_phrases"] += 1
                return
            if isinstance(node, Phrase):
                counts["phrases"] += 1
            elif isinstance(node, Word):
                counts["terms"] += 1
            for child in node.children:
                walk(child)

        walk(self.tree)
        return counts

    def matches(self, title: str | None, abstract: str | None) -> bool:
        fields = [FieldIndex.from_text(title), FieldIndex.from_text(abstract)]
        return self._eval(self.tree, fields)

    def _eval(self, node: Item, fields: list[FieldIndex]) -> bool:  # noqa: PLR0911
        if isinstance(node, (Group, FieldGroup)):
            return self._eval(node.expr, fields)
        if isinstance(node, AndOperation):
            positive = [c for c in node.children if not isinstance(c, (Not, Prohibit))]
            negative = [c for c in node.children if isinstance(c, (Not, Prohibit))]
            return all(self._eval(c, fields) for c in positive) and not any(self._eval(c.a, fields) for c in negative)
        if isinstance(node, (OrOperation, UnknownOperation)):
            # query_string's default operator is OR
            return any(self._eval(c, fields) for c in node.children)
        if isinstance(node, (Not, Prohibit)):
            return not self._eval(node.a, fields)
        if isinstance(node, Plus):
            return self._eval(node.a, fields)
        if isinstance(node, Proximity):
            return self._phrase(node.term, fields, slop=int(node.degree or 0))
        if isinstance(node, Phrase):
            return self._phrase(node, fields, slop=0)
        if isinstance(node, Word):
            tokens = tokenize(node.value)
            # A bare word that analyses to several tokens is OR'd (query_string default)
            return any(f.has_term(t) for f in fields for t in tokens)
        msg = f"Unsupported query syntax: {type(node).__name__} ({node})"
        raise ValueError(msg)

    @staticmethod
    def _phrase(node: Phrase, fields: list[FieldIndex], slop: int) -> bool:
        terms = tokenize(node.value.strip('"'))
        return any(f.has_phrase(terms, slop) for f in fields)
