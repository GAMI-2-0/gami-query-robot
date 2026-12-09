"""Tests for `app.util.lucene`: local evaluation of query_string search queries."""

import pytest

from app.util.lucene import LuceneQuery, tokenize


def test_tokenize_lowercases_and_splits_like_standard_analyzer() -> None:
    assert tokenize("Climate-smart Farmers' knowledge, farmer's U.S. 3.5 El Niño") == [
        "climate",
        "smart",
        "farmers",
        "knowledge",
        "farmer's",
        "u.s",
        "3.5",
        "el",
        "niño",
    ]


@pytest.mark.parametrize(
    ("query", "title", "abstract", "expected"),
    [
        # Terms and Boolean operators
        ("drought", "", "Drought impacts", True),
        ("drought", "", "droughts", False),  # no stemming
        ("adaptation AND drought", "Adaptation strategies", "Severe drought", True),  # AND across fields
        ("adaptation AND drought", "Adaptation strategies", "Floods", False),
        ("adaptation OR drought", "", "drought", True),
        ("(adaptation OR coping) AND (flood OR drought)", "", "Coping with floods", False),
        ("(adaptation OR coping) AND (flood OR drought)", "", "Coping with a flood", True),
        ("drought AND NOT flood", "", "drought and flood", False),
        # Exact phrases must be adjacent, in order, within one field
        ('"early warning"', "", "an early warning system", True),
        ('"early warning"', "", "warning early", False),
        ('"early warning"', "Early", "warning", False),
        ('"climate-smart"', "", "climate smart agriculture", True),
        ('"farmers\' knowledge"', "", "Farmers' knowledge of rainfall", True),
        # Proximity phrases: Lucene sloppy phrase semantics
        ('"risk reduction"~4', "", "risk of disaster reduction", True),
        ('"risk reduction"~4', "", "risk a b c d reduction", True),
        ('"risk reduction"~4', "", "risk a b c d e reduction", False),
        ('"risk reduction"~1', "", "reduction risk", False),  # reversed adjacent costs 2
        ('"risk reduction"~2', "", "reduction risk", True),
        # Bare word analysing to several tokens is OR'd
        ("climate-smart", "", "smart cities", True),
    ],
)
def test_matches(query: str, title: str, abstract: str, expected: bool) -> None:
    assert LuceneQuery(query).matches(title, abstract) is expected


def test_handles_missing_fields() -> None:
    query = LuceneQuery("drought")
    assert query.matches(None, "drought") is True
    assert query.matches(None, None) is False


def test_size_counts_query_parts() -> None:
    assert LuceneQuery('a OR "b c" OR "d e"~4').size == {"terms": 1, "phrases": 1, "proximity_phrases": 1}


@pytest.mark.parametrize("query", ["a OR b AND c", "a b AND c", "(a OR b) AND c d"])
def test_rejects_ambiguous_operator_mixing(query: str) -> None:
    with pytest.raises(ValueError, match="Ambiguous operator precedence"):
        LuceneQuery(query)


def test_accepts_parenthesised_mixing() -> None:
    assert LuceneQuery("(a OR b) AND (c OR d)").matches("b", "d") is True
