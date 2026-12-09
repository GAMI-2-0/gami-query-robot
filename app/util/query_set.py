"""
A set of named search queries, loaded from a folder of query files.

Each `<label>.txt` file in the folder is one Lucene search query. The file name (without
`.txt`) is the annotation label the query-set robot writes for it, e.g.
`.configs/queries/gami-inclusion.txt` -> `search/gami-inclusion`.

Every query gets a version: a short hash of its text with whitespace normalised, so
re-indenting a query does not change its version but editing a term does. Versions are
stored on each annotation, which makes every decision traceable to the exact query text,
and the set's fingerprint lets the robot notice added, changed and removed queries.
"""

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from app.util.lucene import LuceneQuery

LABEL_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]*$")


@dataclass(frozen=True)
class SearchQueryDefinition:
    """One named search query."""

    label: str
    path: Path
    text: str
    version: str
    query: LuceneQuery

    def matches(self, title: str | None, abstract: str | None) -> bool:
        return self.query.matches(title, abstract)


def query_version(text: str) -> str:
    """Short, whitespace-insensitive hash of a query's text."""
    normalised = re.sub(r"\s+", " ", text).strip()
    return hashlib.sha256(normalised.encode()).hexdigest()[:12]


def load_query_set(directory: Path) -> list[SearchQueryDefinition]:
    """Load every `*.txt` query in `directory`, sorted by label."""
    if not directory.is_dir():
        msg = f"Search query folder not found: {directory}"
        raise FileNotFoundError(msg)
    queries = []
    for path in sorted(directory.glob("*.txt")):
        label = path.stem
        if not LABEL_PATTERN.match(label):
            msg = f"Query file name {path.name!r} is not a valid label (lowercase letters, digits, '-' and '_')"
            raise ValueError(msg)
        text = path.read_text()
        if not text.strip():
            msg = f"Query file {path.name!r} is empty"
            raise ValueError(msg)
        try:
            query = LuceneQuery(text)
        except Exception as error:
            msg = f"Could not parse query file {path.name!r}: {error}"
            raise ValueError(msg) from error
        queries.append(SearchQueryDefinition(label=label, path=path, text=text, version=query_version(text), query=query))
    if not queries:
        msg = f"No search queries (*.txt) found in {directory}"
        raise ValueError(msg)
    return queries


def query_set_fingerprint(queries: list[SearchQueryDefinition]) -> str:
    """Fingerprint the whole set; it changes when any query is added, removed or edited."""
    joined = "\n".join(f"{q.label}:{q.version}" for q in sorted(queries, key=lambda q: q.label))
    return hashlib.sha256(joined.encode()).hexdigest()
