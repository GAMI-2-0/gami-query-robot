"""
Query-set robot: evaluate a folder of named search queries against each reference.

Unlike the IC1 query robots (`robot_00_query`), which rely on the repository's automation
percolator to run the search, this robot evaluates the queries itself (title + abstract,
Elasticsearch `query_string` semantics; see `app.util.lucene`). The automation query is a
plain trigger: any new abstract or bibliographic (title) enhancement. With
`AUTOMATION_REQUIRED_ANNOTATION` set, only references carrying that annotation trigger it (plus
the moment the annotation itself arrives). Register the automation printed by
`python -m app.query_set_automation` with the repository.

For each reference it keeps ONE annotation enhancement (one supersession chain) holding a
BooleanAnnotation per query, each carrying the query's version in `data`:

    search/gami-inclusion   value=True   data={"query_version": "3f2a…", "query_file": "gami-inclusion.txt"}
    search/gami-migration   value=False  data={"query_version": "9b1c…", "query_file": "gami-migration.txt"}

Decision per reference:
    no title/abstract                        -> skip
    matches >= 1 query, no record            -> create record
    matches >= 1 query, record differs       -> supersede record (query added/changed/removed,
                                                result changed, or title/abstract changed)
    matches >= 1 query, record identical     -> skip
    matches no query, record exists          -> retract record (TombstoneEnhancement)
    matches no query, no record              -> skip
    more than one live record                -> error

On start-up the robot compares the query set's fingerprint with the one stored in
`QUERY_STATE_FILE` (required unless `RECHECK_ON_QUERY_CHANGE=false`). If it changed (or on
first run), it asks the repository to re-send the references that can be affected: those the
repository's own search finds for any current query, plus those carrying any tag this robot
has ever written (the state file remembers every label, so tags of removed queries are cleaned
up too). References that match no query and carry no tag need no work, so they are not sent.
`RECHECK_SEARCH_QUERY` overrides the search; an older plain-text state file (no label list)
re-checks everything ("*") once.
"""

import asyncio
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any, cast
from uuid import UUID

from destiny_sdk.enhancements import (
    AbstractContentEnhancement,
    Annotation,
    AnnotationEnhancement,
    BibliographicMetadataEnhancement,
    BooleanAnnotation,
    Enhancement,
)
from destiny_sdk.references import Reference
from destiny_sdk.robots import RobotAutomationIn

from app.util import Runner
from app.util.enhancements import ResultHandler, find_enhancements
from app.util.query_set import SearchQueryDefinition, load_query_set, query_set_fingerprint
from app.util.repository import get_title_abstract_from_reference
from app.util.util import gather_dict

# (label, value, query_version) — what makes two records equivalent
type AnnotationKey = tuple[str, bool, str | None]


@dataclass(frozen=True)
class QueryState:
    """What the robot remembers between starts."""

    fingerprint: str
    labels: frozenset[str] | None  # every label ever written; None = unknown (older state file)


def read_query_state(path: Path) -> QueryState | None:
    if not path.exists():
        return None
    text = path.read_text().strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        data = None
    if not isinstance(data, dict):  # older format: just the fingerprint
        return QueryState(fingerprint=text, labels=None)
    return QueryState(fingerprint=data["fingerprint"], labels=frozenset(data.get("labels", [])))


def write_query_state(path: Path, state: QueryState) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"fingerprint": state.fingerprint, "labels": sorted(state.labels or [])}, indent=2) + "\n")


class EnhancementRunner(Runner):
    """Runner evaluating a set of named search queries (query-set robot)."""

    def __init__(self, name: str) -> None:
        super().__init__(name=name)
        if self.settings.recheck_on_query_change and self.settings.query_state_file is None:
            msg = (
                "QUERY_STATE_FILE must be set: without it the robot cannot tell when queries are added, edited "
                "or removed, so stale annotations would stay in the repository. "
                "Set RECHECK_ON_QUERY_CHANGE=false to run without automatic re-checks on purpose."
            )
            raise ValueError(msg)
        required = self.settings.automation_required_annotation
        if required and required.partition("/")[0] == self.settings.annotation_scheme_query:
            msg = "AUTOMATION_REQUIRED_ANNOTATION must not use this robot's own annotation scheme: the robot would trigger itself."
            raise ValueError(msg)
        self.queries: list[SearchQueryDefinition] = load_query_set(self.settings.search_queries_dir)
        self.fingerprint = query_set_fingerprint(self.queries)
        for query in self.queries:
            self.logger.info(
                f"Loaded query {self.settings.annotation_scheme_query}/{query.label} (version {query.version}) from {query.path.name}: {query.query.size}",
            )

    def _automation_query(self) -> RobotAutomationIn:
        # Trigger on any new title or abstract; the robot evaluates the queries itself.
        # Annotation enhancements (incl. this robot's own) don't trigger, so no loop.
        new_text = {
            "nested": {
                "path": "changeset.enhancements",
                "query": {"terms": {"changeset.enhancements.content.enhancement_type": ["abstract", "bibliographic"]}},
            },
        }
        required = self.settings.automation_required_annotation
        if not required:
            return RobotAutomationIn(robot_id=self.settings.robot_id, query=new_text)
        # Narrowed: a new title/abstract on a reference carrying the required tag, or the tag itself
        # arriving (e.g. a screener tags a reference whose abstract came earlier).
        return RobotAutomationIn(
            robot_id=self.settings.robot_id,
            query={
                "bool": {
                    "should": [
                        {"bool": {"filter": [new_text, self._has_annotation("reference", required)]}},
                        self._has_annotation("changeset", required),
                    ],
                    "minimum_should_match": 1,
                },
            },
        )

    @staticmethod
    def _has_annotation(side: str, required: str) -> dict[str, Any]:
        """Percolator clause: `side` ("reference"/"changeset") has a true `<scheme>[/<label>]` annotation."""
        scheme, _, label = required.partition("/")
        field = f"{side}.enhancements.content.annotations"
        conditions: list[dict[str, Any]] = [{"term": {f"{field}.scheme": scheme}}, {"term": {f"{field}.value": True}}]
        if label:
            conditions.append({"term": {f"{field}.label": label}})
        return {
            "nested": {
                "path": f"{side}.enhancements",
                "query": {"nested": {"path": field, "query": {"bool": {"filter": conditions}}}},
            },
        }

    @cached_property
    def enhancement_filter(self) -> dict[str, Callable[[Enhancement], bool]]:
        return {
            # This robot's own record: an annotation enhancement in our scheme, from us
            "record": lambda e: (
                e.source == self.settings.robot_name_query
                and isinstance(e.content, AnnotationEnhancement)
                and any(isinstance(a, BooleanAnnotation) and a.scheme == self.settings.annotation_scheme_query for a in e.content.annotations)
            ),
            "abstract": lambda e: isinstance(e.content, AbstractContentEnhancement) and e.content.abstract is not None,
            "bibliographic": lambda e: isinstance(e.content, BibliographicMetadataEnhancement) and e.content.title is not None,
        }

    # --- start-up: re-check affected references when the query set changed --------

    async def start(self) -> None:
        await self._recheck_if_query_set_changed()
        await super().start()

    async def _recheck_if_query_set_changed(self) -> None:
        state_file = self.settings.query_state_file
        if not self.settings.recheck_on_query_change or state_file is None:
            # Re-checks switched off on purpose (__init__ refuses a missing state file otherwise)
            self.logger.warning("Automatic re-checks are off: edited or removed queries will not update existing annotations.")
            return
        previous = read_query_state(state_file)
        current_labels = frozenset(query.label for query in self.queries)
        known_labels = current_labels | (previous.labels or frozenset() if previous else frozenset())
        if previous is not None and previous.fingerprint == self.fingerprint:
            if previous.labels is None:  # upgrade an older state file in place
                write_query_state(state_file, QueryState(self.fingerprint, known_labels))
            self.logger.info("Query set unchanged since last start.")
            return
        reason = "first start" if previous is None else "query set changed"
        if self.settings.recheck_search_query:
            search, scope = self.settings.recheck_search_query, "references selected by RECHECK_SEARCH_QUERY"
        elif previous is not None and previous.labels is None:
            search, scope = "*", "all references (older state file without a tag list)"
        else:
            search, scope = self._recheck_search(known_labels), "references matching a query or carrying one of this robot's tags"
        request_id = await asyncio.to_thread(
            self.repository.request_search_enhancement,
            search_query=search,
            source=f"{self.settings.robot_name}:recheck:{self.fingerprint[:12]}",
        )
        write_query_state(state_file, QueryState(self.fingerprint, known_labels))
        self.logger.info(f"{reason.capitalize()}: requested a re-check of {scope} (search request {request_id}).")

    def _recheck_search(self, labels: frozenset[str]) -> str:
        """Repository search for every reference a query-set change can affect."""
        scheme = self.settings.annotation_scheme_query
        parts = [f"({query.text.strip()})" for query in self.queries]
        parts += [f'annotations:"{scheme}/{label}"' for label in sorted(labels)]
        return " OR ".join(parts)

    # --- per reference -----------------------------------------------------------

    def _annotations_for(self, title: str | None, abstract: str | None) -> list[BooleanAnnotation]:
        return [
            BooleanAnnotation(
                scheme=self.settings.annotation_scheme_query,
                label=query.label,
                value=query.matches(title, abstract),
                data={"query_version": query.version, "query_file": query.path.name},
            )
            for query in self.queries
        ]

    @staticmethod
    def _keys(annotations: Sequence[Annotation]) -> set[AnnotationKey]:
        return {(a.label, bool(a.value), (a.data or {}).get("query_version")) for a in annotations if isinstance(a, BooleanAnnotation)}

    def evaluate_reference(self, reference: Reference, results: ResultHandler) -> None:
        title, abstract = get_title_abstract_from_reference(reference)
        if not (title or abstract):
            results.skip(reference_id=reference.id, reason="No title or abstract to evaluate")
            return

        existing = gather_dict(find_enhancements(reference, self.enhancement_filter, check_reference_id=True, skip_superseded=True))
        records = existing.get("record", [])
        if len(records) > 1:
            results.fail(reference_id=reference.id, reason="Found more than one live query-set record!")
            return
        record = records[0] if records else None

        derived_ids = sorted(e.id for key in ("abstract", "bibliographic") for e in existing.get(key, []) if e.id is not None)
        annotations = self._annotations_for(title, abstract)

        if not any(a.value for a in annotations):
            if record is not None:
                results.retract(
                    reference_id=reference.id,
                    supersedes=cast("UUID", record.id),
                    reason="No longer matches any search query",
                    derived_from=derived_ids,
                )
            else:
                results.skip(reference_id=reference.id, reason="Matches no search query")
            return

        if record is not None:
            old = cast("AnnotationEnhancement", record.content).annotations
            if self._keys(old) == self._keys(annotations) and sorted(record.derived_from or []) == derived_ids:
                results.skip(reference_id=reference.id, reason="Record up to date")
                return

        results.enhance(
            reference_id=reference.id,
            content=AnnotationEnhancement(annotations=annotations),
            supersedes=record.id if record is not None else None,
            derived_from=derived_ids,
        )

    async def _loop_task(self) -> bool:
        batch_info, references = await self.repository.get_next_batch()
        if batch_info is None or references is None:
            self.loop_logger.debug("No batches available")
            return False

        results = ResultHandler(
            robot_name=self.settings.robot_name_query,
            robot_version=self.settings.robot_version,
            enhancement_visibility=self.settings.enhancement_visibility,
            max_batch_failure_rate=self.settings.max_failure_rate_query,
            n_total=len(references),
            check_unique_reference_id=True,
            logger=self.loop_logger.getChild("results"),
        )
        for reference in references:
            try:
                self.evaluate_reference(reference, results)
            except Exception as e:  # noqa: BLE001
                results.fail(reference_id=reference.id, reason=f"Failed to process reference: {e}")

        enhancements = results.prepare_response()
        await self.repository.submit_enhancements(batch_info=batch_info, enhancements=enhancements)
        self.loop_logger.info(f"Submitted {len(enhancements):,} enhancements.")
        return True
