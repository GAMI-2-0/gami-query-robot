"""
Query-set robot: evaluate a folder of named search queries against each reference.

Unlike the IC1 query robots (`robot_00_query`), which rely on the repository's automation
percolator to run the search, this robot evaluates the queries itself (title + abstract,
Elasticsearch `query_string` semantics; see `app.util.lucene`). The automation query is a
plain trigger: any new abstract or bibliographic (title) enhancement.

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
`QUERY_STATE_FILE` (required unless `RECHECK_ON_QUERY_CHANGE=false`). If it changed (or on first run), it asks the repository to re-send all
references (`RECHECK_SEARCH_QUERY`, default "*"), so additions, edits and removals of
queries are applied everywhere without a manual backfill.
"""

import asyncio
from collections.abc import Callable
from functools import cached_property
from typing import cast
from uuid import UUID

from destiny_sdk.enhancements import (
    AbstractContentEnhancement,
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
        self.queries: list[SearchQueryDefinition] = load_query_set(self.settings.search_queries_dir)
        self.fingerprint = query_set_fingerprint(self.queries)
        for query in self.queries:
            self.logger.info(
                f"Loaded query {self.settings.annotation_scheme_query}/{query.label} (version {query.version}) from {query.path.name}: {query.query.size}",
            )

    def _automation_query(self) -> RobotAutomationIn:
        # Trigger on any new title or abstract; the robot evaluates the queries itself.
        # Annotation enhancements (incl. this robot's own) don't trigger, so no loop.
        return RobotAutomationIn(
            robot_id=self.settings.robot_id,
            query={
                "nested": {
                    "path": "changeset.enhancements",
                    "query": {"terms": {"changeset.enhancements.content.enhancement_type": ["abstract", "bibliographic"]}},
                },
            },
        )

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

    # --- start-up: re-check everything when the query set changed ----------------

    async def start(self) -> None:
        await self._recheck_if_query_set_changed()
        await super().start()

    async def _recheck_if_query_set_changed(self) -> None:
        state_file = self.settings.query_state_file
        if not self.settings.recheck_on_query_change or state_file is None:
            # Re-checks switched off on purpose (__init__ refuses a missing state file otherwise)
            self.logger.warning("Automatic re-checks are off: edited or removed queries will not update existing annotations.")
            return
        previous = state_file.read_text().strip() if state_file.exists() else None
        if previous == self.fingerprint:
            self.logger.info("Query set unchanged since last start.")
            return
        reason = "first start" if previous is None else "query set changed"
        request_id = await asyncio.to_thread(
            self.repository.request_search_enhancement,
            search_query=self.settings.recheck_search_query,
            source=f"{self.settings.robot_name}:recheck:{self.fingerprint[:12]}",
        )
        state_file.parent.mkdir(parents=True, exist_ok=True)
        state_file.write_text(self.fingerprint + "\n")
        self.logger.info(f"{reason.capitalize()}: requested a re-check of all references (search request {request_id}).")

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
    def _keys(annotations: list) -> set[AnnotationKey]:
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

        derived_ids = sorted(cast("UUID", e.id) for key in ("abstract", "bibliographic") for e in existing.get(key, []) if e.id is not None)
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
