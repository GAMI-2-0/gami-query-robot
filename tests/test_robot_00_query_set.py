"""Tests for the query-set robot (`app.robots.robot_00_query_set`) and `app.util.query_set`."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from typing import TYPE_CHECKING
from uuid import UUID, uuid4

import pytest
from destiny_sdk.enhancements import AnnotationEnhancement, BooleanAnnotation, Enhancement, TombstoneEnhancement
from destiny_sdk.visibility import Visibility

from app.robots.robot_00_query_set import EnhancementRunner
from app.util.query_set import load_query_set, query_set_fingerprint, query_version

if TYPE_CHECKING:
    from pathlib import Path

    from tests.conftest import FakeRepository, InstallSettings, MakeAbstract, MakeReference, MakeSettings

ROBOT_NAME = "GAMI query robot"
MakeRunner = Callable[..., EnhancementRunner]


@pytest.fixture
def queries_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "queries"
    directory.mkdir()
    (directory / "heat.txt").write_text("heat AND (adaptation OR cooling)")
    (directory / "flood.txt").write_text("flood AND (adaptation OR levee)")
    return directory


@pytest.fixture
def make_runner(make_settings: MakeSettings, install_settings: InstallSettings, queries_dir: Path, fake_runner_dependencies: FakeRepository, tmp_path: Path):  # noqa: ARG001
    def _make(**overrides: object) -> EnhancementRunner:
        overrides.setdefault("query_state_file", tmp_path / "state" / "query-set.sha256")
        install_settings(make_settings(search_queries_dir=queries_dir, robot_name_query=ROBOT_NAME, **overrides))
        return EnhancementRunner(name="query")

    return _make


def _run(runner: EnhancementRunner, repository: FakeRepository) -> list:
    asyncio.run(runner._loop_task())  # noqa: SLF001
    return repository.submitted


def _record(reference_id: UUID, results: dict[str, bool], versions: dict[str, str], derived_from: list[UUID] | None = None) -> Enhancement:
    return Enhancement(
        id=uuid4(),
        reference_id=reference_id,
        source=ROBOT_NAME,
        visibility=Visibility.PUBLIC,
        robot_version="0.0.0-test",
        derived_from=derived_from,
        content=AnnotationEnhancement(
            annotations=[
                BooleanAnnotation(scheme="search", label=label, value=value, data={"query_version": versions[label]}) for label, value in results.items()
            ],
        ),
    )


def _values(entry: Enhancement) -> dict[str, bool]:
    return {a.label: a.value for a in entry.content.annotations}


# --- query_set ---------------------------------------------------------------


def test_load_query_set_labels_from_file_names(queries_dir: Path) -> None:
    queries = load_query_set(queries_dir)
    assert [q.label for q in queries] == ["flood", "heat"]


def test_query_version_ignores_whitespace_but_not_terms() -> None:
    assert query_version("heat  AND\n cooling") == query_version("heat AND cooling")
    assert query_version("heat AND cooling") != query_version("heat AND shading")


def test_fingerprint_changes_when_query_added_edited_or_removed(queries_dir: Path) -> None:
    original = query_set_fingerprint(load_query_set(queries_dir))
    (queries_dir / "drought.txt").write_text("drought")
    added = query_set_fingerprint(load_query_set(queries_dir))
    (queries_dir / "heat.txt").write_text("heat AND shading")
    edited = query_set_fingerprint(load_query_set(queries_dir))
    (queries_dir / "drought.txt").unlink()
    removed = query_set_fingerprint(load_query_set(queries_dir))
    assert len({original, added, edited, removed}) == 4


@pytest.mark.parametrize(
    ("name", "content", "error"), [("Bad Name.txt", "x", "not a valid label"), ("empty.txt", "  ", "empty"), ("amb.txt", "a OR b AND c", "Ambiguous")]
)
def test_load_query_set_rejects_bad_files(tmp_path: Path, name: str, content: str, error: str) -> None:
    (tmp_path / name).write_text(content)
    with pytest.raises(ValueError, match=error):
        load_query_set(tmp_path)


def test_load_query_set_rejects_empty_folder(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="No search queries"):
        load_query_set(tmp_path)


# --- robot decisions -------------------------------------------------------------


def test_automation_query_is_simple_trigger(make_runner: MakeRunner) -> None:
    query = make_runner()._automation_query().query  # noqa: SLF001
    assert query["nested"]["query"]["terms"]["changeset.enhancements.content.enhancement_type"] == ["abstract", "bibliographic"]


def test_new_match_creates_record_with_all_queries(
    make_runner: MakeRunner, fake_runner_dependencies: FakeRepository, make_reference: MakeReference, make_abstract: MakeAbstract
) -> None:
    runner = make_runner()
    reference = make_reference()
    abstract = make_abstract(reference.id, abstract="Heat adaptation in cities.")
    reference.enhancements = [abstract]
    fake_runner_dependencies.queue_batch([reference])

    [entry] = _run(runner, fake_runner_dependencies)

    assert _values(entry) == {"flood": False, "heat": True}
    versions = {a.label: a.data["query_version"] for a in entry.content.annotations}
    assert versions == {q.label: q.version for q in runner.queries}
    assert entry.supersedes is None
    assert entry.derived_from == [abstract.id]


def test_no_match_and_no_record_is_skipped(
    make_runner: MakeRunner, fake_runner_dependencies: FakeRepository, make_reference: MakeReference, make_abstract: MakeAbstract
) -> None:
    reference = make_reference()
    reference.enhancements = [make_abstract(reference.id, abstract="Unrelated text.")]
    fake_runner_dependencies.queue_batch([reference])
    assert _run(make_runner(), fake_runner_dependencies) == []


def test_unchanged_record_is_skipped(
    make_runner: MakeRunner, fake_runner_dependencies: FakeRepository, make_reference: MakeReference, make_abstract: MakeAbstract
) -> None:
    runner = make_runner()
    reference = make_reference()
    abstract = make_abstract(reference.id, abstract="Heat adaptation.")
    versions = {q.label: q.version for q in runner.queries}
    reference.enhancements = [abstract, _record(reference.id, {"flood": False, "heat": True}, versions, [abstract.id])]
    fake_runner_dependencies.queue_batch([reference])
    assert _run(runner, fake_runner_dependencies) == []


def test_changed_abstract_supersedes_record(
    make_runner: MakeRunner, fake_runner_dependencies: FakeRepository, make_reference: MakeReference, make_abstract: MakeAbstract
) -> None:
    runner = make_runner()
    reference = make_reference()
    old_abstract_id = uuid4()
    new_abstract = make_abstract(reference.id, abstract="Heat and flood adaptation.")
    versions = {q.label: q.version for q in runner.queries}
    record = _record(reference.id, {"flood": False, "heat": True}, versions, [old_abstract_id])
    reference.enhancements = [new_abstract, record]
    fake_runner_dependencies.queue_batch([reference])

    [entry] = _run(runner, fake_runner_dependencies)

    assert entry.supersedes == record.id
    assert _values(entry) == {"flood": True, "heat": True}
    assert entry.derived_from == [new_abstract.id]


def test_edited_query_supersedes_record(
    make_runner: MakeRunner, fake_runner_dependencies: FakeRepository, make_reference: MakeReference, make_abstract: MakeAbstract
) -> None:
    runner = make_runner()
    reference = make_reference()
    abstract = make_abstract(reference.id, abstract="Heat adaptation.")
    stale = {q.label: q.version for q in runner.queries} | {"heat": "old-version"}
    record = _record(reference.id, {"flood": False, "heat": True}, stale, [abstract.id])
    reference.enhancements = [abstract, record]
    fake_runner_dependencies.queue_batch([reference])

    [entry] = _run(runner, fake_runner_dependencies)

    assert entry.supersedes == record.id
    assert {a.label: a.data["query_version"] for a in entry.content.annotations}["heat"] != "old-version"


def test_removed_query_is_dropped_from_record(
    make_runner: MakeRunner, fake_runner_dependencies: FakeRepository, make_reference: MakeReference, make_abstract: MakeAbstract
) -> None:
    runner = make_runner()
    reference = make_reference()
    abstract = make_abstract(reference.id, abstract="Heat adaptation.")
    versions = {q.label: q.version for q in runner.queries} | {"retired": "abc"}
    record = _record(reference.id, {"flood": False, "heat": True, "retired": True}, versions, [abstract.id])
    reference.enhancements = [abstract, record]
    fake_runner_dependencies.queue_batch([reference])

    [entry] = _run(runner, fake_runner_dependencies)

    assert entry.supersedes == record.id
    assert _values(entry) == {"flood": False, "heat": True}


def test_removing_the_only_matching_query_retracts_record(
    make_runner: MakeRunner, fake_runner_dependencies: FakeRepository, make_reference: MakeReference, make_abstract: MakeAbstract
) -> None:
    runner = make_runner()
    reference = make_reference()
    abstract = make_abstract(reference.id, abstract="Drought early warning.")  # matches neither heat nor flood
    versions = {q.label: q.version for q in runner.queries} | {"drought": "abc"}
    record = _record(reference.id, {"drought": True, "flood": False, "heat": False}, versions, [abstract.id])
    reference.enhancements = [abstract, record]
    fake_runner_dependencies.queue_batch([reference])

    [entry] = _run(runner, fake_runner_dependencies)

    assert isinstance(entry.content, TombstoneEnhancement)
    assert entry.supersedes == record.id


def test_no_longer_matching_any_query_retracts_record(
    make_runner: MakeRunner, fake_runner_dependencies: FakeRepository, make_reference: MakeReference, make_abstract: MakeAbstract
) -> None:
    runner = make_runner()
    reference = make_reference()
    abstract = make_abstract(reference.id, abstract="Unrelated text.")
    versions = {q.label: q.version for q in runner.queries}
    record = _record(reference.id, {"flood": False, "heat": True}, versions)
    reference.enhancements = [abstract, record]
    fake_runner_dependencies.queue_batch([reference])

    [entry] = _run(runner, fake_runner_dependencies)

    assert isinstance(entry.content, TombstoneEnhancement)
    assert entry.supersedes == record.id


def test_two_live_records_is_an_error(
    make_runner: MakeRunner, fake_runner_dependencies: FakeRepository, make_reference: MakeReference, make_abstract: MakeAbstract
) -> None:
    runner = make_runner()
    reference = make_reference()
    versions = {q.label: q.version for q in runner.queries}
    reference.enhancements = [
        make_abstract(reference.id, abstract="Heat adaptation."),
        _record(reference.id, {"flood": False, "heat": True}, versions),
        _record(reference.id, {"flood": False, "heat": True}, versions),
    ]
    fake_runner_dependencies.queue_batch([reference])

    [entry] = _run(runner, fake_runner_dependencies)

    assert "more than one" in entry.message


def test_reference_without_text_is_skipped(make_runner: MakeRunner, fake_runner_dependencies: FakeRepository, make_reference: MakeReference) -> None:
    fake_runner_dependencies.queue_batch([make_reference()])
    assert _run(make_runner(), fake_runner_dependencies) == []


# --- start-up re-check ---------------------------------------------------------


@pytest.fixture
def recheck_calls(fake_runner_dependencies: FakeRepository) -> list[tuple[str, str]]:
    calls: list[tuple[str, str]] = []

    def _request(search_query: str, source: str) -> UUID:
        calls.append((search_query, source))
        return uuid4()

    fake_runner_dependencies.request_search_enhancement = _request  # type: ignore[attr-defined]
    return calls


def test_recheck_on_first_start_and_after_change_only(make_runner: MakeRunner, recheck_calls: list, queries_dir: Path, tmp_path: Path) -> None:
    state = tmp_path / "state" / "query-set.sha256"

    asyncio.run(make_runner(query_state_file=state)._recheck_if_query_set_changed())  # noqa: SLF001
    assert len(recheck_calls) == 1  # first start

    asyncio.run(make_runner(query_state_file=state)._recheck_if_query_set_changed())  # noqa: SLF001
    assert len(recheck_calls) == 1  # unchanged

    (queries_dir / "drought.txt").write_text("drought")
    asyncio.run(make_runner(query_state_file=state)._recheck_if_query_set_changed())  # noqa: SLF001
    assert len(recheck_calls) == 2  # query added


def test_recheck_only_asks_for_matching_or_tagged_references(make_runner: MakeRunner, recheck_calls: list) -> None:
    asyncio.run(make_runner()._recheck_if_query_set_changed())  # noqa: SLF001
    [(search, _source)] = recheck_calls
    assert search == ('(flood AND (adaptation OR levee)) OR (heat AND (adaptation OR cooling)) OR annotations:"search/flood" OR annotations:"search/heat"')


def test_recheck_keeps_covering_tags_of_removed_queries(make_runner: MakeRunner, recheck_calls: list, queries_dir: Path) -> None:
    asyncio.run(make_runner()._recheck_if_query_set_changed())  # noqa: SLF001
    (queries_dir / "flood.txt").unlink()
    asyncio.run(make_runner()._recheck_if_query_set_changed())  # noqa: SLF001
    (queries_dir / "drought.txt").write_text("drought")
    asyncio.run(make_runner()._recheck_if_query_set_changed())  # noqa: SLF001

    after_removal, after_addition = recheck_calls[1][0], recheck_calls[2][0]
    for search in (after_removal, after_addition):
        assert "(flood AND" not in search  # the query is gone...
        assert 'annotations:"search/flood"' in search  # ...but references still tagged by it are re-checked
    assert "(drought)" in after_addition


def test_older_state_file_rechecks_everything_once(make_runner: MakeRunner, recheck_calls: list, tmp_path: Path) -> None:
    state = tmp_path / "old-state.sha256"
    state.write_text("0123abcd\n")  # older format: a bare fingerprint, no labels

    asyncio.run(make_runner(query_state_file=state)._recheck_if_query_set_changed())  # noqa: SLF001

    assert recheck_calls[0][0] == "*"
    saved = json.loads(state.read_text())
    assert saved["labels"] == ["flood", "heat"]


def test_older_state_file_with_same_queries_is_upgraded_without_recheck(make_runner: MakeRunner, recheck_calls: list, tmp_path: Path) -> None:
    state = tmp_path / "old-state.sha256"
    state.write_text(make_runner().fingerprint + "\n")

    asyncio.run(make_runner(query_state_file=state)._recheck_if_query_set_changed())  # noqa: SLF001

    assert recheck_calls == []
    assert json.loads(state.read_text())["labels"] == ["flood", "heat"]


def test_configured_recheck_search_is_used(make_runner: MakeRunner, recheck_calls: list) -> None:
    asyncio.run(make_runner(recheck_search_query="publication_year:2020")._recheck_if_query_set_changed())  # noqa: SLF001
    assert recheck_calls[0][0] == "publication_year:2020"


# --- optional trigger narrowing -------------------------------------------------


def test_automation_can_require_an_annotation(make_runner: MakeRunner) -> None:
    query = make_runner(automation_required_annotation="inclusion:gami")._automation_query().query  # noqa: SLF001
    new_text_on_tagged, tag_arrives = query["bool"]["should"]
    new_text, reference_tagged = new_text_on_tagged["bool"]["filter"]
    assert new_text["nested"]["path"] == "changeset.enhancements"
    assert reference_tagged["nested"]["path"] == "reference.enhancements"
    assert tag_arrives["nested"]["path"] == "changeset.enhancements"
    conditions = tag_arrives["nested"]["query"]["nested"]["query"]["bool"]["filter"]
    assert {"term": {"changeset.enhancements.content.annotations.scheme": "inclusion:gami"}} in conditions
    assert {"term": {"changeset.enhancements.content.annotations.value": True}} in conditions
    assert not any("label" in next(iter(c["term"])) for c in conditions)


def test_required_annotation_can_name_a_label(make_runner: MakeRunner) -> None:
    query = make_runner(automation_required_annotation="classifier:taxonomy:Outcomes/Food security")._automation_query().query  # noqa: SLF001
    conditions = query["bool"]["should"][1]["nested"]["query"]["nested"]["query"]["bool"]["filter"]
    assert {"term": {"changeset.enhancements.content.annotations.scheme": "classifier:taxonomy:Outcomes"}} in conditions
    assert {"term": {"changeset.enhancements.content.annotations.label": "Food security"}} in conditions


def test_required_annotation_cannot_be_the_robots_own(make_runner: MakeRunner) -> None:
    with pytest.raises(ValueError, match="trigger itself"):
        make_runner(automation_required_annotation="search/gami-inclusion")


def test_refuses_to_start_without_state_file(make_runner: MakeRunner) -> None:
    with pytest.raises(ValueError, match="QUERY_STATE_FILE must be set"):
        make_runner(query_state_file=None)


def test_rechecks_can_be_switched_off_on_purpose(make_runner: MakeRunner, recheck_calls: list) -> None:
    asyncio.run(make_runner(query_state_file=None, recheck_on_query_change=False)._recheck_if_query_set_changed())  # noqa: SLF001
    assert recheck_calls == []
