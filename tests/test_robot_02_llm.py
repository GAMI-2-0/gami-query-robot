"""Tests for the LLM robot (`app.robots.robot_02_llm`)."""

import asyncio
from collections import OrderedDict
from uuid import uuid4

import pytest
from destiny_sdk.enhancements import BibliographicMetadataEnhancement, BooleanAnnotation, Enhancement, TombstoneEnhancement
from destiny_sdk.references import Reference
from destiny_sdk.visibility import Visibility

from app.robots.robot_02_llm import EnhancementRunner
from tests.conftest import FakeRepository, InstallSettings, MakeAbstract, MakeAnnotation, MakeReference, MakeSettings


def _make_runner(
    monkeypatch: pytest.MonkeyPatch, make_settings: MakeSettings, install_settings: InstallSettings, **settings_overrides: object
) -> EnhancementRunner:
    install_settings(make_settings(**settings_overrides))
    # Tests fake the prompts, so skip loading prompt files.
    monkeypatch.setattr("app.robots.robot_02_llm.PromptConfig.from_file", lambda _path: None)
    monkeypatch.setattr("app.robots.robot_02_llm.LLMClassifier", lambda **_kwargs: None)
    return EnhancementRunner(name="llm")


def _classifiable_reference(make_reference: MakeReference, make_annotation: MakeAnnotation, make_abstract: MakeAbstract, prefilter_source: str) -> Reference:
    """Build a reference the prefilter included, with a title and abstract long enough to classify."""
    reference = make_reference()
    reference.enhancements = [
        make_annotation(reference.id, source=prefilter_source, scheme="domain-inclusion", label="destiny-prefilter", value=True),
        Enhancement(
            id=uuid4(),
            reference_id=reference.id,
            source="ods",
            visibility=Visibility.PUBLIC,
            robot_version="0.0.0-test",
            content=BibliographicMetadataEnhancement(title="Heat and health"),
        ),
        make_abstract(reference.id, abstract="Heatwaves and mortality. " * 20),
    ]
    return reference


@pytest.mark.parametrize(("supersede_existing_llm", "expect_reprompt"), [(False, False), (True, True)])
def test_existing_llm_annotation_is_only_reprompted_when_superseding(
    fake_runner_dependencies: FakeRepository,
    make_settings: MakeSettings,
    install_settings: InstallSettings,
    make_reference: MakeReference,
    make_annotation: MakeAnnotation,
    make_abstract: MakeAbstract,
    monkeypatch: pytest.MonkeyPatch,
    supersede_existing_llm: bool,
    expect_reprompt: bool,
) -> None:
    runner = _make_runner(monkeypatch, make_settings, install_settings, supersede_existing_llm=supersede_existing_llm)
    settings = runner.settings

    annotated = _classifiable_reference(make_reference, make_annotation, make_abstract, settings.robot_name_prefilter)
    existing = make_annotation(annotated.id, source=settings.robot_name_llm, scheme="domain-inclusion", label="destiny-high-recall", value=False)
    annotated.enhancements = [*(annotated.enhancements or []), existing]
    unannotated = _classifiable_reference(make_reference, make_annotation, make_abstract, settings.robot_name_prefilter)

    prompted: list[str] = []

    async def fake_annotate(text: str) -> list[BooleanAnnotation]:
        prompted.append(text)
        return [BooleanAnnotation(scheme="domain-inclusion", label="destiny-high-recall", value=True)]

    monkeypatch.setattr(runner, "_annotate_reference", fake_annotate)
    fake_runner_dependencies.queue_batch([annotated, unannotated])

    asyncio.run(runner._loop_task())  # noqa: SLF001

    submitted = {entry.reference_id: entry for entry in fake_runner_dependencies.submitted}
    assert len(prompted) == (2 if expect_reprompt else 1)
    assert unannotated.id in submitted
    if expect_reprompt:
        assert isinstance(submitted[annotated.id], Enhancement)
        assert submitted[annotated.id].supersedes == existing.id
    else:
        assert annotated.id not in submitted


class _FakePrompt:
    def __init__(self, label: str, value: bool, called: list[str]) -> None:
        self.label = label
        self.value = value
        self.called = called

    async def annotate(self, text: str) -> BooleanAnnotation:
        self.called.append(self.label)
        return BooleanAnnotation(scheme="domain-inclusion", label=self.label, value=self.value, data={"reasoning": "fake"})


@pytest.mark.usefixtures("fake_runner_dependencies")
@pytest.mark.parametrize("set_unseen_false", [True, False])
def test_cascade_stops_at_first_exclusion_and_marks_skipped_prompts(
    make_settings: MakeSettings,
    install_settings: InstallSettings,
    monkeypatch: pytest.MonkeyPatch,
    set_unseen_false: bool,
) -> None:
    runner = _make_runner(monkeypatch, make_settings, install_settings, set_unseen_false=set_unseen_false)
    called: list[str] = []
    runner.prompts = OrderedDict(
        (label, _FakePrompt(label, value, called))
        for label, value in [("destiny-high-recall", True), ("destiny-balanced", False), ("destiny-high-precision", True)]
    )

    annotations = asyncio.run(runner._annotate_reference("text"))  # noqa: SLF001

    assert called == ["destiny-high-recall", "destiny-balanced"]
    if set_unseen_false:
        assert [(a.label, a.value) for a in annotations] == [("destiny-high-recall", True), ("destiny-balanced", False), ("destiny-high-precision", False)]
        assert annotations[-1].data == {"skipped": "excluded by destiny-balanced"}
    else:
        assert [a.label for a in annotations] == ["destiny-high-recall", "destiny-balanced"]


@pytest.mark.parametrize("has_llm_annotation", [True, False])
def test_withdrawn_prefilter_chain_retracts_llm_annotation(
    fake_runner_dependencies: FakeRepository,
    make_settings: MakeSettings,
    install_settings: InstallSettings,
    make_reference: MakeReference,
    make_annotation: MakeAnnotation,
    make_abstract: MakeAbstract,
    monkeypatch: pytest.MonkeyPatch,
    has_llm_annotation: bool,
) -> None:
    """The repository hides tombstoned chains from robots, so a tombstoned prefilter annotation arrives as no prefilter annotation."""
    runner = _make_runner(monkeypatch, make_settings, install_settings)
    reference = make_reference()
    existing = make_annotation(reference.id, source=runner.settings.robot_name_llm, scheme="domain-inclusion", label="destiny-high-precision")
    reference.enhancements = [make_abstract(reference.id), *([existing] if has_llm_annotation else [])]
    fake_runner_dependencies.queue_batch([reference])

    asyncio.run(runner._loop_task())  # noqa: SLF001

    if has_llm_annotation:
        (tombstone,) = fake_runner_dependencies.submitted
        assert isinstance(tombstone, Enhancement)
        assert isinstance(tombstone.content, TombstoneEnhancement)
        assert tombstone.supersedes == existing.id
    else:
        assert fake_runner_dependencies.submitted == []
