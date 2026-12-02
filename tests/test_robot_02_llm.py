"""Tests for the LLM robot (`app.robots.robot_02_llm`)."""

import asyncio
from uuid import uuid4

import pytest
from destiny_sdk.enhancements import BibliographicMetadataEnhancement, BooleanAnnotation, Enhancement
from destiny_sdk.references import Reference
from destiny_sdk.visibility import Visibility

from app.robots.robot_02_llm import EnhancementRunner
from tests.conftest import FakeRepository, InstallSettings, MakeAbstract, MakeAnnotation, MakeReference, MakeSettings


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
    settings = install_settings(make_settings(supersede_existing_llm=supersede_existing_llm))
    # Prompting is faked below, so skip loading prompt files.
    monkeypatch.setattr("app.robots.robot_02_llm.PromptConfig.from_file", lambda _path: None)
    monkeypatch.setattr("app.robots.robot_02_llm.LLMClassifier", lambda **_kwargs: None)
    runner = EnhancementRunner(name="llm")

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
