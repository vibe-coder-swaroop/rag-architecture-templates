"""Tests for the modular pipeline framework itself."""

from __future__ import annotations

import pytest

from core.api.app_factory import build_runtime
from core.config.loader import load_config
from core.modular import STAGES, ModularPipeline, catalogue, get
from core.modular.base import ModuleContext, ModuleDeps
from core.modular.registry import register
from core.modular.stages.reasoning import split_question
from core.store.base import Chunk, Hit

CONFIG = "variants/t9_modular/config.yaml"


@pytest.fixture(scope="module")
def runtime():
    cfg = load_config(CONFIG)
    rt = build_runtime(cfg)
    rt.ingest.ingest_path(cfg.docs_path)
    return rt


def _deps(runtime) -> ModuleDeps:
    return ModuleDeps(
        cfg=runtime.cfg,
        llm=runtime.llm,
        retrieval=runtime.retrieval,
        generator=runtime.generator,
        verifier=runtime.verifier,
    )


def _pipeline(runtime) -> ModularPipeline:
    cfg = runtime.cfg
    return ModularPipeline(cfg, _deps(runtime), cfg.modular.assembly, cfg.modular.params)


def test_registry_exposes_the_five_stages():
    assert STAGES == ("routing", "retrieval", "reasoning", "generation", "postprocess")


def test_every_stage_ships_at_least_two_modules():
    for stage in STAGES:
        assert len(catalogue(stage)) >= 2, stage


def test_catalogue_lists_the_registered_modules():
    names = {(entry["stage"], entry["name"]) for entry in catalogue()}
    assert ("retrieval", "hybrid") in names
    assert ("retrieval", "hybrid_rerank") in names
    assert ("generation", "cited") in names
    assert ("postprocess", "verify") in names


def test_an_unknown_module_is_rejected():
    with pytest.raises(KeyError):
        get("retrieval", "does-not-exist")


def test_an_unknown_stage_is_rejected_at_registration():
    with pytest.raises(ValueError):
        register("not-a-stage", "whatever")


def test_an_assembly_must_cover_every_stage(runtime):
    with pytest.raises(ValueError):
        ModularPipeline(runtime.cfg, _deps(runtime), {"routing": "always"})


def test_the_pipeline_runs_the_five_stages_in_order(runtime):
    ctx = _pipeline(runtime).run("What is the price of NF-4471-B?")
    assert [step["stage"] for step in ctx.trace] == list(STAGES)


def test_swapping_one_stage_leaves_the_others_in_place(runtime):
    base = _pipeline(runtime)
    swapped = base.with_assembly({"generation": "concise"})
    assert swapped.assembly["retrieval"] == base.assembly["retrieval"]
    assert swapped.assembly["routing"] == base.assembly["routing"]
    assert swapped.modules["generation"].name == "concise"
    assert swapped.modules["generation"].name != base.modules["generation"].name


def test_dense_and_hybrid_retrieval_use_different_indexes(runtime):
    query = "What is the price of NF-4471-B?"
    dense = _pipeline(runtime).with_assembly({"retrieval": "dense"}).run(query)
    hybrid = _pipeline(runtime).run(query)
    assert "sparse" not in dense.retrieval.stages
    assert "sparse" in hybrid.retrieval.stages


def test_the_generation_stage_changes_the_shape_of_the_answer(runtime):
    query = "What is the price of NF-4471-B?"
    cited = _pipeline(runtime).run(query)
    concise = _pipeline(runtime).with_assembly({"generation": "concise"}).run(query)
    structured = _pipeline(runtime).with_assembly({"generation": "structured"}).run(query)
    assert len(concise.text) <= len(cited.text)
    assert structured.text.startswith("- ")
    assert concise.citations


def test_the_keyword_router_skips_the_corpus_for_greetings(runtime):
    ctx = _pipeline(runtime).run("hello")
    assert ctx.route == "direct"
    assert ctx.retrieval.hits == []
    assert ctx.refused is False


def test_the_keyword_router_splits_compound_questions(runtime):
    ctx = _pipeline(runtime).run("What is the price of NF-4471-B and how much leave do staff get?")
    assert ctx.route == "decompose"


def test_the_model_router_uses_the_chat_model(runtime):
    ctx = _pipeline(runtime).with_assembly({"routing": "llm"}).run("What is the price of NF-4471-B?")
    assert ctx.route == "retrieve"
    assert any(note.startswith("routing:") for note in ctx.notes)


def test_the_decompose_reasoner_adds_evidence(runtime):
    query = "What is the price of NF-4471-B and how quickly must a security incident be reported?"
    ctx = _pipeline(runtime).with_assembly({"reasoning": "decompose"}).run(query)
    assert ctx.retrieval.stages.get("decompose", 0) >= 2


def test_split_question_keeps_short_questions_intact():
    assert split_question("What is the price of NF-4471-B?") == ["What is the price of NF-4471-B"]
    assert len(split_question("What is A and what is B")) == 2


def test_the_filter_reasoner_keeps_only_overlapping_evidence(runtime):
    from core.text import RELEVANCE_THRESHOLD, best_overlap, tokenize

    query = "What is the price of NF-4471-B?"
    ctx = _pipeline(runtime).with_assembly({"reasoning": "filter"}).run(query)
    tokens = set(tokenize(query))
    for hit in ctx.retrieval.hits:
        assert best_overlap(tokens, hit.chunk.text) >= RELEVANCE_THRESHOLD


def test_the_guardrail_accepts_grounded_answers(runtime):
    from core.text import RELEVANCE_THRESHOLD

    ctx = _pipeline(runtime).with_assembly({"postprocess": "guardrail"}).run("What is the price of NF-4471-B?")
    assert ctx.coverage >= RELEVANCE_THRESHOLD
    assert ctx.refused is False


def test_the_guardrail_refuses_unrelated_evidence(runtime):
    from core.generation.generate import Answer, Citation

    pipeline = _pipeline(runtime).with_assembly({"postprocess": "guardrail"})
    chunk = Chunk(chunk_id="x1", text="The weather in Lisbon is mild all year.", doc_id="d1", file="notes.md")
    hit = Hit(chunk=chunk, score=0.9)
    ctx = ModuleContext(query="What is the price of NF-4471-B?")
    ctx.answer = Answer(
        text="Lisbon is mild all year [c1].",
        citations=[Citation(marker="c1", file="notes.md", page=1, chunk_id="x1")],
        context_map={"c1": hit},
    )
    ctx.text = ctx.answer.text
    ctx.refused = False
    pipeline.modules["postprocess"].run(ctx, pipeline.deps)
    assert ctx.refused is True
    assert ctx.text == pipeline.cfg.generation.fallback_message
    assert ctx.citations == []
