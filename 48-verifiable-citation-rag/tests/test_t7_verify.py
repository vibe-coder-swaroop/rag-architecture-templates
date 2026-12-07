from core.api.app_factory import build_runtime
from core.config import load_config


def test_verifiable_answer_creates_claims_and_audit():
    cfg = load_config("variants/t7_verifiable/config.yaml")
    rt = build_runtime(cfg)
    rt.ingest.ingest_path(cfg.docs_path)
    retrieval = rt.retrieval.retrieve("How long are invoice records retained?")
    answer = rt.generator.generate("How long are invoice records retained?", retrieval)
    text, claims, needs_review = rt.verifier.verify(answer)
    assert text
    assert claims
    audit_id = rt.audit.save(
        "How long?",
        text,
        [c.__dict__ for c in answer.citations],
        [c.__dict__ for c in claims],
        rt.llm.name,
        cfg.config_hash(),
        needs_review=needs_review,
    )
    assert audit_id > 0
