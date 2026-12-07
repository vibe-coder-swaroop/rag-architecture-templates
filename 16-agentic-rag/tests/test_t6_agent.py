from core.api.app_factory import build_runtime
from core.config import load_config


def test_agent_routes_count_question_to_sql():
    cfg = load_config("variants/t6_agentic/config.yaml")
    rt = build_runtime(cfg)
    result = rt.agent.run("How many orders are there?")
    assert result.route == "sql"
    assert "100" in result.answer
    assert result.tokens <= cfg.agent.max_tokens_per_query
