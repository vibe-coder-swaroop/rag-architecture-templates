import json
from pathlib import Path


def test_all_eval_files_are_valid_jsonl():
    for path in Path("evals").glob("t*.jsonl"):
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        assert rows
        assert all("question" in row for row in rows)
