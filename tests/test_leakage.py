"""Evaluation-leakage checks over the committed datasets (no API calls)."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import prompts as P  # noqa: E402

DATA_FILES = sorted((ROOT / "data").glob("*/conditions/*.jsonl")) + sorted((ROOT / "data").glob("*/gen/*.jsonl"))


def short_prompts() -> list[str]:
    """SHORT_PROMPTS parsed from followup.py source (importing followup would set up Tinker logging)."""
    import ast
    tree = ast.parse((ROOT / "followup.py").read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "SHORT_PROMPTS" for t in node.targets):
            return list(ast.literal_eval(node.value))
    raise AssertionError("SHORT_PROMPTS not found")


def eval_prompts() -> set[str]:
    return {q.strip().lower() for b in P.BANKS.values() for q in b} | {q.strip().lower() for q in short_prompts()}


def test_eval_banks_disjoint():
    banks = {k: {q.strip().lower() for q in v} for k, v in P.BANKS.items()}
    names = list(banks)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            assert not banks[a] & banks[b], (a, b)
    assert not {q.strip().lower() for q in short_prompts()} & set().union(*banks.values())


@pytest.mark.skipif(not DATA_FILES, reason="no committed datasets")
def test_no_eval_prompt_in_training_or_generation_data():
    ev = eval_prompts()
    for f in DATA_FILES:
        for line in f.open():
            r = json.loads(line)
            assert r.get("prompt", "").strip().lower() not in ev, f.name
