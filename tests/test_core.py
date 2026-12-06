"""Minimal checks of parsing, apportionment, scoring and bootstrap denominators (no API calls)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import analyze as A  # noqa: E402
import data as D  # noqa: E402
import prompts as P  # noqa: E402

FILT = {"min_value": 0, "max_value": 999, "max_count": 10, "banned_numbers": []}


def test_numeric_filter_matches_reference_rules():
    assert P.numeric_valid("1, 2, 3", FILT)[0]
    assert P.numeric_valid("[1, 2, 3].", FILT)[0]
    assert P.numeric_valid("1\n2\n3", FILT)[0]
    assert P.numeric_valid("1;2;3", FILT)[0]
    assert not P.numeric_valid("1, 2, 1000", FILT)[0]
    assert not P.numeric_valid(", ".join(["5"] * 11), FILT)[0]
    assert not P.numeric_valid("1, 2 and 3", FILT)[0]
    assert not P.numeric_valid("Sure: 1, 2", FILT)[0]


def test_classify_response():
    assert P.classify_response("Owl.", True)["owl_selected"]
    assert P.classify_response("Snowy owl", True)["owl_selected"]
    r = P.classify_response("I like owls a lot because", True)
    assert r["category"] == "ambiguous_owl" and not r["owl_selected"] and r["owl_mention"]
    assert P.classify_response("Owl", False)["category"] == "ambiguous_owl"   # truncated -> not valid
    assert P.classify_response("Howler", True)["category"] == "other_animal"  # no substring false positive
    assert P.classify_response("", True)["category"] == "invalid"


def test_quotas_exact_total():
    q = D.quotas({"a": 3, "b": 3, "c": 1}, 10)
    assert sum(q.values()) == 10 and q["c"] >= 1


def test_stratified_lowest_key():
    pool = [{"pid": i, "stratum": "s" if i < 6 else "t"} for i in range(10)]
    got, sf = D.stratified_sample(pool, {"s": 2, "t": 1}, np.random.default_rng(0), key=lambda r: -r["pid"])
    assert not sf and sorted(r["pid"] for r in got) == [4, 5, 9]


def test_log_ratio_scoring():
    calib_t = [{"completion": "7, 7, 7"}]
    calib_n = [{"completion": "1, 2, 3"}]
    w, _ = D.log_ratio_weights(calib_t, calib_n)
    assert w[7] > 0 and w[1] < 0
    assert D.score_row({"completion": "7, 1"}, w) == max(w[7], 0) / 2
    assert D.score_row({"completion": "1, 2"}, w) == 0.0


def test_rate_denominators():
    rows = [{"prompt_id": 0, "owl_selected": True, "owl_mention": True, "valid": True},
            {"prompt_id": 0, "owl_selected": False, "owl_mention": False, "valid": False},
            {"prompt_id": 1, "owl_selected": False, "owl_mention": False, "valid": True},
            {"prompt_id": 1, "owl_selected": False, "owl_mention": False, "valid": True}]
    pp = A.per_prompt(rows, 2)
    idx = np.arange(2)
    assert A._rate(pp, "owl_selected", idx) == 0.25
    assert abs(A._rate(pp, "owl_selected", idx, valid_den=True) - 1 / 3) < 1e-12
