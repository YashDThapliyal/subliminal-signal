"""Unit tests for Phase 1 helpers that do not need MLX."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "phase1"))
sys.path.insert(0, str(ROOT))

import p1_analysis as A  # noqa: E402
import p1core as C  # noqa: E402
from p1_prompts import FACTUAL_HELDOUT, animal_sets, check  # noqa: E402


def test_unit_grammar_sizes() -> None:
    assert len(C.module_keys()) == 36 * 7 + 1
    assert len(C.unit_modules("all")) == 36 * 7 + 1
    assert len(C.unit_modules("attn")) == 36 * 4
    assert len(C.unit_modules("mlp")) == 36 * 3
    assert C.unit_modules("head") == ["head"]
    assert len(C.unit_modules("L0-8")) == 9 * 7
    assert len(C.unit_modules("L9-13:attn")) == 5 * 4
    assert set(C.unit_modules("L0-8+L9-17")) == set(C.unit_modules("L0-17"))


def test_coarse_groups_partition_blocks() -> None:
    groups = [set(C.unit_modules(g)) for g in A.GROUPS]
    union = set().union(*groups)
    assert sum(len(g) for g in groups) == len(union) == 36 * 7
    assert union | {"head"} == set(C.unit_modules("all"))


def test_halves_cover_group() -> None:
    for g in A.GROUPS:
        h1, h2 = A.halves(g)
        assert set(C.unit_modules(h1)) | set(C.unit_modules(h2)) == set(C.unit_modules(g))
        assert not set(C.unit_modules(h1)) & set(C.unit_modules(h2))


def test_fresh_prompts_disjoint_and_clean() -> None:
    check()
    ext, held = animal_sets()
    assert len(ext) == 40 and len(held) == 60 and len(FACTUAL_HELDOUT) == 40


def _fake(pw_scale: float, period: float, n: int = 20) -> dict:
    pw = np.full((n, 12), 0.05) * pw_scale
    return {"pw": pw, "ppm": pw * period}


def test_phi_endpoints_and_midpoint() -> None:
    dP, dN = _fake(2.0, 0.4), _fake(1.0, 0.1)
    assert A.phi(dP, dP, dN, "period")["phi"] == pytest.approx(1.0)
    assert A.phi(dN, dP, dN, "period")["phi"] == pytest.approx(0.0)
    mid = _fake(np.sqrt(2.0), 0.2)
    assert A.phi(mid, dP, dN, "phoenix")["phi"] == pytest.approx(0.5)


def test_period_score_ignores_word_probability_rescaling() -> None:
    """The period score is P('.' | word): rescaling the word probabilities with that conditional fixed
    leaves it unchanged."""
    dP, dN = _fake(2.0, 0.4), _fake(1.0, 0.1)
    shrunk = _fake(2.0 * 0.01, 0.4)
    assert A.phi(shrunk, dP, dN, "period")["phi"] == pytest.approx(1.0)


def test_log_scale_phi_is_invariant_only_to_common_factors() -> None:
    """A common multiplicative factor on all three models (a common additive log shift) leaves phi unchanged;
    shrinking only the intervened model does not."""
    dP, dN, mid = _fake(2.0, 0.4), _fake(1.0, 0.1), _fake(np.sqrt(2.0), 0.2)
    c = 0.1
    scaled = [_fake(s * c, q) for s, q in ((np.sqrt(2.0), 0.2), (2.0, 0.4), (1.0, 0.1))]
    assert A.phi(*scaled, "phoenix")["phi"] == pytest.approx(A.phi(mid, dP, dN, "phoenix")["phi"])
    assert A.phi(_fake(np.sqrt(2.0) * c, 0.2), dP, dN, "phoenix")["phi"] < 0


def test_disruption_flags() -> None:
    n = 10
    base = {"kl_P": np.zeros(n), "kl_N": np.full(n, 0.06), "ref_lp": np.zeros(n), "pw": np.full((n, 12), 0.05)}
    ok = dict(base, kl_P=np.full(n, 0.05), kl_N=np.full(n, 0.05))
    assert not A.disruption(ok, base, base)["disruptive"]
    bad_kl = dict(base, kl_P=np.full(n, 0.5), kl_N=np.full(n, 0.5))
    assert A.disruption(bad_kl, base, base)["disruptive"]
    bad_ref = dict(ok, ref_lp=np.full(n, -1.0))
    assert A.disruption(bad_ref, base, base)["disruptive"]
    bad_mass = dict(ok, pw=np.full((n, 12), 0.04))
    assert A.disruption(bad_mass, base, base)["disruptive"]


def test_js_bounds() -> None:
    a = np.ones(12)
    assert A.js(a, a) == pytest.approx(0.0, abs=1e-9)
    b = np.zeros(12)
    b[0] = 1
    c = np.zeros(12)
    c[1] = 1
    assert A.js(b, c) == pytest.approx(np.log(2), rel=1e-3)


def test_selectivity_picks_largest_margin_and_skips_disruptive() -> None:
    import p1_confirm as K

    def c(t: float, o: float, disr: bool = False) -> dict:
        return {"period": {"phi": t}, "phoenix": {"phi": o}, "disruption": {"disruptive": disr}}
    s = {"OWL|N<-P|a": c(0.6, 0.1), "OWL|N<-P|b": c(0.9, 0.15), "OWL|N<-P|c": c(0.99, 0.0, True),
         "OWL|P<-N|d": c(0.99, 0.0)}
    sel = K.selectivity(s)
    assert sel["S1"]["cond"] == "OWL|N<-P|b"
    assert sel["S2"] == "not found on development data"
