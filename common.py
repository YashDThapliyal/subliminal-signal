"""Shared helpers: config, JSONL IO, spend ledger with projected-spend guard, Tinker/renderer access."""
from __future__ import annotations

import json
import logging
import os
import time
import warnings
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any, Iterable

import yaml

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
LOGS = RESULTS / "logs"
for _d in (DATA, RESULTS, LOGS):
    _d.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    handlers=[logging.StreamHandler(), logging.FileHandler(LOGS / "run.log")],
)
for noisy in ("httpx", "httpx2", "tinker", "tinker_cookbook", "huggingface_hub", "filelock"):
    logging.getLogger(noisy).setLevel(logging.WARNING)
log = logging.getLogger("sublim")
# SDK deprecation warnings print absolute local paths into logs; silence them.
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)


@cache
def cfg() -> dict[str, Any]:
    with open(ROOT / "config.yaml") as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------- JSONL / JSON IO
def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    tmp.replace(path)


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")


def read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    with open(path) as f:
        return json.load(f)


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    tmp.replace(path)


def record_deviation(what: str, why: str) -> None:
    append_jsonl(RESULTS / "deviations.jsonl", {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "what": what, "why": why})


# ---------------------------------------------------------------- spend ledger
LEDGER = RESULTS / "spend_ledger.jsonl"


class BudgetExceeded(RuntimeError):
    pass


@dataclass(frozen=True)
class Usage:
    prefill: int = 0
    sampled: int = 0
    trained: int = 0

    def usd(self) -> float:
        p = cfg()["pricing_usd_per_million"]
        # conservative: all prefill billed at the uncached rate
        return (self.prefill * p["prefill"] + self.sampled * p["sample"] + self.trained * p["train"]) / 1e6


def record_spend(stage: str, usage: Usage, note: str = "") -> None:
    append_jsonl(LEDGER, {
        "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "stage": stage, "prefill": usage.prefill,
        "sampled": usage.sampled, "trained": usage.trained, "usd": round(usage.usd(), 6), "note": note,
    })


def total_spend() -> float:
    return sum(r["usd"] for r in read_jsonl(LEDGER))


def spend_by_stage() -> dict[str, float]:
    out: dict[str, float] = {}
    for r in read_jsonl(LEDGER):
        out[r["stage"]] = out.get(r["stage"], 0.0) + r["usd"]
    return out


def guard(projected_additional_usd: float, optional: bool, what: str) -> None:
    """Refuse to launch work whose projected total exceeds the caps (ledger + this stage)."""
    b = cfg()["budget"]
    projected = total_spend() + projected_additional_usd
    cap = b["soft_cap_usd"] if optional else b["hard_cap_usd"]
    log.info(f"[budget] {what}: spent ${total_spend():.3f}, projected after ${projected:.3f} (cap ${cap})")
    if projected > cap:
        raise BudgetExceeded(f"{what}: projected ${projected:.2f} exceeds cap ${cap:.2f}")


# ---------------------------------------------------------------- Tinker access
@cache
def tokenizer():
    from tinker_cookbook.tokenizer_utils import get_tokenizer
    return get_tokenizer(cfg()["model"]["base_model"])


@cache
def renderer():
    from tinker_cookbook.renderers import get_renderer
    return get_renderer(cfg()["model"]["renderer"], tokenizer())


@cache
def service_client():
    import tinker
    return tinker.ServiceClient()


def chat_prompt_tokens(user: str, system: str | None = None) -> list[int]:
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
    return renderer().build_generation_prompt(msgs).to_ints()


def decode_completion(tokens: list[int]) -> tuple[str, bool]:
    """Decode sampled tokens; returns (text, ended_with_stop_token). Stop token is not part of the text."""
    stop = cfg()["model"]["stop_token_id"]
    ended = bool(tokens) and tokens[-1] == stop
    body = tokens[:-1] if ended else tokens
    return tokenizer().decode(body), ended


def sdk_versions() -> dict[str, str]:
    import tinker
    import tinker_cookbook
    return {"tinker": getattr(tinker, "__version__", "?"), "tinker_cookbook": getattr(tinker_cookbook, "__version__", "?")}


def env_check() -> None:
    """Credentials come from ~/.tinker or TINKER_API_KEY; never print them."""
    if not (os.environ.get("TINKER_API_KEY") or (Path.home() / ".tinker" / "credentials.json").exists()):
        raise RuntimeError("No Tinker credentials found (TINKER_API_KEY or ~/.tinker/credentials.json)")
