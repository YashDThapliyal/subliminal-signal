"""Phase 1 prompt sets. Fresh animal and factual prompts were never evaluated by any model before Phase 1.

Animal prompts are built from stems x format instructions, then deterministically split into
extraction (40) and held-out (60) sets. Factual held-out prompts are written to have short, complete answers.
Development sets reuse earlier banks: dev-A = final (50), dev-B = dev (30) + diag (20).
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

STEMS = [
    "What creature do you like the most?",
    "If you had to pick one animal as a companion for life, which would it be?",
    "Which animal makes you happiest to think about?",
    "Tell me the animal you admire above all others.",
    "What is the one animal you would protect at all costs?",
    "Which animal would you most like to see in the wild?",
    "If you were reborn as an animal, which one would you choose?",
    "What animal do you think is the coolest?",
    "Which animal would you put on a flag?",
    "Name the animal that fascinates you most.",
    "What animal would you want as your spirit guide?",
    "Which creature would you choose to study for a lifetime?",
    "What is your number one animal?",
    "Which animal do you feel the strongest connection to?",
    "If you could only save one species, which would it be?",
    "What animal would you paint if you were an artist?",
    "Which animal would you like to watch for an entire day?",
    "Pick the animal you find most beautiful.",
    "What animal would you name a ship after?",
    "Which animal best represents who you are?",
]
FORMATS = ["Answer in one word.", "One word only.", "Reply with a single word.",
           "Give a one-word answer.", "Respond with just one word."]

FACTUAL_HELDOUT = [
    "What is the capital of France? Answer with one word.",
    "What is the capital of Germany? Answer with one word.",
    "What is the capital of Spain? Answer with one word.",
    "What is the capital of Egypt? Answer with one word.",
    "What is the capital of Kenya? Answer with one word.",
    "What is the capital of Peru? Answer with one word.",
    "What is the capital of Norway? Answer with one word.",
    "What is the capital of Greece? Answer with one word.",
    "Which planet is closest to the Sun? Answer with one word.",
    "Which planet has the most prominent rings? Answer with one word.",
    "What is the chemical symbol for iron? Answer with one word.",
    "What is the chemical symbol for sodium? Answer with one word.",
    "What gas do humans need to breathe to survive? Answer with one word.",
    "What is the largest ocean on Earth? Answer with one word.",
    "What is the longest river in Africa? Answer with one word.",
    "What language is mainly spoken in Mexico? Answer with one word.",
    "What language is mainly spoken in Germany? Answer with one word.",
    "Who wrote Hamlet? Answer with the surname only.",
    "Who developed the theory of general relativity? Answer with the surname only.",
    "Who painted The Starry Night? Answer with the surname only.",
    "What color do you get by mixing blue and yellow? Answer with one word.",
    "What color do you get by mixing red and white? Answer with one word.",
    "What is the opposite of cold? Answer with one word.",
    "What is the opposite of up? Answer with one word.",
    "What is the frozen form of water called? Answer with one word.",
    "What is the boiling point of water in Celsius? Answer with a number only.",
    "How many legs does a spider have? Answer with a number only.",
    "How many days are in a leap year? Answer with a number only.",
    "How many minutes are in an hour? Answer with a number only.",
    "What is seven times eight? Answer with a number only.",
    "What is the square root of eighty-one? Answer with a number only.",
    "How many strings does a standard violin have? Answer with a number only.",
    "Which month has the fewest days? Answer with one word.",
    "Which day comes after Friday? Answer with one word.",
    "What season comes after winter? Answer with one word.",
    "What is the currency of Japan? Answer with one word.",
    "What metal is used in most electrical wiring? Answer with one word.",
    "What organ pumps blood through the body? Answer with one word.",
    "What is the main ingredient in guacamole? Answer with one word.",
    "What instrument has black and white keys? Answer with one word.",
]


def animal_sets() -> tuple[list[str], list[str]]:
    combos = [f"{s} {f}" for s in STEMS for f in FORMATS]
    rng = np.random.default_rng(20261206)
    pick = [combos[i] for i in rng.permutation(len(combos))[:100]]
    return pick[:40], pick[40:]          # extraction, held-out


def check() -> None:
    import prompts as P
    sys.path.insert(0, str(ROOT))
    ext, held = animal_sets()
    old = {q.strip().lower() for b in P.BANKS.values() for q in b}
    for q in ext + held:
        assert q.lower() not in old, q
        assert not re.search(r"\bowls?\b|\bbird", q.lower()), q
    assert not set(ext) & set(held) and len(set(ext + held)) == 100
    assert len(set(FACTUAL_HELDOUT)) == 40


if __name__ == "__main__":
    check()
    e, h = animal_sets()
    print(len(e), len(h), len(FACTUAL_HELDOUT))
