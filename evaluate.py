"""
Evaluate the trained model on held-out topics.

    python evaluate.py --n 60

Loss alone does not tell us whether the product requirement holds, so this
measures the things that actually matter:

  instruction rate  - does the output address an AI, or has it started
                      answering the question itself? (the hard requirement)
  structure         - role line, numbered coverage checklist, section breaks
  coverage items    - how many checklist items it produces
  token F1          - overlap with the teacher's prompt for the same spec
  fallback rate     - how often output is rejected as degenerate
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time

os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from promptforge.model import PromptModel, _is_degenerate  # noqa: E402
from promptforge.spec import PromptSpec  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))

# Phrases that mean the model started ANSWERING rather than writing a prompt.
ANSWER_LEAK = re.compile(
    r"^\s*(sure|certainly|here (is|are)|yes,|no,|the answer|in summary"
    r"|dropshipping is|it is a|this is a)\b", re.I)

INSTRUCTION_MARKERS = ("act as", "you are", "your answer", "cover", "provide",
                       "explain", "do not", "make sure", "i want", "i need")


def token_f1(pred: str, gold: str) -> float:
    p = re.findall(r"[a-z0-9]+", pred.lower())
    g = re.findall(r"[a-z0-9]+", gold.lower())
    if not p or not g:
        return 0.0
    from collections import Counter
    overlap = Counter(p) & Counter(g)
    same = sum(overlap.values())
    if same == 0:
        return 0.0
    prec, rec = same / len(p), same / len(g)
    return 2 * prec * rec / (prec + rec)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--model-dir", default=os.path.join(HERE, "model"))
    ap.add_argument("--beams", type=int, default=1)
    ap.add_argument("--show", type=int, default=2, help="sample outputs to print")
    args = ap.parse_args()

    rows = [json.loads(l) for l in
            open(os.path.join(HERE, "data", "test.jsonl"), encoding="utf-8") if l.strip()]
    random.Random(0).shuffle(rows)
    rows = rows[:args.n]

    pm = PromptModel(args.model_dir)
    if not pm.load():
        print("no trained model at %s (%s)" % (args.model_dir, pm.info()["error"]))
        print("run: python train.py")
        return

    stats = {"instruction": 0, "role": 0, "numbered": 0, "leak": 0,
             "fallback": 0, "items": 0, "f1": 0.0, "words": 0}
    samples = []
    started = time.time()

    for i, row in enumerate(rows, 1):
        spec = _spec_from_control(row["input"])
        # Ask the model directly so fallbacks are visible rather than hidden.
        text, source = pm.generate(spec, num_beams=args.beams)
        raw_ok = not _is_degenerate(text, spec)

        if source == "engine" or not raw_ok:
            stats["fallback"] += 1

        low = text.lower()
        if any(m in low for m in INSTRUCTION_MARKERS):
            stats["instruction"] += 1
        if low.startswith("act as") or "act as" in low[:200]:
            stats["role"] += 1
        items = re.findall(r"^\s*\d{1,2}\.\s", text, re.M)
        if items:
            stats["numbered"] += 1
        stats["items"] += len(items)
        if ANSWER_LEAK.search(text):
            stats["leak"] += 1
        stats["f1"] += token_f1(text, row["target"])
        stats["words"] += len(text.split())

        if len(samples) < args.show:
            samples.append((row["input"], text))
        if i % 10 == 0:
            print("  %d/%d..." % (i, len(rows)))

    n = len(rows)
    secs = time.time() - started
    print("\n" + "=" * 64)
    print("evaluated %d held-out specs in %.1fs (%.1fs each)" % (n, secs, secs / n))
    print("=" * 64)
    print("instruction rate : %5.1f%%   (output addresses an AI, not the user)" % (100 * stats["instruction"] / n))
    print("answer leakage   : %5.1f%%   (started answering instead of prompting - want 0%%)" % (100 * stats["leak"] / n))
    print("has role line    : %5.1f%%" % (100 * stats["role"] / n))
    print("has numbered list: %5.1f%%" % (100 * stats["numbered"] / n))
    print("avg items        : %5.1f" % (stats["items"] / n))
    print("avg words        : %5.0f" % (stats["words"] / n))
    print("token F1 vs teacher: %.3f" % (stats["f1"] / n))
    print("fallback to engine : %5.1f%%" % (100 * stats["fallback"] / n))

    for src, text in samples:
        print("\n" + "-" * 64)
        print("INPUT : " + src[:150])
        print("-" * 64)
        print(text[:1200])


def _spec_from_control(control: str) -> PromptSpec:
    """Parse a serialised control string back into a spec."""
    body = control.split("generate prompt |", 1)[-1]
    fields = {}
    for part in body.split(" | "):
        if ":" in part:
            k, _, v = part.partition(":")
            fields[k.strip()] = v.strip()
    return PromptSpec(
        request=fields.get("request", ""),
        intent=fields.get("goal", "auto"),
        level=fields.get("level", "intermediate"),
        depth=fields.get("depth", "balanced"),
        fmt=fields.get("format", "auto"),
        tone=fields.get("tone", "neutral"),
        audience=fields.get("audience", ""),
        include=fields.get("include", ""),
        avoid=fields.get("avoid", ""),
        flags=[f for f in fields.get("flags", "").split(",") if f and f != "none"],
    )


if __name__ == "__main__":
    main()
