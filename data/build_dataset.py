"""
Synthesise the training corpus.

Samples (spec -> engineered prompt) pairs by pairing randomised request
phrasings with randomised teacher output, then writes JSONL splits.

    python data/build_dataset.py --n 12000

Splits are disjoint *by topic*, not just by row: validation and test topics are
held out entirely, so the scores measure generalisation to unseen subjects
rather than memorisation of seen ones.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from promptforge.spec import PromptSpec, LEVELS, DEPTHS, FORMATS, TONES  # noqa: E402
from promptforge.engine import build_prompt  # noqa: E402
from topics import (  # noqa: E402
    DOMAINS, INTENT_DOMAINS, REQUEST_TEMPLATES,
    AUDIENCES, INCLUDES, AVOIDS,
)

FLAG_SETS = [
    ["examples", "sources", "selfcheck"],
    ["examples", "sources", "selfcheck", "notruncate"],
    ["examples", "selfcheck"],
    ["examples", "sources"],
    ["sources", "selfcheck"],
    ["examples", "sources", "selfcheck", "clarify"],
    ["examples", "sources", "notruncate", "clarify"],
    ["examples"],
    ["selfcheck"],
    [],
]

# Intent mix. "general" is deliberately well represented: in deployment a large
# share of input is a bare topic with no detectable intent signal.
INTENT_WEIGHTS = {
    "learn": 14, "howto": 16, "compare": 10, "research": 9, "code": 11,
    "decide": 8, "business": 9, "creative": 6, "career": 7, "analyze": 6,
    "general": 14,
}


def _noisy(text: str, rng: random.Random) -> str:
    """Occasionally rough up the request the way real typing does."""
    r = rng.random()
    if r < 0.06:
        return text.upper()
    if r < 0.14:
        return text.capitalize()
    if r < 0.20:
        return text + "?"
    if r < 0.24:
        return "  " + text + " "
    return text


def _sample_request(intent: str, rng: random.Random, topic_pool: dict) -> str:
    """Build one user-style request for the given intent."""
    domains = [d for d in INTENT_DOMAINS[intent] if topic_pool.get(d)]
    template = rng.choice(REQUEST_TEMPLATES[intent])

    if "{a}" in template:
        # Comparisons need two distinct topics from one domain to stay coherent.
        domain = rng.choice([d for d in domains if len(topic_pool[d]) >= 2])
        a, b = rng.sample(topic_pool[domain], 2)
        return _noisy(template.format(a=a, b=b), rng)

    domain = rng.choice(domains)
    topic = rng.choice(topic_pool[domain])
    return _noisy(template.format(t=topic), rng)


def _sample_spec(rng: random.Random, topic_pool: dict) -> PromptSpec:
    intents = list(INTENT_WEIGHTS)
    weights = [INTENT_WEIGHTS[i] for i in intents]
    intent = rng.choices(intents, weights=weights, k=1)[0]

    request = _sample_request(intent, rng, topic_pool)

    # Let a third of rows re-derive intent from the text alone, so the model
    # also learns to cope when the caller's declared goal is simply absent.
    declared = "auto" if rng.random() < 0.33 else intent

    return PromptSpec(
        request=request,
        intent=declared,
        level=rng.choices(LEVELS, weights=[30, 38, 20, 12], k=1)[0],
        depth=rng.choices(DEPTHS, weights=[15, 35, 33, 17], k=1)[0],
        fmt=rng.choices(FORMATS, weights=[40, 14, 13, 8, 8, 6, 5, 6], k=1)[0],
        tone=rng.choices(TONES, weights=[50, 18, 10, 12, 10], k=1)[0],
        audience=rng.choice(AUDIENCES) if rng.random() < 0.35 else "",
        include=rng.choice(INCLUDES) if rng.random() < 0.28 else "",
        avoid=rng.choice(AVOIDS) if rng.random() < 0.25 else "",
        flags=list(rng.choice(FLAG_SETS)),
    )


def split_topics(rng: random.Random, val_frac=0.12, test_frac=0.08):
    """Partition every domain's topics into disjoint train/val/test pools."""
    train, val, test = {}, {}, {}
    for domain, topics in DOMAINS.items():
        shuffled = topics[:]
        rng.shuffle(shuffled)
        n = len(shuffled)
        n_val = max(1, int(n * val_frac))
        n_test = max(1, int(n * test_frac))
        val[domain] = shuffled[:n_val]
        test[domain] = shuffled[n_val:n_val + n_test]
        train[domain] = shuffled[n_val + n_test:]
    return train, val, test


def generate(n: int, pool: dict, rng: random.Random, seen: set) -> list:
    rows, attempts = [], 0
    limit = n * 40
    while len(rows) < n and attempts < limit:
        attempts += 1
        spec = _sample_spec(rng, pool)
        if not spec.request.strip():
            continue
        src = spec.to_control_string()
        if src in seen:
            continue
        seen.add(src)
        rows.append({
            "input": src,
            "target": build_prompt(spec, rng),
            "meta": {
                "intent": spec.intent,
                "level": spec.level,
                "depth": spec.depth,
                "format": spec.resolved_format,
            },
        })
    return rows


def write_jsonl(path: str, rows: list) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12000, help="training rows")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=os.path.dirname(os.path.abspath(__file__)))
    args = ap.parse_args()

    rng = random.Random(args.seed)
    train_pool, val_pool, test_pool = split_topics(rng)

    held_out = sum(len(v) for v in val_pool.values()) + sum(len(v) for v in test_pool.values())
    print("topics: %d train / %d held out for val+test"
          % (sum(len(v) for v in train_pool.values()), held_out))

    seen: set = set()
    train = generate(args.n, train_pool, rng, seen)
    val = generate(max(200, args.n // 12), val_pool, rng, seen)
    test = generate(max(150, args.n // 20), test_pool, rng, seen)

    for name, rows in (("train", train), ("val", val), ("test", test)):
        path = os.path.join(args.out, name + ".jsonl")
        write_jsonl(path, rows)
        words = sum(len(r["target"].split()) for r in rows) / max(1, len(rows))
        print("%-6s %6d rows   avg target %.0f words   -> %s"
              % (name, len(rows), words, path))

    counts: dict = {}
    for row in train:
        counts[row["meta"]["intent"]] = counts.get(row["meta"]["intent"], 0) + 1
    print("\nintent mix:", dict(sorted(counts.items(), key=lambda kv: -kv[1])))


if __name__ == "__main__":
    main()
