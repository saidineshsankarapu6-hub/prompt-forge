"""
Sanity-check the generated corpus before spending hours training on it.

    python scripts/check_dataset.py

Grammar bugs in the teacher get baked straight into the model's weights, and
they are hard to spot by sampling a few rows by eye - so this scans every
target for the constructions that have actually gone wrong here.
"""
from __future__ import annotations

import json
import os
import re
import sys
from collections import Counter

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

# Each rule is (label, regex). A hit means the subject phrase landed in a
# grammatical slot it does not fit.
RULES = [
    # Only the wrong doublings. "committing"/"getting"/"beginning" are correct,
    # so this lists the verbs the gerund rule has actually mangled instead of
    # matching every doubled consonant.
    ("bad gerund doubling",     r"\b(?:marketting|registerring|developping|recoverring"
                                r"|refactorring|masterring|visitting|targetting"
                                r"|profitting|benefitting|offerring|answerring"
                                r"|quiting|debuging|planing|stoping)\b"),
    ("bare verb in noun slot",  r"\b(?:in|on|about|at|for|of) (?:start|build|make|write|learn|"
                                r"create|deploy|negotiate|analyze|analyse|compare|review) \b"),
    ("done + bare verb",        r"\bhas (?:done|personally executed) (?:start|build|make|write|"
                                r"learn|create|deploy|negotiate) \b"),
    # "work" is excluded deliberately: "experience in remote work" is correct,
    # and topics legitimately contain the word.
    ("trailing frame word",     r"\b(?:expert in|specialist in|briefing on|experience in) "
                                r"[^.]{0,60}\b(?:important|used for|good for)\b"),
    ("doubled article",         r"\b(?:a|an|the) (?:a|an|the)\b"),
    ("question mark in role",   r"^Act as [^.]*\?"),
    ("empty subject",           r"\b(?:in|on|about) \.\s"),
    ("leftover placeholder",    r"\{[a-z]\}"),
    ("i want to leaked",        r"\b(?:in|on|about) i (?:want|need) to\b"),
    ("double space",            r"  +"),
]


def main() -> None:
    path = os.path.join(HERE, "data", "train.jsonl")
    if not os.path.isfile(path):
        raise SystemExit("no data/train.jsonl - run data/build_dataset.py first")

    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    print("scanning %d targets from %s\n" % (len(rows), os.path.basename(path)))

    compiled = [(label, re.compile(rx, re.I | re.M)) for label, rx in RULES]
    hits = Counter()
    examples: dict = {}

    for row in rows:
        target = row["target"]
        for label, rx in compiled:
            m = rx.search(target)
            if m:
                hits[label] += 1
                if label not in examples:
                    start = max(0, m.start() - 55)
                    examples[label] = (
                        row["input"].split("request: ")[-1][:60],
                        target[start:m.end() + 40].replace("\n", " "),
                    )

    if not hits:
        print("clean - no suspicious constructions found")
    else:
        for label, count in hits.most_common():
            req, snippet = examples[label]
            print("%-24s %5d rows (%.2f%%)" % (label, count, 100 * count / len(rows)))
            print("    request : %s" % req)
            print("    target  : ...%s...\n" % snippet)

    # Distribution checks - a collapsed mix means the model never sees some modes.
    print("-" * 58)
    for key in ("intent", "level", "depth", "format"):
        c = Counter(r["meta"][key] for r in rows)
        print("%-7s %s" % (key, dict(c.most_common())))

    words = [len(r["target"].split()) for r in rows]
    words.sort()
    print("\ntarget words: min %d  p50 %d  p95 %d  max %d"
          % (words[0], words[len(words) // 2], words[int(len(words) * 0.95)], words[-1]))

    dupes = len(rows) - len({r["target"] for r in rows})
    print("duplicate targets: %d (%.1f%%)" % (dupes, 100 * dupes / len(rows)))

    if hits:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
