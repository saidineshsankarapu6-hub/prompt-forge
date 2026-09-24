"""
Promote a training checkpoint to production - but only if it earns it.

    python scripts/promote_model.py              # check and promote locally
    python scripts/promote_model.py --push       # also upload to the Hub
    python scripts/promote_model.py --dry-run    # report only, change nothing

Why a gate exists at all
------------------------
Every checkpoint is a loadable model, so "ship the newest one" is technically
possible from step 20 onwards. It is also a terrible idea: an undertrained
seq2seq model emits repetition and fragments, which is strictly worse than the
rule-based engine the app already falls back to. Shipping blindly would make
the product worse every morning until training happened to catch up.

So the newest checkpoint is scored against held-out test rows and only replaces
production when it beats BOTH the current production model and the minimum bar.
Otherwise the live app is left exactly as it is.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import time

os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from promptforge.layout import decode_layout  # noqa: E402
from promptforge.spec import PromptSpec  # noqa: E402

CHECKPOINTS = os.path.join(HERE, "checkpoints")
MODEL_DIR = os.path.join(HERE, "model")
TEST_FILE = os.path.join(HERE, "data", "test.jsonl")
SCORE_FILE = os.path.join(MODEL_DIR, "promotion.json")

# A checkpoint must clear this before it is allowed anywhere near production.
MIN_SCORE = 0.55


# ----------------------------------------------------------------------
# Scoring
# ----------------------------------------------------------------------

def score_output(text: str) -> "tuple[float, dict]":
    """
    Grade one generated prompt on the properties that make it useful.

    Deliberately checks *shape*, not wording: a prompt can phrase things many
    ways and still be good, but it cannot be good while being 40 words long,
    repeating itself, or missing its instruction structure.
    """
    words = text.split()
    parts = {}

    # 1. Length - real prompts from the teacher run 200-400 words.
    n = len(words)
    if n < 60:
        parts["length"] = 0.0
    elif n < 120:
        parts["length"] = 0.5
    elif n <= 500:
        parts["length"] = 1.0
    else:
        parts["length"] = 0.6

    # 2. Structure - a numbered coverage list is the core of the format.
    items = len(re.findall(r"(?:^|\n)\s*\d{1,2}\.\s", text))
    parts["structure"] = min(items / 5.0, 1.0)

    # 3. Instruction framing - it must address the AI, not answer the question.
    cues = ("act as", "cover", "structure the answer", "i want", "i need",
            "do not", "make sure", "before you finish", "explain")
    hits = sum(1 for c in cues if c in text.lower())
    parts["framing"] = min(hits / 3.0, 1.0)

    # 4. Non-repetition - the classic undertrained-seq2seq failure.
    uniq = len(set(w.lower() for w in words)) / max(len(words), 1)
    parts["variety"] = 0.0 if uniq < 0.25 else min((uniq - 0.25) / 0.25, 1.0)

    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    if len(sents) > 4 and len(set(sents)) < len(sents) * 0.6:
        parts["variety"] *= 0.3

    weights = {"length": 0.25, "structure": 0.30, "framing": 0.25, "variety": 0.20}
    total = sum(parts[k] * weights[k] for k in weights)
    return total, parts


def latest_checkpoint() -> "str | None":
    if not os.path.isdir(CHECKPOINTS):
        return None
    found = [d for d in os.listdir(CHECKPOINTS) if d.startswith("checkpoint-")]
    if not found:
        return None
    newest = max(found, key=lambda d: int(d.split("-")[1]))
    return os.path.join(CHECKPOINTS, newest)


def load_test_rows(limit: int) -> list:
    if not os.path.isfile(TEST_FILE):
        return []
    rows = []
    with open(TEST_FILE, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
            if len(rows) >= limit:
                break
    return rows


def evaluate_dir(model_path: str, rows: list, max_new_tokens: int) -> "tuple[float, list]":
    """Generate for every test row and return the mean score."""
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_path)
    model.eval()

    scores, samples = [], []
    for i, row in enumerate(rows):
        enc = tok(row["input"], return_tensors="pt", truncation=True, max_length=192)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=max_new_tokens, num_beams=1)
        text = decode_layout(tok.decode(out[0], skip_special_tokens=True))
        s, _parts = score_output(text)
        scores.append(s)
        if i < 2:
            samples.append(text)
        print("  row %d/%d  score %.3f" % (i + 1, len(rows), s), flush=True)

    mean = sum(scores) / max(len(scores), 1)
    return mean, samples


def read_current_score() -> float:
    try:
        with open(SCORE_FILE, encoding="utf-8") as fh:
            return float(json.load(fh).get("score", 0.0))
    except (OSError, ValueError, KeyError):
        return 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=12,
                    help="test rows to score (CPU generation is slow)")
    ap.add_argument("--max-new-tokens", type=int, default=420)
    ap.add_argument("--min-score", type=float, default=MIN_SCORE)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--push", action="store_true",
                    help="upload to the Hugging Face Hub after promoting")
    ap.add_argument("--repo", default=os.environ.get("PROMPTFORGE_REPO", ""),
                    help="Hub repo id, e.g. username/promptforge-model")
    ap.add_argument("--force", action="store_true",
                    help="promote even if it does not beat the current model")
    args = ap.parse_args()

    ckpt = latest_checkpoint()
    if not ckpt:
        print("no checkpoint yet - nothing to promote")
        return
    step = int(os.path.basename(ckpt).split("-")[1])

    rows = load_test_rows(args.rows)
    if not rows:
        print("no test data - run: python data/build_dataset.py")
        return

    current = read_current_score()
    print("candidate : %s (step %d)" % (os.path.basename(ckpt), step))
    print("production: score %.3f" % current)
    print("scoring %d held-out rows...\n" % len(rows))

    started = time.time()
    score, samples = evaluate_dir(ckpt, rows, args.max_new_tokens)
    mins = (time.time() - started) / 60

    print("\ncandidate score: %.3f   (bar %.2f, production %.3f, %.1f min)"
          % (score, args.min_score, current, mins))

    if samples:
        print("\n--- sample output ---")
        print(samples[0][:400] + ("..." if len(samples[0]) > 400 else ""))
        print("---------------------\n")

    promote = args.force or (score >= args.min_score and score > current)
    if not promote:
        why = ("below the %.2f bar" % args.min_score if score < args.min_score
               else "does not beat production (%.3f)" % current)
        print("NOT promoted - %s" % why)
        print("the live app keeps using what it has now.")
        return

    if args.dry_run:
        print("DRY RUN - would promote step %d (score %.3f)" % (step, score))
        return

    # Swap in atomically-ish: build beside the live dir, then replace.
    staging = MODEL_DIR + ".new"
    shutil.rmtree(staging, ignore_errors=True)
    shutil.copytree(ckpt, staging)
    for junk in ("optimizer.pt", "scheduler.pt", "rng_state.pth", "trainer_state.json"):
        p = os.path.join(staging, junk)
        if os.path.exists(p):
            os.remove(p)          # inference does not need optimiser state

    with open(os.path.join(staging, "promotion.json"), "w", encoding="utf-8") as fh:
        json.dump({
            "step": step,
            "score": round(score, 4),
            "rows": len(rows),
            "promoted_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }, fh, indent=2)

    backup = MODEL_DIR + ".old"
    shutil.rmtree(backup, ignore_errors=True)
    if os.path.isdir(MODEL_DIR):
        os.rename(MODEL_DIR, backup)
    os.rename(staging, MODEL_DIR)
    shutil.rmtree(backup, ignore_errors=True)

    print("PROMOTED step %d (score %.3f) -> %s" % (step, score, MODEL_DIR))
    print("restart the server to pick it up.")

    if args.push:
        push_to_hub(args.repo, step, score)


def push_to_hub(repo: str, step: int, score: float) -> None:
    if not repo:
        print("\n--push given but no repo id. Set PROMPTFORGE_REPO or pass --repo.")
        return
    try:
        from huggingface_hub import HfApi
    except ImportError:
        print("\nhuggingface_hub not installed:  pip install huggingface_hub")
        return
    try:
        api = HfApi()
        api.create_repo(repo, exist_ok=True)
        api.upload_folder(
            folder_path=MODEL_DIR,
            repo_id=repo,
            commit_message="step %d, score %.3f" % (step, score),
        )
        print("uploaded to https://huggingface.co/%s" % repo)
    except Exception as exc:
        print("\nupload failed: %s" % exc)
        print("log in first with:  huggingface-cli login")


if __name__ == "__main__":
    main()
