"""
Tests for the parts that fail silently.

    python tests/test_pipeline.py

No pytest dependency - this runs standalone so it works in a bare environment.

The focus is the failure modes that do not raise: a tokenizer that drops
newlines, a subject phrase that lands in the wrong grammatical slot, a
degenerate model output reaching the user. Those produce a *worse product*,
not a stack trace, so they need explicit assertions.
"""
from __future__ import annotations

import os
import sys
import tempfile

os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from promptforge.engine import _gerund, build_prompt, subject_of  # noqa: E402
from promptforge.layout import NL_TOKEN, decode_layout, encode_layout  # noqa: E402
from promptforge.model import _is_degenerate  # noqa: E402
from promptforge.spec import PromptSpec, detect_intent  # noqa: E402

PASS, FAIL = [], []


def check(name: str, got, want) -> None:
    if got == want:
        PASS.append(name)
    else:
        FAIL.append("%s\n     got:  %r\n     want: %r" % (name, got, want))


def ok(name: str, cond: bool) -> None:
    (PASS if cond else FAIL).append(name)


# ----------------------------------------------------------------------
# intent detection
# ----------------------------------------------------------------------

for text, want in [
    ("how to start a dropshipping business", "howto"),
    ("react vs vue", "compare"),
    ("explain transformers", "learn"),
    ("should i learn rust or go", "decide"),
    ("debug my python memory leak", "code"),
    ("write a blog post about coffee", "creative"),
    ("resume tips for freshers", "career"),
    ("market size of ev charging", "research"),
    ("analyze this sales data", "analyze"),
    ("sourdough", "general"),
    ("", "general"),
]:
    check("intent: %r" % text[:34], detect_intent(text), want)


# ----------------------------------------------------------------------
# subject extraction - these land in noun position, so bad output is visible
# ----------------------------------------------------------------------

for text, want in [
    ("how to start a dropshipping business", "starting a dropshipping business"),
    ("how does protein folding work", "protein folding"),
    ("why is homeschooling important", "homeschooling"),
    ("market size of ev charging", "market size of ev charging"),
    ("how do i set up a ci cd pipeline", "setting up a ci cd pipeline"),
    ("open source licensing", "open source licensing"),
    ("analyze why our churn went up", "why our churn went up"),
    ("what is redis used for", "redis"),
    ("sourdough", "sourdough"),
]:
    check("subject: %r" % text[:34], subject_of(text), want)


# ----------------------------------------------------------------------
# gerunds - stress-sensitive consonant doubling
# ----------------------------------------------------------------------

for verb, want in [
    ("run", "running"), ("quit", "quitting"), ("debug", "debugging"),
    ("develop", "developing"), ("register", "registering"),
    ("market", "marketing"), ("make", "making"), ("buy", "buying"),
]:
    check("gerund: %s" % verb, _gerund(verb), want)


# ----------------------------------------------------------------------
# case normalisation - shouted input must not be echoed into the prompt
# ----------------------------------------------------------------------

check("shout folded", PromptSpec(request="HOW TO GET BETTER AT REMOTE WORK").request,
      "how to get better at remote work")
check("acronyms kept", PromptSpec(request="SQL vs NoSQL").request, "SQL vs NoSQL")


# ----------------------------------------------------------------------
# layout round-trip - the bug that would silently ruin every prompt
# ----------------------------------------------------------------------

sample = "Intro:\n1. first\n2. second\n\nNext block."
check("layout round-trip", decode_layout(encode_layout(sample)), sample)
ok("layout marker present", NL_TOKEN in encode_layout(sample))


# ----------------------------------------------------------------------
# engine output shape
# ----------------------------------------------------------------------

spec = PromptSpec(request="how to start a dropshipping business in india",
                  depth="comprehensive", level="beginner")
prompt = build_prompt(spec)
ok("engine: has role line", prompt.lower().startswith("act as"))
ok("engine: has numbered list", "\n1. " in prompt)
ok("engine: substantial", len(prompt.split()) > 150)
ok("engine: no placeholders", "{s}" not in prompt and "{t}" not in prompt)
ok("engine: no blank sections", "\n\n\n" not in prompt)

# Depth must actually change the coverage count, or the control is decorative.
concise = build_prompt(PromptSpec(request="explain docker", depth="concise"))
exhaustive = build_prompt(PromptSpec(request="explain docker", depth="exhaustive"))
ok("depth changes length", len(exhaustive.split()) > len(concise.split()))

# Flags must have a visible effect.
with_check = build_prompt(PromptSpec(request="explain docker", flags=["selfcheck"]))
without = build_prompt(PromptSpec(request="explain docker", flags=[]))
ok("selfcheck flag applies", len(with_check.split()) > len(without.split()))

# Sensitive topics get the caveat clause.
med = build_prompt(PromptSpec(request="what medication helps with anxiety"))
ok("sensitive caveat added", "professional advice" in med.lower())


# ----------------------------------------------------------------------
# degenerate-output detection - the guard that keeps model junk off screen
# ----------------------------------------------------------------------

s = PromptSpec(request="explain docker")
ok("rejects too short", _is_degenerate("Act as an expert.", s))
ok("rejects repetition", _is_degenerate(" ".join(["docker"] * 200), s))
ok("rejects an answer", _is_degenerate(
    "Docker is a containerisation platform. It was released in 2013 and "
    "packages software into standard units called containers. " * 3, s))
ok("accepts real prompt", not _is_degenerate(build_prompt(s), s))


# ----------------------------------------------------------------------
# control string round-trips through the spec
# ----------------------------------------------------------------------

spec = PromptSpec(request="react vs vue", level="advanced", depth="exhaustive")
cs = spec.to_control_string()
ok("control: has prefix", cs.startswith("generate prompt |"))
ok("control: has request", "request: react vs vue" in cs)
ok("control: resolves format", "format: table" in cs)


# ----------------------------------------------------------------------
# tokenizer persistence - the added token must survive save/load
# ----------------------------------------------------------------------

try:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("google/flan-t5-small")
    base = tok.decode(tok(sample)["input_ids"], skip_special_tokens=True)
    ok("t5 really drops newlines", "\n" not in base)

    tok.add_tokens([NL_TOKEN])
    with tempfile.TemporaryDirectory() as td:
        tok.save_pretrained(td)
        reloaded = AutoTokenizer.from_pretrained(td)
        ids = reloaded(encode_layout(sample))["input_ids"]
        out = decode_layout(reloaded.decode(ids, skip_special_tokens=True))
        check("layout survives save/load", out, sample)
        ok("marker is one token",
           len(reloaded(NL_TOKEN, add_special_tokens=False)["input_ids"]) == 1)
except ImportError:
    PASS.append("tokenizer tests skipped (transformers not installed)")


# ----------------------------------------------------------------------

print("\n%d passed, %d failed" % (len(PASS), len(FAIL)))
if FAIL:
    print("\nFAILURES")
    for f in FAIL:
        print("  - " + f)
    sys.exit(1)
print("all good")
