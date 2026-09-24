"""
Request schema + intent detection.

Everything the user types is normalised into a PromptSpec. The spec is what the
model reads (serialised as a control string) and what the teacher engine reads.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, asdict
from typing import List

# ----------------------------------------------------------------------
# Taxonomy
# ----------------------------------------------------------------------

INTENTS = [
    "learn",      # understand a concept
    "howto",      # perform a task
    "compare",    # weigh options against each other
    "research",   # survey a landscape / gather findings
    "code",       # write or fix software
    "decide",     # pick one path and commit
    "business",   # plan or grow a venture
    "creative",   # produce written work
    "career",     # jobs, interviews, skills, pay
    "analyze",    # break down a text, dataset or situation
    "general",    # fallback
]

LEVELS = ["beginner", "intermediate", "advanced", "expert"]
DEPTHS = ["concise", "balanced", "comprehensive", "exhaustive"]
FORMATS = ["auto", "report", "steps", "table", "bullets", "essay", "qa", "checklist"]
TONES = ["neutral", "friendly", "academic", "blunt", "mentor"]

# Which format each intent falls back to when the user leaves format on "auto".
AUTO_FORMAT = {
    "learn": "report",
    "howto": "steps",
    "compare": "table",
    "research": "report",
    "code": "report",
    "decide": "report",
    "business": "report",
    "creative": "essay",
    "career": "steps",
    "analyze": "report",
    "general": "report",
}

# ----------------------------------------------------------------------
# Intent detection
# ----------------------------------------------------------------------
# Each intent owns a set of weighted regex signals. Dict order matters: it is
# the tie-break order, so narrow intents (compare, code) beat broad ones.

_SIGNALS: "dict[str, list[tuple[str, int]]]" = {
    "compare": [
        (r"\bvs\.?\b|\bversus\b", 5),
        (r"\bcompare|comparison\b", 4),
        (r"\bdifference(s)? between\b", 5),
        (r"\bbetter than\b", 3),
        (r"\bpros and cons\b", 3),
    ],
    "code": [
        (r"\bcode|coding|program|script|function|algorithm\b", 4),
        (r"\bpython|javascript|java|rust|golang|sql|react|node|django|api\b", 3),
        (r"\bdebug|error|bug|exception|traceback|stack ?trace\b", 4),
        (r"\brefactor|optimi[sz]e|unit test|regex\b", 3),
    ],
    "decide": [
        (r"\bshould i\b", 5),
        (r"\bwhich (one|should|is best)\b", 4),
        (r"\bworth it\b", 4),
        (r"\bhelp me (choose|decide|pick)\b", 5),
        (r"\brecommend\b", 2),
    ],
    "howto": [
        (r"\bhow (to|do i|can i)\b", 5),
        (r"\bsteps? (to|for)\b", 4),
        (r"\bguide|tutorial|walkthrough\b", 3),
        (r"\b(set ?up|install|configure|deploy|build|create|make|start)\b", 2),
    ],
    "career": [
        (r"\bresume|cv|cover letter|portfolio\b", 5),
        (r"\binterview|recruiter|hiring|job|internship\b", 4),
        (r"\bsalary|compensation|negotiat|promotion|career\b", 4),
    ],
    "business": [
        (r"\bbusiness|startup|company|venture\b", 4),
        (r"\bmarketing|sales|customer|revenue|profit|pricing\b", 3),
        (r"\bbusiness plan|go.?to.?market|monetiz|funding|investor\b", 5),
        (r"\bstrategy|growth|scale\b", 2),
    ],
    "creative": [
        (r"\bwrite (a|an|me)\b", 4),
        (r"\bstory|poem|novel|script|screenplay|lyrics\b", 5),
        (r"\bblog post|article|essay|caption|newsletter|copy\b", 4),
        (r"\bbrainstorm|slogan|tagline\b", 3),
    ],
    "research": [
        (r"\bresearch|literature|study|survey|state of\b", 4),
        (r"\bmarket (size|research|analysis)\b", 5),
        (r"\btrends?|forecast|outlook|landscape\b", 3),
        (r"\breport on|findings|evidence\b", 3),
    ],
    "analyze": [
        (r"\banaly[sz]e|analysis of\b", 4),
        (r"\breview (this|my)\b", 4),
        (r"\bcritique|evaluate|assess|audit\b", 4),
        (r"\bwhat.{0,12}wrong with\b", 4),
        (r"\binterpret|breakdown of\b", 3),
    ],
    "learn": [
        (r"\bexplain|what (is|are|does)\b", 4),
        (r"\bhow does .{0,40}work\b", 5),
        (r"\bunderstand|teach me|learn\b", 4),
        (r"\bbasics|fundamentals|introduction to|overview of|concept\b", 3),
        (r"\bwhy (is|do|does)\b", 3),
    ],
}

_THRESHOLD = 3


def detect_intent(text: str) -> str:
    """Score the request against every intent signal set; highest score wins."""
    t = (text or "").lower().strip()
    if not t:
        return "general"

    scores = {}
    for intent, patterns in _SIGNALS.items():
        score = sum(weight for pattern, weight in patterns if re.search(pattern, t))
        if score:
            scores[intent] = score

    if not scores:
        return "general"

    best = max(scores.values())
    if best < _THRESHOLD:
        return "general"

    # Dict order is the tie-break order.
    for intent in _SIGNALS:
        if scores.get(intent) == best:
            return intent
    return "general"


# Domains where an unqualified answer can cause real harm. The teacher engine
# adds a "state your limits, tell me when to consult a professional" clause
# for these rather than pretending a generated prompt is enough.
_SENSITIVE = re.compile(
    r"\b(medic|health|symptom|diagnos|disease|cancer|therapy|medication|dosage"
    r"|mental health|legal|lawsuit|attorney|court|visa|immigration"
    r"|invest|stock|crypto|trading|tax|loan|mortgage|insurance)\w*",
    re.I,
)


def is_sensitive(text: str) -> bool:
    return bool(_SENSITIVE.search(text or ""))


def _normalise_case(text: str) -> str:
    """
    Fold shouted input down to lower case.

    People do type "HOW TO GET BETTER AT REMOTE WORK", and the request is echoed
    into the generated prompt - so without this the prompt shouts at the AI, and
    during training the model learns to reproduce the shouting.
    Acronym-only input ("SQL", "API vs REST") is left alone.
    """
    letters = [c for c in text if c.isalpha()]
    if len(letters) < 8:
        return text
    upper = sum(1 for c in letters if c.isupper())
    if upper / len(letters) > 0.7:
        return text.lower()
    return text


# ----------------------------------------------------------------------
# Spec
# ----------------------------------------------------------------------

@dataclass
class PromptSpec:
    """One normalised prompt-generation request."""

    request: str
    intent: str = "auto"
    level: str = "intermediate"
    depth: str = "balanced"
    fmt: str = "auto"
    tone: str = "neutral"
    audience: str = ""
    include: str = ""
    avoid: str = ""
    flags: List[str] = field(
        default_factory=lambda: ["examples", "sources", "selfcheck"]
    )

    VALID_FLAGS = ("examples", "sources", "selfcheck", "clarify", "notruncate")

    def __post_init__(self) -> None:
        self.request = _normalise_case(re.sub(r"\s+", " ", (self.request or "")).strip())
        if self.intent in ("auto", "", None) or self.intent not in INTENTS:
            self.intent = detect_intent(self.request)
        if self.level not in LEVELS:
            self.level = "intermediate"
        if self.depth not in DEPTHS:
            self.depth = "balanced"
        if self.fmt not in FORMATS:
            self.fmt = "auto"
        if self.tone not in TONES:
            self.tone = "neutral"
        self.flags = [f for f in self.flags if f in self.VALID_FLAGS]

    @property
    def resolved_format(self) -> str:
        return AUTO_FORMAT[self.intent] if self.fmt == "auto" else self.fmt

    @property
    def sensitive(self) -> bool:
        return is_sensitive(self.request)

    def has(self, flag: str) -> bool:
        return flag in self.flags

    # -- model I/O ----------------------------------------------------
    def to_control_string(self) -> str:
        """Serialise to the exact string the model is trained to read."""
        parts = [
            "goal: " + self.intent,
            "level: " + self.level,
            "depth: " + self.depth,
            "format: " + self.resolved_format,
            "tone: " + self.tone,
        ]
        if self.audience:
            parts.append("audience: " + self.audience)
        if self.include:
            parts.append("include: " + self.include)
        if self.avoid:
            parts.append("avoid: " + self.avoid)
        parts.append("flags: " + (",".join(self.flags) if self.flags else "none"))
        parts.append("request: " + self.request)
        return "generate prompt | " + " | ".join(parts)

    def to_dict(self) -> dict:
        return asdict(self)
