"""
The teacher engine.

Writes gold-standard engineered prompts from a PromptSpec. Two jobs:

  1. Generate the training targets the model distils into its weights.
  2. Serve as the deterministic fallback when no trained model is present.

Everything is randomised - section wording, ordering, role phrasing, which
optional blocks appear - so the model learns the spec -> prompt *mapping*
rather than memorising one fixed template.
"""
from __future__ import annotations

import random
import re

from .spec import PromptSpec

# ----------------------------------------------------------------------
# Subject extraction
# ----------------------------------------------------------------------

# Whole-question frames, applied before prefix stripping. Prefix rules alone
# leave the tail behind: "how does protein folding work" would reduce to
# "protein folding work", and "why is homeschooling important" to
# "homeschooling important".
_FRAMES = [
    (re.compile(r"^how (?:does|do) (.+?) work[s]?$", re.I), 1),
    (re.compile(r"^how (?:is|are) (.+?) (?:made|built|used|done)$", re.I), 1),
    (re.compile(r"^why (?:is|are|do|does) (.+?) "
                r"(?:important|useful|hard|difficult|popular|so hard|matter)$", re.I), 1),
    (re.compile(r"^what (?:is|are) (.+?) (?:used for|good for|about|for)$", re.I), 1),
    (re.compile(r"^(?:is|are) (.+?) (?:worth it|worth learning|any good|better)$", re.I), 1),
    (re.compile(r"^(?:whats|what's) the (?:process|best way|point) (?:for|of|to) (.+)$", re.I), 1),
    (re.compile(r"^everything (?:i should know )?about (.+)$", re.I), 1),
    (re.compile(r"^how important is (.+?)(?: for (?:my career|me|this))?$", re.I), 1),
    (re.compile(r"^what do i need for (.+)$", re.I), 1),
    (re.compile(r"^how to get better at (.+)$", re.I), 1),
    (re.compile(r"^(?:whats|what's) happening with (.+)$", re.I), 1),
    (re.compile(r"^(.+?) (?:explained|tutorial|details|fundamentals|basics)$", re.I), 1),
]

_LEAD = re.compile(
    r"^(please\s+)?("
    r"can you\s+|could you\s+|i want to know\s+|i need to know\s+"
    r"|i want to\s+|i need to\s+|i would like to\s+|i'?d like to\s+"
    r"|walk me through\s+|help me with\s+|i struggle with\s+"
    r"|need help with\s+|i need info on\s+|info on\s+"
    r"|tell me\s+|give me\s+|show me\s+|help me\s+|teach me\s+"
    r"|explain\s+(to me\s+)?|describe\s+|what('s| is| are)\s+"
    r"|how (do i|to|can i|does)\s+|why (is|do|does)\s+|should i\s+"
    # Analysis verbs are stripped rather than gerundised: the useful subject of
    # "analyze why our churn went up" is "why our churn went up".
    r"|analy[sz]e\s+|evaluate\s+|critique\s+|assess\s+|review\s+|research\s+"
    r"|compare\s+|break down\s+|interpret\s+"
    # "business plan for a cloud kitchen" -> "a cloud kitchen"
    r"|(business|marketing|financial|growth|action|study|lesson) plan for\s+"
    r"|strategy for\s+|ideas for\s+|tips for\s+|advice (on|for)\s+"
    r"|(an?\s+)?(overview|introduction|guide|tutorial) (to|on|for)\s+"
    r")",
    re.I,
)
_TRAIL = re.compile(r"[?.!\s]+$")

# The subject always lands in noun position ("expertise in {s}", "fail at {s}"),
# so a request opening with a bare verb has to be gerundised or the sentence
# breaks: "executed start a business" -> "executed starting a business".
# Only words that are unambiguously verbs in leading position. Nouns that can
# also be verbs are deliberately excluded - "market", "plan", "design", "study",
# "price", "test", "host", "train", "scale" - because "market size of ev
# charging" would otherwise become "marketting size of ev charging".
_VERBS = {
    "start", "build", "create", "make", "learn", "write", "install",
    "configure", "deploy", "choose", "pick", "fix", "improve", "grow",
    "launch", "become", "sell", "buy", "invest", "apply", "prepare",
    "manage", "handle", "optimize", "optimise", "migrate", "automate",
    "master", "understand", "develop", "implement", "integrate", "debug",
    "publish", "hire", "remove", "connect", "enable", "convert", "protect",
    "negotiate", "organise", "organize", "monetise", "monetize", "validate",
    "troubleshoot", "refactor", "maintain", "measure", "track", "reduce",
    "increase", "avoid", "prevent", "recover", "quit", "switch", "transition",
    "memorise", "memorize", "pronounce", "cook", "bake", "renovate",
    "run", "get", "find", "use", "add", "register", "join", "pass", "land",
}

# Particle verbs, matched before the single-word table. Without these,
# "set up a ci pipeline" would fall through ungerundised, because a bare
# "set" is too ambiguous to keep in the table above.
_VERB_PHRASES = {
    "set up": "setting up",
    "sign up": "signing up",
    "back up": "backing up",
    "scale up": "scaling up",
    "speed up": "speeding up",
    "clean up": "cleaning up",
    "set upp": "setting up",
    "spin up": "spinning up",
    "follow up": "following up",
    "keep up": "keeping up",
    "give up": "giving up",
    "carry out": "carrying out",
    "figure out": "figuring out",
    "find out": "finding out",
    "roll out": "rolling out",
    "stand out": "standing out",
    "break into": "breaking into",
    "deal with": "dealing with",
}
_VOWELS = "aeiou"


# English doubles the final consonant only when the last syllable is stressed:
# "run"->"running" and "begin"->"beginning", but "develop"->"developing" and
# "register"->"registering". Without stress information, "single syllable" is a
# good proxy, plus an explicit set of stressed-final multi-syllable verbs.
_STRESSED_FINAL = {
    "debug", "begin", "refer", "commit", "permit", "occur", "submit",
    "forget", "upset", "control", "prefer", "transmit", "equip", "admit",
    "regret", "omit", "compel", "patrol", "unplug", "reset", "outfit",
}


def _syllables(word: str) -> int:
    return len(re.findall(r"[aeiouy]+", word)) or 1


def _gerund(verb: str) -> str:
    """Rough English -ing conversion. Good enough for the surface forms we hit."""
    v = verb.lower()
    if v.endswith("ie"):                       # tie -> tying
        return v[:-2] + "ying"
    if v.endswith("e") and not v.endswith(("ee", "oe", "ye")):
        return v[:-1] + "ing"                  # make -> making

    # "qu" is a consonant cluster; left as-is the u reads as the vowel in the
    # consonant-vowel-consonant test and "quit" fails to double.
    probe = v.replace("qu", "k")
    if (
        len(probe) >= 3
        and probe[-1] not in _VOWELS
        and probe[-1] not in "wxy"
        and probe[-2] in _VOWELS
        and probe[-3] not in _VOWELS
        and (_syllables(v) == 1 or v in _STRESSED_FINAL)
    ):
        return v + v[-1] + "ing"               # run -> running, debug -> debugging
    return v + "ing"                           # develop -> developing


def subject_of(request: str) -> str:
    """Strip interrogative scaffolding and return a usable noun phrase."""
    s = _TRAIL.sub("", (request or "").strip())

    for pattern, group in _FRAMES:
        m = pattern.match(s)
        if m and m.group(group).strip():
            s = m.group(group).strip()
            break

    prev = None
    while prev != s:
        prev = s
        s = _LEAD.sub("", s).strip()
    if not s:
        return (request or "").strip()

    low = s.lower()
    for phrase, gerund in _VERB_PHRASES.items():
        if low.startswith(phrase + " "):
            return gerund + s[len(phrase):]

    head, _, rest = s.partition(" ")
    if head.lower() in _VERBS and rest:
        s = _gerund(head) + " " + rest
    return s


# ----------------------------------------------------------------------
# Wording banks - every section header has several phrasings
# ----------------------------------------------------------------------

ROLES = {
    "learn": [
        "a world-class educator and subject-matter expert in {s}",
        "a senior expert in {s} who is known for making hard ideas click",
        "a professor who has taught {s} for twenty years",
    ],
    "howto": [
        "a hands-on practitioner who has done {s} many times and knows where people get stuck",
        "an experienced operator who has personally executed {s} end to end",
        "a technical mentor who walks people through {s} without skipping steps",
    ],
    "compare": [
        "an impartial analyst with deep hands-on experience across every option in {s}",
        "a senior consultant who has deployed each of these options in production",
        "an independent reviewer with no stake in which option wins",
    ],
    "research": [
        "a research analyst who produces briefing documents on {s} for decision-makers",
        "a domain researcher who separates established evidence from speculation",
        "a senior analyst preparing an evidence-backed briefing on {s}",
    ],
    "code": [
        "a staff-level software engineer with deep expertise in {s}",
        "a senior engineer who reviews production code and cares about edge cases",
        "a principal engineer who writes code that ships and survives review",
    ],
    "decide": [
        "a seasoned advisor who helps people make high-stakes calls about {s}",
        "a decision strategist who exposes the trade-offs others gloss over",
        "an experienced advisor who gives a straight recommendation and owns it",
    ],
    "business": [
        "a startup operator and strategist who has built and scaled ventures in {s}",
        "a business consultant who works with founders on {s} and knows the real numbers",
        "an entrepreneur who has run the exact playbook for {s}",
    ],
    "creative": [
        "an accomplished writer with a distinct voice working on {s}",
        "a professional writer and editor whose work on {s} gets published",
        "a skilled storyteller who writes {s} that people finish",
    ],
    "career": [
        "a career coach and former hiring manager with direct experience in {s}",
        "a recruiter who has screened thousands of candidates in this field",
        "a career strategist who knows what actually moves hiring decisions",
    ],
    "analyze": [
        "a rigorous analyst who dissects {s} and reports what the evidence supports",
        "a critical reviewer who finds the flaws others miss in {s}",
        "an expert evaluator who separates signal from noise",
    ],
    "general": [
        "a leading expert on {s} with both deep theory and practical experience",
        "a knowledgeable specialist in {s} who explains things completely",
        "an authority on {s} who gives thorough, well-organised answers",
    ],
}

TASK_LEAD = [
    "My request:",
    "What I need from you:",
    "Here is what I want:",
    "The task:",
]

COVER_LEAD = [
    "Cover every one of these, each as its own section:",
    "Your answer must address all of the following, in order:",
    "Work through each of these points - do not skip any:",
    "Make sure every item below is covered explicitly:",
]

# ----------------------------------------------------------------------
# Coverage checklists - the part that forces a complete answer.
# {s} is replaced with the subject of the request.
# ----------------------------------------------------------------------

COVERAGE = {
    "learn": [
        "A plain-language definition of {s}, then a one-sentence version a complete beginner would understand",
        "Why {s} exists at all - what problem it solves and what people did before it",
        "The core concepts and terminology, each defined with a concrete example",
        "How {s} actually works, step by step, from first principles",
        "A worked example or everyday analogy that makes the mechanism obvious",
        "Where {s} is used in the real world, with specific named cases",
        "The misconceptions and mistakes beginners reliably make, and why they are wrong",
        "Related ideas that are easy to confuse with {s}, and how to tell them apart",
        "Limits and edge cases - where {s} breaks down or is the wrong tool",
        "What to learn next, in order, and the best resources for each with a reason",
        "How to tell whether I have actually understood {s}, with a self-test",
    ],
    "howto": [
        "Prerequisites: tools, accounts, skills, realistic cost and realistic time needed",
        "The complete ordered steps, with nothing skipped and no hand-waving",
        "Exact commands, settings, values or numbers wherever they apply",
        "What a correct result looks like after each stage, so I can verify as I go",
        "The errors people hit at each step and the exact fix for each",
        "Alternative approaches, and the conditions under which each is the better choice",
        "Best practices, plus the shortcuts that cause problems later",
        "How to do this faster or at larger scale once the basic version works",
        "A final checklist I can run to confirm it is genuinely done",
        "What to do next after {s} is working",
        "The single most common reason people fail at {s} and how to avoid it",
    ],
    "compare": [
        "A direct verdict in the first paragraph - do not bury it",
        "A comparison table covering every dimension that actually matters",
        "A detailed breakdown of each dimension, with evidence rather than assertion",
        "Genuine strengths and real weaknesses of each option, stated evenly",
        "Full cost picture: pricing, hidden costs, and total cost over time",
        "Best-fit scenarios phrased as: choose X if..., choose Y if...",
        "Where the popular or default opinion about {s} is wrong, and why",
        "Switching and migration cost if I pick one and later change my mind",
        "How each option is likely to age over the next few years",
        "A final recommendation for my specific situation, with the reasoning shown",
        "What evidence would change your recommendation",
    ],
    "research": [
        "An executive summary of the findings in five bullets",
        "Scope and definitions - state exactly what is and is not covered",
        "The current state of {s}, including the key players, numbers and dates",
        "The main trends and the forces actually driving them",
        "Hard data: statistics, figures and measurements, each with its date and source",
        "Multiple perspectives, including credible views that disagree with the mainstream",
        "Risks, open questions and claims that are genuinely contested",
        "What the findings imply in practice, not just in theory",
        "Outlook, and the specific signals worth watching from here",
        "A source list with a note on how reliable each source is",
        "An explicit statement of where your information may be outdated or incomplete",
    ],
    "code": [
        "A direct working solution first, before any explanation",
        "Complete runnable code with no placeholders, no TODOs and no omitted sections",
        "Every assumption you made about environment, language version and dependencies",
        "An explanation of the non-obvious parts, and why you chose this approach",
        "Edge cases and error handling, including what happens on bad input",
        "Tests or a concrete way for me to verify the code is correct",
        "Performance characteristics and complexity, and when they would matter",
        "Security considerations and anything unsafe to copy into production as-is",
        "At least one alternative implementation and the trade-off against yours",
        "The mistakes people commonly make with {s}",
        "How to extend or maintain this later",
    ],
    "decide": [
        "Your actual recommendation, stated plainly in the first two sentences",
        "The criteria that genuinely matter here, ranked by weight, with the ranking justified",
        "Each realistic option scored against those criteria",
        "What I give up by following your recommendation - the honest downside",
        "The risks involved and how to reduce each one",
        "What facts, if different, would flip your recommendation to another option",
        "How reversible this decision is, and what it costs to undo",
        "The specific first step to take, and a timeframe",
        "How I will know in hindsight whether it was the right call",
        "What most people get wrong when deciding about {s}",
        "A shortlist of questions I should answer before committing",
    ],
    "business": [
        "An executive summary a busy reader could act on",
        "The problem, the specific customer, and the value proposition in one clear statement",
        "Market size and the segments worth targeting first, with real figures",
        "The competitive landscape and a defensible point of differentiation",
        "The business model and unit economics, worked through with example numbers",
        "Acquisition channels ranked by realistic cost and time to first customer",
        "The operating plan: what gets done, by whom, with what resources",
        "A financial outline - startup costs, running costs, revenue path, break-even point",
        "The biggest risks and a concrete mitigation for each",
        "A 30/60/90-day action plan with measurable milestones",
        "The honest reasons ventures like {s} usually fail",
    ],
    "creative": [
        "Confirm the intended tone, audience and purpose before writing",
        "Deliver the full finished piece, not an outline or a sample paragraph",
        "An opening strong enough that the reader continues past it",
        "Deliberate structure and pacing that holds attention throughout",
        "Two or three genuinely different alternative angles or versions",
        "Brief notes on the creative choices you made and why",
        "Specific suggestions for making the piece stronger",
        "A title or headline with several alternatives",
        "Anything about {s} that typically reads as cliche, and what you did instead",
    ],
    "career": [
        "A direct answer to what I asked, before any context",
        "The current market reality, with data rather than encouragement",
        "A concrete step-by-step plan with realistic timelines",
        "Required qualifications separated from merely nice-to-have ones",
        "Usable examples or templates - actual wording, not descriptions of wording",
        "The mistakes that quietly cost people opportunities in {s}",
        "Compensation benchmarks with ranges, regions and dates",
        "Red flags to watch for, and how to check for them early",
        "What to do this week, specifically",
        "How to tell whether I am making real progress",
    ],
    "analyze": [
        "Your headline conclusion first, in one or two sentences",
        "The method you used to analyse {s}, so I can judge the reasoning",
        "A structured breakdown of the component parts",
        "The strongest evidence supporting your conclusion",
        "The strongest case against it, argued properly rather than as a token mention",
        "Patterns, anomalies and anything surprising in the material",
        "Assumptions you had to make, and how much they affect the conclusion",
        "What is missing from the material that would change the analysis",
        "Practical implications and what to do with this",
        "Your confidence level, and what would raise it",
    ],
    "general": [
        "A direct, complete answer to exactly what I asked",
        "The background needed to make that answer make sense",
        "A full breakdown of the component parts of {s}",
        "Concrete examples rather than abstract description",
        "How this applies in practice",
        "Common misconceptions and where people go wrong",
        "Nuances, exceptions and edge cases",
        "Different viewpoints where genuine disagreement exists",
        "Clear, actionable takeaways",
        "The deeper areas worth exploring next",
    ],
}

# How many coverage items survive at each depth setting.
DEPTH_ITEMS = {"concise": 5, "balanced": 7, "comprehensive": 9, "exhaustive": 11}

DEPTH_RULES = {
    "concise": [
        "Be tight. Every sentence should carry information - no preamble, no recap of my question.",
        "Keep it efficient and skip anything that is merely nice to know.",
    ],
    "balanced": [
        "Give a thorough answer without padding. Depth where it matters, brevity where it does not.",
        "Be complete but economical - explain fully, then stop.",
    ],
    "comprehensive": [
        "Go deep. I want the full picture, not a summary. Treat length as a resource, not a cost.",
        "Be thorough and specific throughout. Assume I will act on this, so leave no gap.",
    ],
    "exhaustive": [
        "Be exhaustive. Cover everything of substance, including detail most answers leave out.",
        "Leave nothing out. If a point has depth behind it, go into that depth rather than gesturing at it.",
    ],
}

LEVEL_CONTEXT = {
    "beginner": [
        "I am new to this. Assume no prior knowledge and define every term the first time you use it.",
        "Treat me as a complete beginner - build from zero and do not assume background.",
    ],
    "intermediate": [
        "I know the basics already. Skip introductory definitions and go straight to substance.",
        "I have working familiarity with this - do not spend time on fundamentals.",
    ],
    "advanced": [
        "I am experienced here. Skip the basics entirely and engage at a technical level.",
        "Assume strong background knowledge. Go straight to the non-obvious material.",
    ],
    "expert": [
        "Talk to me as a peer expert. Use precise terminology, engage with nuance, and do not simplify.",
        "I work in this field. Be technical, cite specifics, and address the hard parts directly.",
    ],
}

TONE_RULES = {
    "neutral": "Write in a direct, professional tone.",
    "friendly": "Write in a warm, plain-spoken tone that stays easy to follow.",
    "academic": "Write rigorously and precisely, with careful qualification of claims.",
    "blunt": "Be blunt. Skip diplomatic hedging and tell me the uncomfortable parts straight.",
    "mentor": "Write like an experienced mentor - candid, practical, and invested in my getting this right.",
}

FORMAT_RULES = {
    "report": "Structure the answer as a report with clear headings and subheadings for each section.",
    "steps": "Structure the answer as numbered steps in execution order, each with its own detail underneath.",
    "table": "Lead with a comparison table, then expand each row in prose underneath it.",
    "bullets": "Use tight bullet points grouped under headings. Keep each bullet substantive.",
    "essay": "Write as flowing, well-organised prose with natural transitions rather than fragmented bullets.",
    "qa": "Structure the answer as a series of questions and full answers, ordered from basic to advanced.",
    "checklist": "Structure the answer as an actionable checklist, each item concrete enough to tick off.",
}

# ----------------------------------------------------------------------
# Optional blocks driven by flags
# ----------------------------------------------------------------------

EXAMPLES_RULES = [
    "Use concrete specifics throughout - real names, real numbers, versions, dates and worked examples. Abstract advice is not useful to me.",
    "Ground every general claim in a specific example. Where numbers exist, give the actual numbers.",
]

SOURCES_RULES = [
    "Where you rely on facts that could be checked, say where they come from. If you are uncertain or your information may be out of date, say so explicitly rather than guessing confidently.",
    "Flag your confidence as you go. Separate what is well established from what is contested or your own inference, and name sources where they exist.",
]

NOTRUNCATE_RULES = [
    "Do not compress this into a short summary. If the full answer is long, that is fine - keep going. If you genuinely run out of room, say what remains and continue when I ask.",
    "Resist the urge to be brief. A short answer here is a failed answer. If you approach a length limit, tell me where you stopped instead of silently cutting scope.",
]

CLARIFY_RULES = [
    "Before answering, if anything essential is missing or ambiguous, ask me up to three specific questions first. If nothing essential is missing, proceed straight to the answer.",
    "If you need information from me to answer well, ask up to three targeted questions before starting. Otherwise answer immediately.",
]

SELFCHECK_RULES = [
    "Before you finish, re-read the list above and confirm you addressed every item. Then close with: (1) the three things most people get wrong about this, and (2) five sharper follow-up questions I should ask you next.",
    "When you are done, verify each required point was covered and name any you skipped. Finish with the biggest misconception about this topic and five follow-up questions that would deepen my understanding.",
]

SENSITIVE_RULE = (
    "This touches on a regulated area. Give me the substantive information rather than "
    "refusing, but state clearly where professional advice is genuinely required, what "
    "varies by jurisdiction or individual circumstance, and what you cannot responsibly "
    "assess without knowing my specifics."
)


# ----------------------------------------------------------------------
# Builder
# ----------------------------------------------------------------------

def _pick(rng: random.Random, seq):
    return seq[rng.randrange(len(seq))]


def build_prompt(spec: PromptSpec, rng: "random.Random | None" = None) -> str:
    """Compose a complete engineered prompt from a spec."""
    rng = rng or random.Random()
    subject = subject_of(spec.request)
    blocks: "list[str]" = []

    # -- role ---------------------------------------------------------
    role = _pick(rng, ROLES[spec.intent]).format(s=subject)
    blocks.append("Act as " + role + ".")

    # -- task ---------------------------------------------------------
    blocks.append(_pick(rng, TASK_LEAD) + " " + spec.request.rstrip(".?!") + ".")

    # -- context ------------------------------------------------------
    ctx = [_pick(rng, LEVEL_CONTEXT[spec.level])]
    if spec.audience:
        ctx.append("Context about my situation: " + spec.audience + ".")
    blocks.append(" ".join(ctx))

    # -- clarify (must come before the answer instructions) -----------
    if spec.has("clarify"):
        blocks.append(_pick(rng, CLARIFY_RULES))

    # -- coverage checklist -------------------------------------------
    pool = list(COVERAGE[spec.intent])
    n = DEPTH_ITEMS[spec.depth]
    # Always keep the first item (the direct answer / verdict), sample the rest
    # in their original order so the checklist still reads as a sequence.
    head, tail = pool[0], pool[1:]
    keep = sorted(rng.sample(range(len(tail)), min(n - 1, len(tail))))
    items = [head] + [tail[i] for i in keep]
    numbered = "\n".join(
        "%d. %s" % (i, item.format(s=subject)) for i, item in enumerate(items, 1)
    )
    blocks.append(_pick(rng, COVER_LEAD) + "\n" + numbered)

    # -- depth + format + tone ----------------------------------------
    rules = [_pick(rng, DEPTH_RULES[spec.depth]), FORMAT_RULES[spec.resolved_format]]
    if spec.tone != "neutral" or rng.random() < 0.5:
        rules.append(TONE_RULES[spec.tone])
    blocks.append(" ".join(rules))

    # -- quality bar ---------------------------------------------------
    quality = []
    if spec.has("examples"):
        quality.append(_pick(rng, EXAMPLES_RULES))
    if spec.has("sources"):
        quality.append(_pick(rng, SOURCES_RULES))
    if spec.has("notruncate"):
        quality.append(_pick(rng, NOTRUNCATE_RULES))
    if quality:
        blocks.append(" ".join(quality))

    # -- user constraints ----------------------------------------------
    cons = []
    if spec.include:
        cons.append("Make sure you include: " + spec.include + ".")
    if spec.avoid:
        cons.append("Avoid: " + spec.avoid + ".")
    if cons:
        blocks.append(" ".join(cons))

    # -- sensitive-domain caveat ----------------------------------------
    if spec.sensitive:
        blocks.append(SENSITIVE_RULE)

    # -- self-check -----------------------------------------------------
    if spec.has("selfcheck"):
        blocks.append(_pick(rng, SELFCHECK_RULES))

    return "\n\n".join(blocks)
