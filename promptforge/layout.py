"""
Newline-safe encoding for T5 targets.

T5's SentencePiece vocabulary has no newline token - "a:\\n1. x" round-trips to
"a: 1. x" - so layout would be unlearnable and every generated prompt would
arrive as one unreadable paragraph.

Fix: swap newlines for a real vocabulary token before tokenizing and swap back
after decoding. Added with add_tokens (not add_special_tokens) so that it
survives skip_special_tokens=True on decode.

Both train.py and model.py import from here; if the two sides ever disagreed
about the marker, the model would emit literal "<nl>" strings to users.
"""
from __future__ import annotations

import re

NL_TOKEN = "<nl>"


def encode_layout(text: str) -> str:
    """Real newlines -> marker token. Applied to every training target."""
    return text.replace("\n", " " + NL_TOKEN + " ")


def decode_layout(text: str) -> str:
    """Marker token -> real newlines. Applied to every generated string."""
    t = text.replace(NL_TOKEN, "\n")
    t = re.sub(r"[ \t]+", " ", t)          # collapse runs of spaces
    t = re.sub(r" *\n *", "\n", t)         # trim spaces around breaks
    t = re.sub(r"\n{3,}", "\n\n", t)       # cap blank runs
    return t.strip()
