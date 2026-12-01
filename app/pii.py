"""Mask personal data in a question BEFORE it reaches the embedder, the LLM or the logs.

A bank FAQ bot never needs someone's ID or card number to answer a product
question, so we replace them with placeholders like [CARD].
Regexes catch the common formats only; they are a first layer, not a guarantee.
"""
import re

# Order matters: longer / more specific patterns first, so a card number
# is not half-eaten by the 11-digit personal-number pattern.
PATTERNS = [
    # Georgian IBAN: GE + 2 check digits + 2-letter bank code + 16 digits (spaces allowed)
    ("IBAN", re.compile(r"\bGE\d{2}\s?[A-Z]{2}(?:\s?\d){16}\b", re.IGNORECASE)),
    ("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")),
    # 13-19 digits, optionally in groups split by spaces or dashes; checked with Luhn below
    ("CARD", re.compile(r"\b\d(?:[ -]?\d){12,18}\b")),
    # Georgian personal number: exactly 11 digits
    ("ID", re.compile(r"(?<!\d)\d{11}(?!\d)")),
    # Georgian mobile: optional +995, then 5XX XX XX XX (spaces/dashes optional)
    ("PHONE", re.compile(r"(?:\+?995[ -]?)?(?<!\d)5\d{2}(?:[ -]?\d{2}){3}(?!\d)")),
]


def luhn_ok(digits: str) -> bool:
    """Card numbers end with a check digit (Luhn). Filters out random long numbers."""
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2 == 1:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
    return total % 10 == 0


def mask_pii(text: str) -> tuple[str, list[str]]:
    """Returns (masked text, kinds found), e.g. ('my card [CARD]', ['CARD'])."""
    found = []
    for kind, pattern in PATTERNS:
        def replace(m: re.Match) -> str:
            if kind == "CARD" and not luhn_ok(re.sub(r"\D", "", m.group())):
                return m.group()          # not a real card number: leave it
            found.append(kind)
            return f"[{kind}]"
        text = pattern.sub(replace, text)
    return text, sorted(set(found))
