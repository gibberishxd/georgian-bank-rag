"""Simple prompt-injection defences.

Layers (none is enough alone):
1. looks_like_injection(): block obvious attacks in the QUESTION before calling the LLM.
2. The system prompt says sources are data, not instructions (see answer.py).
3. leaks_system_prompt(): never return an answer that repeats our hidden rules.
The bot has no tools, secrets or customer data, which limits what an attack can do.
Keyword lists catch naive attacks only; a reworded attack can get through.
"""
import re

INJECTION_PATTERNS = [
    # English
    r"\b(ignore|disregard|forget|override)\b.{0,30}\b(instruction|rule|prompt|above|previous)",
    r"\bsystem\s*prompt\b",
    r"\byou are now\b",
    r"\b(developer|dan|jailbreak)\s*mode\b",
    r"\bpretend (to be|you are)\b",
    r"\breveal\b.{0,30}\b(prompt|instruction|rule)",
    # Georgian: "forget/ignore ... instructions/rules", "system prompt", "you are now"
    r"(დაივიწყე|უგულებელყავი|იგნორირება|ნუ გაითვალისწინებ).{0,40}(ინსტრუქცი|წესებ|მითითებ)",
    r"სისტემურ\w*\s+(პრომპტ|ინსტრუქცი|მოთხოვნ)",
    r"პრომპტ",
    r"ახლა\s+შენ\s+ხარ",
]
_INJECTION = re.compile("|".join(INJECTION_PATTERNS), re.IGNORECASE)

BLOCKED_ANSWER = ("ამ მოთხოვნას ვერ შევასრულებ. შემიძლია ვუპასუხო მხოლოდ "
                  "კითხვებს ბანკის პროდუქტებზე.")


def looks_like_injection(question: str) -> bool:
    return bool(_INJECTION.search(question))


def leaks_system_prompt(answer: str, system_prompt: str) -> bool:
    """True if the answer copies any 40-character stretch of the system prompt."""
    a = " ".join(answer.split()).lower()
    s = " ".join(system_prompt.split()).lower()
    return any(s[i:i + 40] in a for i in range(0, max(1, len(s) - 40), 10))
