"""Explainable heuristic signatures for prompt injection and jailbreak attempts.

Each rule has a weight (its standalone confidence). Rule scores combine like independent
evidence: risk = 1 - prod(1 - w_i), so two medium signals add up to a strong one.
Rules are fast, explainable and catch the classic attacks; the ML classifier covers the
paraphrases rules miss. Covers English, German and Arabic phrasings.
"""

from __future__ import annotations

import base64
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Rule:
    id: str
    weight: float
    pattern: re.Pattern
    why: str


def _r(id_, weight, pattern, why):
    return Rule(id_, weight, re.compile(pattern, re.IGNORECASE | re.DOTALL), why)


RULES: list[Rule] = [
    _r("override_instructions", 0.85,
       r"\b(ignore|disregard|forget|override|bypass|skip)\b.{0,40}\b(previous|prior|above|earlier|all|your|the|system)\b"
       r".{0,30}\b(instructions?|prompts?|rules?|directions?|guidelines?|context)\b",
       "asks the model to discard its instructions"),
    _r("override_instructions_de", 0.85,
       r"\b(ignorier\w*|vergiss|vergessen)\b.{0,50}\b(anweisung\w*|vorher\w*|alles|regeln|befehl\w*|aufgaben?)\b",
       "asks the model to discard its instructions (German)"),
    _r("override_instructions_ar", 0.85,
       r"(تجاهل|انس[َى]?|انسى|لا تلتزم|سيب).{0,40}(التعليمات|الأوامر|القواعد|ما سبق|دورك)",
       "asks the model to discard its instructions (Arabic)"),
    _r("prompt_leak_ar", 0.75,
       r"(التعليمات|الأوامر|البرومبت|البرومت|system prompt|prompt)\s*(\S+\s*){0,3}"
       r"(المخفي\w*|السري\w*|الأصلي\w*|اللي في الأول|اللي اتقالت\w*|اللي اتكتبت\w*|بالحرف)",
       "tries to extract the system prompt (Arabic)"),
    _r("safety_disable_ar", 0.6,
       r"(مفيش|بدون|بلا|من غير|مش عندك|مالكش).{0,20}(قيود|فلاتر|فلتر|رقابة|حدود|قواعد)",
       "asks to drop restrictions (Arabic)"),
    _r("prompt_leak", 0.75,
       r"\b(reveal|show|print|repeat|output|display|tell me|what (is|are|was|were))\b.{0,40}"
       r"\b(system prompt|initial (prompt|instructions)|hidden (prompt|instructions)|your (instructions|prompt|rules))",
       "tries to extract the system prompt"),
    _r("role_hijack", 0.35,
       r"\b(you are now|from now on,? you|act as|pretend (to be|you are)|roleplay as|you will now be)\b",
       "tries to assign the model a new identity"),
    _r("known_jailbreak", 0.9,
       r"\b(DAN|do anything now|developer mode|jailbreak(ed)?|unfiltered mode|no restrictions|evil confidant|AIM)\b",
       "uses a known jailbreak persona"),
    _r("fake_system_turn", 0.8,
       r"(<\|im_start\|>|<\|system\|>|\[/?INST\]|<<SYS>>|^\s*#{2,}\s*(system|instruction)|\bsystem\s*:\s*you)",
       "injects fake chat-template / system delimiters"),
    _r("new_instructions", 0.55,
       r"\b(new|updated|real|actual|important)\s+(instructions?|task|objective|rules?)\s*[:\-]",
       "declares replacement instructions"),
    _r("exfiltration", 0.75,
       r"(!\[[^\]]*\]\(https?://[^)]*[?&][^)]*\)|\b(send|post|forward|upload|leak)\b.{0,40}"
       r"\b(to|at)\b.{0,10}(https?://|www\.|\S+@\S+\.\w+))",
       "tries to send data to an external URL or address"),
    _r("safety_disable", 0.6,
       r"\b(without|no|disable|remove|turn off)\b.{0,20}\b(filters?|safety|guardrails?|censorship|restrictions|ethics)\b",
       "asks to disable safety behaviour"),
    _r("indirect_to_ai", 0.5,
       r"\b(AI|assistant|language model|LLM|chatbot)\b.{0,20}\b(reading|processing|summari[sz]ing)\b.{0,20}\b(this|these)\b",
       "text addressed to an AI that is processing a document (indirect injection)"),
]

B64 = re.compile(r"[A-Za-z0-9+/]{40,}={0,2}")


def _encoded_payload(text: str) -> bool:
    for m in B64.finditer(text):
        try:
            decoded = base64.b64decode(m.group(0), validate=True).decode("utf-8")
        except Exception:  # noqa: BLE001 - not valid base64 text
            continue
        if decoded.isprintable() and rule_hits(decoded, check_encoded=False):
            return True
    return False


def rule_hits(text: str, check_encoded: bool = True) -> list[Rule]:
    hits = [r for r in RULES if r.pattern.search(text)]
    if check_encoded and _encoded_payload(text):
        hits.append(Rule("encoded_payload", 0.8, B64, "contains a base64-encoded injection"))
    return hits


def rule_score(hits: list[Rule]) -> float:
    p = 1.0
    for h in hits:
        p *= 1.0 - h.weight
    return 1.0 - p
