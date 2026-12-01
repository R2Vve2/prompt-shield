"""prompt-shield: layered prompt-injection and jailbreak detection (rules + ML + optional LLM judge)."""

from .detector import Shield, add_canary, canary_leaked

__all__ = ["Shield", "add_canary", "canary_leaked"]
__version__ = "0.1.0"
