"""Backward-compatible wrapper. Prefer src.assistant.ask """
from src.assistant import ask as ask_llm

__all__ = ["ask_llm"]
