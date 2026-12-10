"""Multilingual-ready language registry for VITS (Amharic implemented)."""

import languages.amharic  # noqa: F401 - registers 'am'
from languages.base_language import BaseLanguage
from languages.registry import get_language, list_languages, register_language

__all__ = ["BaseLanguage", "get_language", "list_languages", "register_language"]
