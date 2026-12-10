"""Language registry for VITS."""

from __future__ import annotations

from typing import Dict

from languages.base_language import BaseLanguage

_LANGUAGE_REGISTRY: Dict[str, BaseLanguage] = {}


def register_language(language: BaseLanguage) -> None:
    if not language.code:
        raise ValueError("Language must define a non-empty 'code'.")
    _LANGUAGE_REGISTRY[language.code.lower()] = language


def get_language(code: str) -> BaseLanguage:
    key = (code or "").strip().lower()
    if key not in _LANGUAGE_REGISTRY:
        supported = sorted(_LANGUAGE_REGISTRY.keys())
        raise ValueError(
            f"Unsupported language '{code}'. Currently implemented languages: {supported}. "
            "Future languages (e.g. 'om', 'ti') must be registered before use."
        )
    return _LANGUAGE_REGISTRY[key]


def list_languages() -> list[str]:
    return sorted(_LANGUAGE_REGISTRY.keys())
