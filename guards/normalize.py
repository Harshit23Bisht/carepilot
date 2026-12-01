"""Shared text normalization for the deterministic guards."""

from __future__ import annotations

CHAR_MAP = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201a": "'",
        "\u201b": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u201e": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2015": "-",
        "\u2212": "-",
        "\u2026": "...",
        "\u00a0": " ",
        "\u2009": " ",
        "\u202f": " ",
        "\u200b": "",
    }
)


def normalize_text(text: str) -> str:
    """Lowercase, flatten quotes/dashes/ellipses to ASCII and collapse whitespace."""
    if not text:
        return ""
    return " ".join(text.translate(CHAR_MAP).lower().split())
