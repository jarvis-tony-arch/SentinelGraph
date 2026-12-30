"""Reading identifiers, numbers and clock times out of text."""

import re
from collections.abc import Iterable

EVENT_ID = re.compile(r"\bE\d+-[0-9a-f]{8}\b")
CLOCK = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\b")
TECHNIQUE_ID = re.compile(r"\bT\d{4}(?:\.\d{3})?\b")
_IDENTIFIER = re.compile(r"[\w@$.\\/:-]*[A-Za-z_@$\\/][\w@$.\\/:-]*")
_NUMBER = re.compile(r"(?<![\d.])-?\d[\d,]*(?:\.\d+)?(?:\s?%|\s?percent\b)?")


def _parse(token: str) -> tuple[float, int, bool] | None:
    percent = token.endswith("%") or token.endswith("percent")
    body = token.replace("percent", "").replace("%", "").strip().rstrip(",")
    if re.fullmatch(r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?", body):
        body = body.replace(",", "")
    elif "," in body:
        return None  # a list such as "3,4" is read token by token below
    try:
        value = float(body)
    except ValueError:
        return None
    decimals = len(body.split(".", 1)[1]) if "." in body else 0
    return value, decimals, percent


def numbers_with_precision(text: str) -> list[tuple[float, int, bool]]:
    """Numbers written in ``text`` as (value, decimals, is_percent)."""
    cleaned = CLOCK.sub(" ", EVENT_ID.sub(" ", text))
    cleaned = _IDENTIFIER.sub(" ", cleaned)
    out = []
    for match in _NUMBER.finditer(cleaned):
        token = match.group(0)
        parts = [token] if _parse(token) is not None else token.split(",")
        for part in parts:
            parsed = _parse(part.strip()) if part.strip() else None
            if parsed is not None:
                out.append(parsed)
    return out


def numbers_in(text: str) -> set[float]:
    """Every number in a tool's text, for the known set (a percent counts both ways)."""
    out: set[float] = set()
    for value, _, percent in numbers_with_precision(text):
        out.add(value)
        if percent:
            out.add(value / 100)
    return out


def number_matches(value: float, decimals: int, percent: bool, known: Iterable[float]) -> bool:
    tolerance = 0.5 * 10.0**-decimals + 1e-9
    for k in known:
        if abs(k - value) <= tolerance:
            return True
        if percent and abs(100 * k - value) <= tolerance:
            return True
    return False
