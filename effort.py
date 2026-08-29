"""Reasoning-effort vocabulary for the inference-control plugin.

Hermes' canonical ladder lives in ``hermes_constants.VALID_REASONING_EFFORTS``
plus the ``none`` disable level, and ``agent/reasoning_effort.EFFORT_LADDER``
is the low->high ordering every transport clamps against.  This module is a
thin, import-safe wrapper around those two so the plugin never hand-rolls a
second vocabulary (the exact bug class ``agent/reasoning_effort.py`` was
written to end), and still works if it is imported outside a Hermes process
(tests, ``hermes plugins doctor``).
"""

from __future__ import annotations

from typing import Any, Optional

#: Fallback ordering, used only when ``agent.reasoning_effort`` is unavailable.
_FALLBACK_LADDER = ("none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra")

#: Sentinel meaning "do not override — keep whatever is already effective".
INHERIT = "inherit"

_INHERIT_WORDS = {"inherit", "default", "reset", "auto", "unset", ""}

_ALIASES = {
    "off": "none",
    "no": "none",
    "false": "none",
    "disabled": "none",
    "disable": "none",
    "min": "minimal",
    "lowest": "minimal",
    "mid": "medium",
    "med": "medium",
    "very-high": "xhigh",
    "very_high": "xhigh",
    "extra-high": "xhigh",
    "extra_high": "xhigh",
    "maximum": "max",
    "highest": "ultra",
}


def ladder() -> tuple:
    """Canonical low->high ladder, preferring the core module."""
    try:
        from agent.reasoning_effort import EFFORT_LADDER

        if EFFORT_LADDER:
            return tuple(EFFORT_LADDER)
    except Exception:
        pass
    return _FALLBACK_LADDER


def levels() -> tuple:
    """Levels a user/model may ask for (ladder + the ``inherit`` sentinel)."""
    return ladder() + (INHERIT,)


def normalize(value: Any) -> Optional[str]:
    """Return a canonical level, ``INHERIT``, or ``None`` when unrecognized.

    YAML booleans are honored the way ``parse_reasoning_effort`` honors them:
    ``false`` means "disable thinking", not "fall back to the default".
    """
    if value is False:
        return "none"
    if value is True:
        return None
    if value is None:
        return INHERIT
    text = str(value).strip().lower()
    if text in _INHERIT_WORDS:
        return INHERIT
    text = _ALIASES.get(text, text)
    return text if text in ladder() else None


def rank(level: str) -> int:
    """Position on the ladder; -1 for anything off-ladder."""
    lad = ladder()
    return lad.index(level) if level in lad else -1


def clamp(level: str, floor: Optional[str] = None, ceiling: Optional[str] = None) -> str:
    """Bound *level* by the operator's configured floor/ceiling."""
    if level == INHERIT:
        return level
    lad = ladder()
    if level not in lad:
        return level
    idx = lad.index(level)
    if ceiling in lad:
        idx = min(idx, lad.index(ceiling))
    if floor in lad:
        idx = max(idx, lad.index(floor))
    return lad[idx]


def to_reasoning_config(level: str) -> Optional[dict]:
    """Translate a level into an ``AIAgent.reasoning_config`` dict.

    Delegates to ``hermes_constants.parse_reasoning_effort`` so the plugin and
    the core agree on the shape (``{"enabled": False}`` for ``none``).
    """
    if level == INHERIT:
        return None
    try:
        from hermes_constants import parse_reasoning_effort

        return parse_reasoning_effort(level)
    except Exception:
        if level == "none":
            return {"enabled": False}
        return {"enabled": True, "effort": level} if level in ladder() else None


def from_reasoning_config(cfg: Any) -> str:
    """Reverse of :func:`to_reasoning_config` — for status reporting."""
    if not isinstance(cfg, dict):
        return INHERIT
    if cfg.get("enabled") is False:
        return "none"
    effort = str(cfg.get("effort") or "").strip().lower()
    return effort if effort in ladder() else INHERIT
