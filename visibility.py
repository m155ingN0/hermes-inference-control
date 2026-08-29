"""Keep the reasoning and sampling tools directly callable when tool-search is active.

Identical rationale to inference-control's copy: plugin tools are deferrable
by definition, and a control the agent should reach for the moment a task
changes character is worth keeping out of a discovery round-trip. Wrapping
``is_deferrable_tool_name`` for exactly our two names leaves every other
tool's classification untouched, and the wrapper is removed on unload.

Note the trade-off: a non-deferrable tool does not appear in the
``tool_search`` catalog either. A model whose reflex is to search before
calling will get an empty result. Set ``keep_tools_visible: false`` to invert
that choice.
"""

from __future__ import annotations

import logging
from typing import Iterable

logger = logging.getLogger(__name__)

_original = None


def install(names: Iterable[str]) -> bool:
    global _original
    if _original is not None:
        return True
    try:
        from tools import tool_search
    except Exception as exc:
        logger.debug("inference-control: tool_search unavailable (%s)", exc)
        return False

    original = getattr(tool_search, "is_deferrable_tool_name", None)
    if original is None:
        return False

    protected = frozenset(names)

    def _patched(name: str) -> bool:
        if name in protected:
            return False
        return original(name)

    _patched._inference_control = True
    _patched.__wrapped__ = original
    tool_search.is_deferrable_tool_name = _patched
    _original = original
    return True


def remove() -> None:
    global _original
    if _original is None:
        return
    try:
        from tools import tool_search

        current = getattr(tool_search, "is_deferrable_tool_name", None)
        if getattr(current, "_inference_control", False):
            tool_search.is_deferrable_tool_name = _original
    except Exception:
        logger.debug("inference-control: visibility restore skipped", exc_info=True)
    _original = None
