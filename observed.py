"""What was actually on the wire — the ground truth behind the status report.

Reading ``request_overrides`` tells the agent what *it* (or the config) asked
for. It does not tell it what the request really carried: values a provider
profile fixed, a level the transport clamped for the wire, a knob the server
fills from its own default.

The source is the ``llm_request`` middleware, which receives the real provider
kwargs. The ``pre_api_request`` hook looks like the natural fit and is not: its
``request`` payload goes through ``_sanitize_hook_payload``, which size-caps
the whole dict, so on any real conversation it arrives as
``{"_truncated": true, "original_type": "dict", "preview": "..."}`` — verified
on a 26k-token turn — and the body is simply gone. Middleware sees the
untruncated kwargs.

This middleware is a **pure observer**: it records and returns ``None``, and
``apply_llm_request_middleware`` leaves the request untouched for any result
that is not a ``{"request": {...}}`` dict. Only the fields this plugin
understands are kept, and the store is bounded.
"""

from __future__ import annotations

import logging
import threading
from collections import OrderedDict
from typing import Any, Dict, Optional

from . import params as P

logger = logging.getLogger(__name__)

#: Sessions retained; a long-lived gateway process sees many.
_MAX_SESSIONS = 32

_LOCK = threading.RLock()
_LAST: "OrderedDict[str, dict]" = OrderedDict()


def _reasoning_shape(body: Dict[str, Any], extra_body: Dict[str, Any]) -> Optional[Any]:
    """The reasoning field as this wire actually spells it."""
    if "reasoning_effort" in body:
        return {"reasoning_effort": body["reasoning_effort"]}
    if isinstance(extra_body.get("reasoning"), (dict, str)):
        return {"extra_body.reasoning": extra_body["reasoning"]}
    if isinstance(body.get("thinking"), dict):
        return {"thinking": body["thinking"]}
    if isinstance(extra_body.get("thinking"), dict):
        return {"extra_body.thinking": extra_body["thinking"]}
    if isinstance(extra_body.get("chat_template_kwargs"), dict):
        return {"extra_body.chat_template_kwargs": extra_body["chat_template_kwargs"]}
    return None


def snapshot_from_request(request: Any) -> Optional[dict]:
    """Extract the inference-relevant slice of a provider request.

    Accepts both shapes: the raw provider kwargs handed to ``llm_request``
    middleware, and the ``{"method", "body"}`` envelope the observer hook
    passes (kept so a caller with an untruncated hook payload still works).
    """
    if not isinstance(request, dict):
        return None
    if request.get("_truncated"):
        # The hook sanitizer replaced the payload with a stub; nothing to read.
        return None
    body = request.get("body")
    if not isinstance(body, dict):
        body = request if "model" in request or "messages" in request else None
    if not isinstance(body, dict):
        return None
    extra_body = body.get("extra_body")
    extra_body = extra_body if isinstance(extra_body, dict) else {}

    sampling: Dict[str, Any] = {}
    for source in (body, extra_body):
        for key, value in source.items():
            name = P.canonical(key)
            if name is not None and isinstance(value, (int, float)) and not isinstance(value, bool):
                sampling[name] = value

    snapshot: Dict[str, Any] = {"sampling": sampling}
    reasoning = _reasoning_shape(body, extra_body)
    if reasoning is not None:
        snapshot["reasoning"] = reasoning
    for key in ("model", "max_tokens", "max_completion_tokens", "service_tier"):
        if key in body:
            snapshot[key] = body[key]
    if not sampling and reasoning is None and "model" not in snapshot:
        return None
    return snapshot


def record(session_id: str = "", request: Any = None, api_call_count: Any = None,
           model: str = "", provider: str = "", api_mode: str = "", **kwargs: Any):
    """Record one provider request. Observer only; never raises."""
    try:
        snapshot = snapshot_from_request(request)
        if snapshot is None:
            return None
        snapshot.setdefault("model", model or None)
        snapshot["provider"] = provider or None
        snapshot["api_mode"] = api_mode or None
        if api_call_count is not None:
            snapshot["api_call_count"] = api_call_count
        key = str(session_id or "")
        with _LOCK:
            _LAST[key] = snapshot
            _LAST.move_to_end(key)
            while len(_LAST) > _MAX_SESSIONS:
                _LAST.popitem(last=False)
    except Exception:
        logger.debug("inference-control: request snapshot failed", exc_info=True)
    return None


def last(session_id: str) -> Optional[dict]:
    with _LOCK:
        found = _LAST.get(str(session_id or ""))
        return dict(found) if found else None


def clear() -> None:
    with _LOCK:
        _LAST.clear()


def observe_request(**kwargs: Any):
    """``llm_request`` middleware entry point.

    Returns ``None`` so the request passes through byte-for-byte.
    """
    record(
        session_id=kwargs.get("session_id", ""),
        request=kwargs.get("request"),
        api_call_count=kwargs.get("api_call_count"),
        model=kwargs.get("model", ""),
        provider=kwargs.get("provider", ""),
        api_mode=kwargs.get("api_mode", ""),
    )
    return None
