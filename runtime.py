"""Reaching the live agent and rewriting how it thinks and decodes.

Two agent attributes carry everything this plugin changes, and both are read
when each provider request is built, never cached into the conversation:

* ``AIAgent.reasoning_config`` — the transports translate it into whatever wire
  shape the provider wants (``reasoning_effort``, ``extra_body.reasoning``,
  Anthropic ``thinking``).
* ``AIAgent.request_overrides`` — the layer Hermes merges **last**: top-level
  keys go straight into ``chat.completions.create()`` kwargs, and its
  ``extra_body`` sub-dict into the JSON body, after every provider default.

Rebinding either changes the next call of that agent and nothing else. Neither
touches the system prompt or the message history, so per-conversation prompt
caching is preserved — both ride on request parameters, not on the cached
prefix.

The live agent comes from ``agent.subagent_lifecycle`` — Hermes binds the
running agent to a contextvar around every ``run_conversation`` turn (parent or
subagent) and exposes it as ``get_active_subagent_parent()``. A tool handler
invoked during that turn therefore sees the agent that called it: a subagent
tuning itself tunes *itself*, not its parent.

Two rules for the overrides path:

* **Merge, never replace.** ``request_overrides`` already carries things this
  plugin does not own — ``extra_body`` from a ``custom_providers`` entry, a
  ``speed`` hint, a profile route's fields. Only sampler keys are touched.
* **Route by wire.** Non-SDK knobs go to ``extra_body``; ``top_k`` at the top
  level would raise ``TypeError`` inside the OpenAI SDK.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from . import detect, effort, params as P, state

logger = logging.getLogger(__name__)


def active_agent() -> Optional[Any]:
    """The agent whose turn is currently executing, if reachable."""
    try:
        from agent.subagent_lifecycle import get_active_subagent_parent

        return get_active_subagent_parent()
    except Exception as exc:  # pragma: no cover - core moved/unavailable
        logger.debug("inference-control: active agent unavailable (%s)", exc)
        return None


def session_id_of(agent: Any, fallback: str = "") -> str:
    return str(getattr(agent, "session_id", "") or fallback or "")


def supported_levels(agent: Any = None) -> "detect.LevelDetection":
    return detect.levels_for_agent(agent, state.SETTINGS)


def supported_params(agent: Any = None) -> "detect.ParamDetection":
    return detect.params_for_agent(agent, state.SETTINGS)


# ── reasoning effort ─────────────────────────────────────────────────────


def current_level(agent: Any) -> str:
    return effort.from_reasoning_config(getattr(agent, "reasoning_config", None))


def apply_level(agent: Any, level: str) -> str:
    """Bind *level* onto *agent* and return the level now in force."""
    if agent is None:
        raise RuntimeError(
            "No live Hermes agent is bound to this turn; the reasoning level "
            "could not be applied."
        )
    state.remember_baselines(agent)
    if level == effort.INHERIT:
        agent.reasoning_config = state.baseline_reasoning(agent)
        return current_level(agent)
    level = detect.clamp_to_supported(level, supported_levels(agent).levels)
    cfg = effort.to_reasoning_config(level)
    if cfg is None:
        raise ValueError(f"Unknown reasoning level: {level!r}")
    agent.reasoning_config = cfg
    return current_level(agent)


def apply_level_to_child(child: Any, level: Optional[str]) -> Optional[str]:
    """Pin a freshly built subagent's reasoning level before it runs."""
    if child is None or not level or level == effort.INHERIT:
        return None
    # Clamp against the *child's* model: delegation.model may point somewhere
    # with a different vocabulary than the parent's.
    level = detect.clamp_to_supported(level, supported_levels(child).levels)
    cfg = effort.to_reasoning_config(level)
    if cfg is None:
        return None
    try:
        child.reasoning_config = cfg
    except Exception as exc:  # pragma: no cover - exotic child doubles
        logger.debug("inference-control: could not pin child effort (%s)", exc)
        return None
    return level


# ── sampling parameters ──────────────────────────────────────────────────


def current_params(agent: Any) -> Dict[str, Any]:
    """The sampler values currently in force on *agent*, whoever set them."""
    overrides = getattr(agent, "request_overrides", None) or {}
    body = overrides.get("extra_body") if isinstance(overrides, dict) else None
    found: Dict[str, Any] = {}
    for source in (overrides, body if isinstance(body, dict) else {}):
        for key, value in source.items():
            name = P.canonical(key)
            if name:
                found[name] = value
    return found


def apply_params(agent: Any, values: Dict[str, Any]) -> Dict[str, Any]:
    """Merge *values* into the agent's request overrides; return what is live."""
    if agent is None:
        raise RuntimeError(
            "No live Hermes agent is bound to this turn; the sampling "
            "parameters could not be applied."
        )
    state.remember_baselines(agent)
    overrides = dict(getattr(agent, "request_overrides", None) or {})
    body = dict(overrides.get("extra_body") or {})

    top_values, body_values = P.split_by_wire(values)
    overrides.update(top_values)
    body.update(body_values)
    if body:
        overrides["extra_body"] = body
    agent.request_overrides = overrides
    return current_params(agent)


def reset_params(agent: Any) -> Dict[str, Any]:
    """Drop back to the overrides the agent was constructed with."""
    if agent is None:
        raise RuntimeError("No live Hermes agent is bound to this turn.")
    original = state.baseline_overrides(agent)
    if original is None:
        # Never touched by us: strip only the sampler keys we know.
        overrides = dict(getattr(agent, "request_overrides", None) or {})
        body = dict(overrides.get("extra_body") or {})
        for name in [n for n in overrides if P.canonical(n)]:
            overrides.pop(name, None)
        for name in [n for n in body if P.canonical(n)]:
            body.pop(name, None)
        if body:
            overrides["extra_body"] = body
        else:
            overrides.pop("extra_body", None)
        agent.request_overrides = overrides
    else:
        agent.request_overrides = original
    return current_params(agent)


def apply_params_to_child(child: Any, values: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Pin a freshly built subagent's samplers before it runs."""
    if child is None or not values:
        return None
    usable = sanitize_params(values, supported_params(child).names)[0]
    if not usable:
        return None
    try:
        return apply_params(child, usable)
    except Exception as exc:  # pragma: no cover
        logger.debug("inference-control: could not pin child samplers (%s)", exc)
        return None


def sanitize_params(values: Dict[str, Any], names) -> tuple:
    """Return (clean_values, clamp_notes, rejected) for a requested mapping."""
    allowed_names = set(state.allowed(names))
    clean: Dict[str, Any] = {}
    notes = []
    rejected = []
    for raw_name, raw_value in (values or {}).items():
        name = P.canonical(raw_name)
        if name is None:
            rejected.append({"param": str(raw_name), "reason": "unknown parameter"})
            continue
        if name not in allowed_names:
            rejected.append({"param": name, "reason": "not available on this backend"})
            continue
        coerced, note = P.spec(name).coerce(raw_value)
        if coerced is None:
            rejected.append({"param": name, "reason": note})
            continue
        clean[name] = coerced
        if note:
            notes.append(note)
    return clean, notes, rejected
