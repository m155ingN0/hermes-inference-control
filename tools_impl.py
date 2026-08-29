"""Tool handlers for inference-control.

Handlers follow the plugin contract: they take ``(args, **kwargs)``, never
raise, and always return a JSON string.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, Optional

from . import detect, effort, observed, runtime, state

logger = logging.getLogger(__name__)


def _json(payload: Dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False)


def _error(message: str, **extra: Any) -> str:
    payload = {"success": False, "error": message}
    payload.update(extra)
    return _json(payload)


def _resolve_session(kwargs: Dict[str, Any], agent: Any) -> str:
    return runtime.session_id_of(agent, str(kwargs.get("session_id") or ""))


def _scope_of(args: Dict[str, Any]):
    scope = str(args.get("scope") or "self").strip().lower()
    if scope not in {"self", "children", "both"}:
        return None, _error(f"Unknown scope {scope!r}. Use 'self', 'children', or 'both'.")
    return scope, None


# ── reasoning ────────────────────────────────────────────────────────────


def set_reasoning_effort(args: Dict[str, Any], **kwargs: Any) -> str:
    args = args or {}
    agent = runtime.active_agent()
    session_id = _resolve_session(kwargs, agent)

    scope, failure = _scope_of(args)
    if failure:
        return failure

    requested = args.get("level")
    activity = str(args.get("activity") or "").strip().lower()
    source = "level"

    if requested in (None, "") and activity:
        resolved = state.activity_level(session_id, activity)
        if not resolved:
            reasoning = state.get_skill_policy(session_id).get("reasoning") or {}
            return _error(
                f"No reasoning level is defined for activity {activity!r}.",
                known_activities=sorted(reasoning.get("activities") or {}),
                hint=(
                    "Activities come from the active skill's "
                    "metadata.hermes.reasoning.activities block; pass 'level' "
                    "explicitly instead."
                ),
            )
        requested, source = resolved, f"activity:{activity}"

    if requested in (None, ""):
        return _error("Provide 'level' (or an 'activity' defined by the active skill).")

    level = effort.normalize(requested)
    if level is None:
        return _error(
            f"Unknown reasoning level {requested!r}.", valid_levels=list(effort.levels())
        )

    bounded = state.bound(level)
    detection = runtime.supported_levels(agent)
    final = detect.clamp_to_supported(bounded, detection.levels)

    result: Dict[str, Any] = {
        "success": True,
        "scope": scope,
        "requested": level,
        "applied": final,
        "source": source,
        "session_id": session_id or None,
    }
    if final != bounded:
        result["clamped_to_supported"] = {
            "asked": bounded,
            "backend_accepts": list(detection.levels),
            "detected_via": detection.source,
        }
    if bounded != level and level != effort.INHERIT:
        result["clamped_by_operator"] = {
            "min_level": state.SETTINGS.get("min_level"),
            "max_level": state.SETTINGS.get("max_level"),
        }

    if scope in {"self", "both"}:
        if agent is None:
            return _error(
                "No live Hermes agent is bound to this turn, so the level "
                "could not be applied to you. Retry from inside a normal agent "
                "turn, or use scope='children'.",
                partial=result,
            )
        try:
            in_force = runtime.apply_level(agent, final)
        except Exception as exc:
            logger.debug("inference-control: self level apply failed", exc_info=True)
            return _error(f"Could not apply reasoning level: {exc}")
        state.set_self_level(session_id, None if final == effort.INHERIT else in_force)
        result["self_level"] = in_force
        result["effective_from"] = "your next model call in this session"

    if scope in {"children", "both"}:
        state.set_child_level(session_id, None if final == effort.INHERIT else final)
        result["children_default"] = state.get_child_level(session_id) or "inherit"
        result["children_note"] = (
            "Applies to subagents spawned from now on; already-running children "
            "keep the level they started with. A per-task reasoning_effort on "
            "delegate_task still wins."
        )

    reason = str(args.get("reason") or "").strip()
    if reason:
        result["reason"] = reason[:300]
        logger.info("inference-control: %s -> %s (%s)", scope, final, reason[:120])
    return _json(result)


# ── sampling ─────────────────────────────────────────────────────────────


def _requested_values(args: Dict[str, Any], session_id: str) -> tuple:
    values: Dict[str, Any] = {}
    sources = []

    preset_name = str(args.get("preset") or "").strip().lower()
    if preset_name:
        preset = state.presets().get(preset_name)
        if preset is None:
            return None, None, _error(
                f"Unknown preset {preset_name!r}.", known_presets=sorted(state.presets())
            )
        values.update(preset)
        sources.append(f"preset:{preset_name}")

    activity = str(args.get("activity") or "").strip().lower()
    if activity and not preset_name and not args.get("params"):
        found = state.activity_params(session_id, activity)
        if not found:
            sampling = state.get_skill_policy(session_id).get("sampling") or {}
            return None, None, _error(
                f"No sampling values are defined for activity {activity!r}.",
                known_activities=sorted(sampling.get("activities") or {}),
            )
        values.update(found)
        sources.append(f"activity:{activity}")

    explicit = args.get("params")
    if isinstance(explicit, dict) and explicit:
        values.update(explicit)
        sources.append("params")

    return values, sources, None


def set_sampling(args: Dict[str, Any], **kwargs: Any) -> str:
    args = args or {}
    agent = runtime.active_agent()
    session_id = _resolve_session(kwargs, agent)

    scope, failure = _scope_of(args)
    if failure:
        return failure

    reset = bool(args.get("reset"))
    detection = runtime.supported_params(agent)

    values, sources, failure = _requested_values(args, session_id)
    if failure is not None:
        return failure
    if not values and not reset:
        return _error(
            "Provide 'preset', 'params', an 'activity' defined by the active "
            "skill, or reset=true.",
            backend_params=list(state.allowed(detection.names)),
            presets=sorted(state.presets()),
        )

    clean, notes, rejected = runtime.sanitize_params(values, detection.names)
    result: Dict[str, Any] = {
        "success": True,
        "scope": scope,
        "applied": clean,
        "sources": sources,
        "session_id": session_id or None,
    }
    if notes:
        result["clamped"] = notes
    if rejected:
        result["ignored"] = rejected
        result["backend_params"] = list(state.allowed(detection.names))
        result["detected_via"] = detection.source

    if scope in {"self", "both"}:
        if agent is None:
            return _error(
                "No live Hermes agent is bound to this turn, so nothing could "
                "be applied to you. Retry inside a normal agent turn, or use "
                "scope='children'.",
                partial=result,
            )
        try:
            if reset:
                runtime.reset_params(agent)
            in_force = (
                runtime.apply_params(agent, clean) if clean else runtime.current_params(agent)
            )
        except Exception as exc:
            logger.debug("inference-control: self sampling apply failed", exc_info=True)
            return _error(f"Could not apply sampling parameters: {exc}")
        state.set_self_params(session_id, in_force)
        result["self_sampling"] = in_force
        result["effective_from"] = "your next model call in this session"

    if scope in {"children", "both"}:
        if reset and not clean:
            state.set_child_params(session_id, None)
        else:
            merged = {} if reset else dict(state.get_child_params(session_id))
            merged.update(clean)
            state.set_child_params(session_id, merged)
        result["children_sampling"] = state.get_child_params(session_id) or {}
        result["children_note"] = (
            "Applies to subagents spawned from now on; already-running children "
            "keep what they started with. A per-task 'sampling' object on "
            "delegate_task still wins."
        )

    reason = str(args.get("reason") or "").strip()
    if reason:
        result["reason"] = reason[:300]
        logger.info("inference-control: %s -> %s (%s)", scope, clean, reason[:120])
    return _json(result)


# ── status ───────────────────────────────────────────────────────────────


def _effective_sampling(agent: Any, detection, seen: Optional[dict]) -> Dict[str, Any]:
    """One value per knob, with where it comes from.

    Precedence: an override set on this agent (what the next call will carry),
    then what the last request actually carried, then the backend's own
    default. A knob with none of the three is simply absent.
    """
    overrides = runtime.current_params(agent) if agent is not None else {}
    observed_values = (seen or {}).get("sampling") or {}
    effective: Dict[str, Any] = {}
    for name in state.allowed(detection.names):
        if name in overrides:
            effective[name] = {"value": overrides[name], "source": "override"}
        elif name in observed_values:
            effective[name] = {"value": observed_values[name], "source": "last request"}
        elif name in detection.defaults:
            effective[name] = {"value": detection.defaults[name], "source": "backend default"}
    return effective


def _runtime_context(agent: Any) -> Dict[str, Any]:
    """Model-level facts that frame the numbers above."""
    if agent is None:
        return {}
    context: Dict[str, Any] = {
        "model": getattr(agent, "model", None),
        "provider": getattr(agent, "provider", None),
        "api_mode": getattr(agent, "api_mode", None),
        "endpoint": getattr(agent, "base_url", None),
        "max_output_tokens": getattr(agent, "max_tokens", None),
    }
    compressor = getattr(agent, "context_compressor", None)
    window = getattr(compressor, "context_length", None)
    if isinstance(window, int) and window > 0:
        context["context_window"] = window
    return {k: v for k, v in context.items() if v is not None}


def inference_status(args: Dict[str, Any], **kwargs: Any) -> str:
    agent = runtime.active_agent()
    session_id = _resolve_session(kwargs, agent)
    levels = runtime.supported_levels(agent)
    sampling = runtime.supported_params(agent)
    policy = state.get_skill_policy(session_id)
    seen = observed.last(session_id)

    payload: Dict[str, Any] = {
        "success": True,
        "session_id": session_id or None,
        "reasoning": {
            "self_level": runtime.current_level(agent) if agent is not None else "unknown",
            "set_this_session": state.get_self_level(session_id) or None,
            "children_default": state.get_child_level(session_id) or "inherit",
            "backend": levels.as_dict(),
            "limits": {
                "min_level": state.SETTINGS.get("min_level"),
                "max_level": state.SETTINGS.get("max_level"),
            },
            "ladder": list(effort.ladder()),
        },
        "sampling": {
            "effective": _effective_sampling(agent, sampling, seen),
            "overrides_set": runtime.current_params(agent) if agent is not None else {},
            "children_default": state.get_child_params(session_id) or {},
            "backend": sampling.as_dict(),
            "available_params": list(state.allowed(sampling.names)),
            "presets": state.presets(),
        },
        "runtime": _runtime_context(agent),
    }
    if seen:
        payload["last_request"] = seen
    else:
        payload["last_request_note"] = (
            "No provider call has been observed in this session yet; the "
            "'effective' values above fall back to the backend's defaults."
        )
    if agent is None:
        payload["warning"] = (
            "No live agent is bound to this turn; the in-force values could not be read."
        )
    if policy:
        payload["active_skill_policy"] = policy
    if state.has_plan():
        payload["delegation_plan_pending"] = True
    return _json(payload)
