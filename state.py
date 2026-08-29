"""Process-local state for inference-control.

Three scopes, deliberately separate, shared by both concerns (reasoning effort
and sampling parameters):

* **Session** — what the running agent set for itself, and what it wants its
  next children to run with. Keyed by Hermes ``session_id`` so a subagent,
  which owns its own session, never reads its parent's entry.
* **Skill** — the policy declared by the last skill loaded in that session
  (``metadata.hermes.reasoning`` / ``metadata.hermes.sampling``).
* **Delegation plan** — the per-task values captured from one ``delegate_task``
  call, keyed by thread id. ``delegate_task`` builds every child synchronously
  on the calling thread before dispatching, so the thread that ran the
  ``pre_tool_call`` hook is the thread that builds the children; nested
  orchestrators run on their own threads and get their own plan.

Nothing persists. Every reader tolerates a missing entry.
"""

from __future__ import annotations

import threading
from typing import Any, Dict, List, Optional
from weakref import WeakKeyDictionary

from . import effort

_LOCK = threading.RLock()

# session_id -> reasoning level / sampling mapping
_SELF_LEVEL: Dict[str, str] = {}
_CHILD_LEVEL: Dict[str, str] = {}
_SELF_PARAMS: Dict[str, dict] = {}
_CHILD_PARAMS: Dict[str, dict] = {}
# session_id -> {"skill", "reasoning": {...}, "sampling": {...}}
_SKILL_POLICY: Dict[str, dict] = {}
# thread ident -> {"levels": [...], "params": [...], "goals": [...], defaults}
_PLANS: Dict[int, dict] = {}
# agent -> construction-time reasoning_config / request_overrides
_BASELINE_REASONING: "WeakKeyDictionary[Any, Any]" = WeakKeyDictionary()
_BASELINE_OVERRIDES: "WeakKeyDictionary[Any, Any]" = WeakKeyDictionary()

SETTINGS: Dict[str, Any] = {
    # reasoning
    "max_level": "max",
    "min_level": "none",
    "default_children_effort": "",
    "supported_levels": [],
    # sampling
    "allowed_params": [],
    "presets": {},
    "default_children_sampling": {},
    "supported_params": [],
    # shared
    "probe_props": True,
    "apply_skill_policy": True,
    "extend_delegate_schema": True,
    "announce_in_system_prompt": True,
    "keep_tools_visible": True,
    "restore_after_turn": False,
}


# ── operator bounds ──────────────────────────────────────────────────────


def bound(level: str) -> str:
    """Apply the operator's floor/ceiling to a requested reasoning level."""
    return effort.clamp(
        level,
        floor=effort.normalize(SETTINGS.get("min_level")) or None,
        ceiling=effort.normalize(SETTINGS.get("max_level")) or None,
    )


def allowed(names) -> tuple:
    """Detected samplers minus anything the operator withheld."""
    permitted = [str(n).strip().lower() for n in (SETTINGS.get("allowed_params") or [])]
    if not permitted:
        return tuple(names)
    return tuple(n for n in names if n in permitted)


def presets() -> Dict[str, dict]:
    from . import params as P

    merged = {k: dict(v) for k, v in P.DEFAULT_PRESETS.items()}
    custom = SETTINGS.get("presets") or {}
    if isinstance(custom, dict):
        for name, values in custom.items():
            if isinstance(values, dict):
                merged[str(name).strip().lower()] = dict(values)
    return merged


# ── session scope: reasoning ─────────────────────────────────────────────


def set_self_level(session_id: str, level: Optional[str]) -> None:
    with _LOCK:
        if level in (None, effort.INHERIT):
            _SELF_LEVEL.pop(session_id or "", None)
        else:
            _SELF_LEVEL[session_id or ""] = level


def get_self_level(session_id: str) -> Optional[str]:
    with _LOCK:
        return _SELF_LEVEL.get(session_id or "")


def set_child_level(session_id: str, level: Optional[str]) -> None:
    with _LOCK:
        if level in (None, effort.INHERIT):
            _CHILD_LEVEL.pop(session_id or "", None)
        else:
            _CHILD_LEVEL[session_id or ""] = level


def get_child_level(session_id: str) -> Optional[str]:
    with _LOCK:
        explicit = _CHILD_LEVEL.get(session_id or "")
        policy = _SKILL_POLICY.get(session_id or "") or {}
    if explicit:
        return explicit
    reasoning_policy = policy.get("reasoning") or {}
    if SETTINGS.get("apply_skill_policy") and reasoning_policy.get("children"):
        return reasoning_policy["children"]
    configured = effort.normalize(SETTINGS.get("default_children_effort"))
    return None if configured in (None, effort.INHERIT) else configured


# ── session scope: sampling ──────────────────────────────────────────────


def set_self_params(session_id: str, values: Optional[dict]) -> None:
    with _LOCK:
        if values:
            _SELF_PARAMS[session_id or ""] = dict(values)
        else:
            _SELF_PARAMS.pop(session_id or "", None)


def get_self_params(session_id: str) -> dict:
    with _LOCK:
        return dict(_SELF_PARAMS.get(session_id or "") or {})


def set_child_params(session_id: str, values: Optional[dict]) -> None:
    with _LOCK:
        if values:
            _CHILD_PARAMS[session_id or ""] = dict(values)
        else:
            _CHILD_PARAMS.pop(session_id or "", None)


def get_child_params(session_id: str) -> dict:
    with _LOCK:
        explicit = dict(_CHILD_PARAMS.get(session_id or "") or {})
        policy = dict(_SKILL_POLICY.get(session_id or "") or {})
    if explicit:
        return explicit
    sampling_policy = policy.get("sampling") or {}
    if SETTINGS.get("apply_skill_policy") and sampling_policy.get("children"):
        return dict(sampling_policy["children"])
    configured = SETTINGS.get("default_children_sampling") or {}
    return dict(configured) if isinstance(configured, dict) else {}


def forget_session(session_id: str) -> None:
    key = session_id or ""
    with _LOCK:
        _SELF_LEVEL.pop(key, None)
        _CHILD_LEVEL.pop(key, None)
        _SELF_PARAMS.pop(key, None)
        _CHILD_PARAMS.pop(key, None)
        _SKILL_POLICY.pop(key, None)


# ── skill scope ──────────────────────────────────────────────────────────


def set_skill_policy(session_id: str, policy: Optional[dict]) -> None:
    with _LOCK:
        if policy:
            _SKILL_POLICY[session_id or ""] = policy
        else:
            _SKILL_POLICY.pop(session_id or "", None)


def get_skill_policy(session_id: str) -> dict:
    with _LOCK:
        return dict(_SKILL_POLICY.get(session_id or "") or {})


def activity_level(session_id: str, activity: str) -> Optional[str]:
    reasoning = get_skill_policy(session_id).get("reasoning") or {}
    activities = reasoning.get("activities") or {}
    return activities.get(str(activity or "").strip().lower())


def activity_params(session_id: str, activity: str) -> Optional[dict]:
    sampling = get_skill_policy(session_id).get("sampling") or {}
    activities = sampling.get("activities") or {}
    found = activities.get(str(activity or "").strip().lower())
    return dict(found) if isinstance(found, dict) else None


# ── delegation plan scope ────────────────────────────────────────────────


def set_plan(levels: List[Optional[str]], params: List[Optional[dict]], goals: List[str],
             default_level: Optional[str], default_params: Optional[dict]) -> None:
    with _LOCK:
        _PLANS[threading.get_ident()] = {
            "levels": list(levels),
            "params": list(params),
            "goals": list(goals),
            "default_level": default_level,
            "default_params": dict(default_params) if default_params else None,
        }


def _plan_entry(field: str, default_field: str, index: Optional[int], goal: Optional[str]):
    with _LOCK:
        plan = _PLANS.get(threading.get_ident())
    if not plan:
        return None
    entries = plan.get(field) or []
    goals = plan.get("goals") or []
    if isinstance(index, int) and 0 <= index < len(entries):
        recorded = goals[index] if index < len(goals) else None
        if goal is None or recorded is None or str(recorded)[:80] == str(goal)[:80]:
            return entries[index] or plan.get(default_field)
    return plan.get(default_field)


def plan_level(index: Optional[int], goal: Optional[str]) -> Optional[str]:
    return _plan_entry("levels", "default_level", index, goal)


def plan_params(index: Optional[int], goal: Optional[str]) -> Optional[dict]:
    return _plan_entry("params", "default_params", index, goal)


def clear_plan() -> None:
    with _LOCK:
        _PLANS.pop(threading.get_ident(), None)


def has_plan() -> bool:
    with _LOCK:
        return threading.get_ident() in _PLANS


# ── baselines ────────────────────────────────────────────────────────────


def remember_baselines(agent: Any) -> None:
    try:
        if agent not in _BASELINE_REASONING:
            _BASELINE_REASONING[agent] = getattr(agent, "reasoning_config", None)
        if agent not in _BASELINE_OVERRIDES:
            current = getattr(agent, "request_overrides", None) or {}
            snapshot = dict(current)
            body = snapshot.get("extra_body")
            if isinstance(body, dict):
                snapshot["extra_body"] = dict(body)
            _BASELINE_OVERRIDES[agent] = snapshot
    except TypeError:  # non-weakrefable test double
        pass


def baseline_reasoning(agent: Any) -> Any:
    try:
        return _BASELINE_REASONING.get(agent)
    except TypeError:
        return None


def baseline_overrides(agent: Any) -> Optional[dict]:
    try:
        found = _BASELINE_OVERRIDES.get(agent)
    except TypeError:
        return None
    if found is None:
        return None
    snapshot = dict(found)
    body = snapshot.get("extra_body")
    if isinstance(body, dict):
        snapshot["extra_body"] = dict(body)
    return snapshot


def snapshot() -> dict:
    with _LOCK:
        return {
            "self_level": dict(_SELF_LEVEL),
            "child_level": dict(_CHILD_LEVEL),
            "self_params": {k: dict(v) for k, v in _SELF_PARAMS.items()},
            "child_params": {k: dict(v) for k, v in _CHILD_PARAMS.items()},
            "skill_policy": {k: dict(v) for k, v in _SKILL_POLICY.items()},
            "pending_plans": len(_PLANS),
            "settings": dict(SETTINGS),
        }
