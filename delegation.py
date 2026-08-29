"""Per-subagent reasoning effort and sampling for ``delegate_task``.

Hermes resolves both once, when a child is built: ``_build_child_agent()``
takes ``delegation.reasoning_effort`` from config (else inherits the parent's)
and copies the parent's ``request_overrides``. Every child of a session
therefore thinks and decodes identically — the limitation this plugin removes.

Two seams, additive and reversible:

1. **Schema** — ``reasoning_effort`` (a level) and ``sampling`` (an object of
   knobs) are added to ``DELEGATE_TASK_SCHEMA``, at the top level and inside
   ``tasks[]``. ``delegate_task`` reads task dicts key by key, so extra fields
   travel to the spawn loop untouched, and ``_build_dynamic_schema_overrides()``
   rebuilds descriptions from the same dict on every ``get_definitions()`` pass,
   so the additions survive.
2. **Spawn** — ``_build_child_preserving_parent_tools``, the single choke point
   through which both ``delegate_task`` and the ``SubagentLaunchRequest``
   plugin API construct children, is wrapped so each child is pinned right
   after construction and before it runs.

The plan is captured in ``pre_tool_call``, which sees the raw tool arguments.
That matters for the single-task form: ``run_agent``'s
``_dispatch_delegate_task`` forwards a fixed kwarg list and would drop
top-level extras, but the hook has already recorded them.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from . import detect, effort, params as P, runtime, state

logger = logging.getLogger(__name__)

LEVEL_FIELD = "reasoning_effort"
SAMPLING_FIELD = "sampling"

_original_builder = None
_schema_patched = False


def _level_property(per_task: bool, levels=None) -> dict:
    from .schemas import effort_examples

    strong, weak = effort_examples(levels)
    where = "this subagent" if per_task else "every subagent in this call"
    return {
        "type": "string",
        "enum": list(levels or effort.ladder()) + [effort.INHERIT],
        "description": (
            f"Reasoning effort for {where}. Overrides the session default for "
            "the child only — your own level is untouched. Spend "
            f"'{strong}' on genuinely hard subtasks (debugging, design, "
            f"multi-file analysis) and '{weak}' on mechanical ones (file "
            "collection, formatting, greps) so a fan-out does not pay "
            "top-tier thinking on every worker. 'inherit' (default) keeps the "
            "configured level. Only the levels in this enum exist on the "
            "backend the children run on."
        ),
    }


def _sampling_property(per_task: bool, names=None, defaults=None) -> dict:
    from .schemas import param_property

    names = list(state.allowed(names or ()))
    defaults = defaults or {}
    where = "this subagent" if per_task else "every subagent in this call"
    return {
        "type": "object",
        "description": (
            f"Sampling parameters for {where}, overriding the session default "
            "for the child only — your own decoding is untouched. Low "
            "temperature for extraction and collection workers, higher for "
            "idea generation. Only the listed knobs exist on the backend the "
            "children run on."
        ),
        "properties": {name: param_property(name, defaults.get(name)) for name in names},
        "additionalProperties": False,
    }


def augment_schema() -> bool:
    """Add both fields to the delegate_task schema. Idempotent."""
    global _schema_patched
    if _schema_patched:
        return True
    try:
        from tools.delegate_tool import DELEGATE_TASK_SCHEMA

        levels = detect.levels_for_agent(None, state.SETTINGS).levels
        param_detection = detect.params_for_agent(None, state.SETTINGS)
        props = DELEGATE_TASK_SCHEMA["parameters"]["properties"]
        task_props = props["tasks"]["items"]["properties"]
        props.setdefault(LEVEL_FIELD, _level_property(False, levels))
        task_props.setdefault(LEVEL_FIELD, _level_property(True, levels))
        props.setdefault(
            SAMPLING_FIELD,
            _sampling_property(False, param_detection.names, param_detection.defaults),
        )
        task_props.setdefault(
            SAMPLING_FIELD,
            _sampling_property(True, param_detection.names, param_detection.defaults),
        )
    except Exception as exc:
        logger.warning("inference-control: could not extend delegate_task schema (%s)", exc)
        return False
    _schema_patched = True
    return True


def refresh_schema(levels=None, names=None, defaults=None) -> None:
    """Re-point the delegate_task fields at the live detection.

    ``_build_dynamic_schema_overrides`` shallow-copies each property dict from
    ``DELEGATE_TASK_SCHEMA`` on every ``get_definitions()`` pass, so updating
    these in place is picked up by the next pass.
    """
    if not _schema_patched:
        return
    try:
        from tools.delegate_tool import DELEGATE_TASK_SCHEMA

        props = DELEGATE_TASK_SCHEMA["parameters"]["properties"]
        holders = ((props, False), (props["tasks"]["items"]["properties"], True))
        if levels:
            wanted = list(levels) + [effort.INHERIT]
            for holder, _ in holders:
                field = holder.get(LEVEL_FIELD)
                if isinstance(field, dict) and field.get("enum") != wanted:
                    field.update(_level_property(False, levels))
        if names is not None:
            for holder, per_task in holders:
                field = holder.get(SAMPLING_FIELD)
                if isinstance(field, dict):
                    rebuilt = _sampling_property(per_task, names, defaults)
                    if field.get("properties") != rebuilt["properties"]:
                        field["properties"] = rebuilt["properties"]
    except Exception:
        logger.debug("inference-control: schema refresh skipped", exc_info=True)


def restore_schema() -> None:
    global _schema_patched
    if not _schema_patched:
        return
    try:
        from tools.delegate_tool import DELEGATE_TASK_SCHEMA

        props = DELEGATE_TASK_SCHEMA["parameters"]["properties"]
        task_props = props["tasks"]["items"]["properties"]
        for holder in (props, task_props):
            holder.pop(LEVEL_FIELD, None)
            holder.pop(SAMPLING_FIELD, None)
    except Exception:
        logger.debug("inference-control: schema restore skipped", exc_info=True)
    _schema_patched = False


# ── plan capture ─────────────────────────────────────────────────────────


def _level_from(value: Any) -> Optional[str]:
    level = effort.normalize(value)
    if level is None:
        if value not in (None, ""):
            logger.warning("inference-control: ignoring unknown reasoning_effort %r", value)
        return None
    if level == effort.INHERIT:
        return None
    return state.bound(level)


def _params_from(raw: Any) -> Optional[dict]:
    if not isinstance(raw, dict) or not raw:
        return None
    cleaned = {}
    for key, value in raw.items():
        name = P.canonical(key)
        if name:
            cleaned[name] = value
        else:
            logger.warning("inference-control: ignoring unknown sampling param %r", key)
    return cleaned or None


def capture_plan(args: Dict[str, Any], session_id: str = "") -> dict:
    """Record the per-child settings for the delegate_task call about to run."""
    args = args or {}
    default_level = _level_from(args.get(LEVEL_FIELD)) or state.get_child_level(session_id)
    if default_level:
        default_level = state.bound(default_level)
    default_params = _params_from(args.get(SAMPLING_FIELD)) or (
        state.get_child_params(session_id) or None
    )

    tasks = args.get("tasks")
    levels: List[Optional[str]] = []
    param_values: List[Optional[dict]] = []
    goals: List[str] = []
    if isinstance(tasks, list) and tasks:
        for task in tasks:
            if isinstance(task, dict):
                levels.append(_level_from(task.get(LEVEL_FIELD)))
                param_values.append(_params_from(task.get(SAMPLING_FIELD)))
                goals.append(str(task.get("goal") or ""))
            else:
                levels.append(None)
                param_values.append(None)
                goals.append("")
    else:
        levels.append(None)
        param_values.append(None)
        goals.append(str(args.get("goal") or ""))

    state.set_plan(levels, param_values, goals, default_level, default_params)
    return {
        "levels": levels,
        "params": param_values,
        "goals": goals,
        "default_level": default_level,
        "default_params": default_params,
    }


def clear_plan() -> None:
    state.clear_plan()


# ── spawn interception ───────────────────────────────────────────────────


def _pin_child(child: Any, kwargs: Dict[str, Any]) -> None:
    index = kwargs.get("task_index")
    goal = kwargs.get("goal")
    parent = kwargs.get("parent_agent")
    parent_session = runtime.session_id_of(parent)

    level = state.plan_level(index, goal) or state.get_child_level(parent_session)
    if level:
        applied = runtime.apply_level_to_child(child, state.bound(level))
        if applied:
            logger.info(
                "inference-control: subagent %s pinned to reasoning effort '%s'",
                getattr(child, "_subagent_id", index), applied,
            )

    values = state.plan_params(index, goal) or state.get_child_params(parent_session)
    if values:
        applied_params = runtime.apply_params_to_child(child, values)
        if applied_params:
            logger.info(
                "inference-control: subagent %s pinned to sampling %s",
                getattr(child, "_subagent_id", index), applied_params,
            )


def install_patch() -> bool:
    """Wrap the shared child-construction choke point. Idempotent."""
    global _original_builder
    if _original_builder is not None:
        return True
    try:
        from tools import delegate_tool
    except Exception as exc:
        logger.warning("inference-control: delegate_tool unavailable (%s)", exc)
        return False

    original = getattr(delegate_tool, "_build_child_preserving_parent_tools", None)
    if original is None:
        logger.warning(
            "inference-control: _build_child_preserving_parent_tools is gone; "
            "per-subagent control disabled (delegate_task internals changed)"
        )
        return False

    def _wrapper(**kwargs):
        child = original(**kwargs)
        try:
            _pin_child(child, kwargs)
        except Exception:
            logger.debug("inference-control: child pin failed", exc_info=True)
        return child

    _wrapper.__wrapped__ = original
    _wrapper._inference_control = True
    delegate_tool._build_child_preserving_parent_tools = _wrapper
    _original_builder = original
    return True


def remove_patch() -> None:
    global _original_builder
    if _original_builder is None:
        return
    try:
        from tools import delegate_tool

        current = getattr(delegate_tool, "_build_child_preserving_parent_tools", None)
        if getattr(current, "_inference_control", False):
            delegate_tool._build_child_preserving_parent_tools = _original_builder
    except Exception:
        logger.debug("inference-control: builder restore skipped", exc_info=True)
    _original_builder = None
