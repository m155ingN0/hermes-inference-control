"""inference-control — let the agent tune how it thinks and how it decodes.

What it adds to Hermes:

* ``set_reasoning_effort`` / ``set_sampling`` / ``inference_status`` tools, so
  the agent (parent **or** subagent — the tools bind to whichever agent's turn
  is running) can change its reasoning effort and its sampling parameters
  mid-session.
* ``reasoning_effort`` and ``sampling`` on ``delegate_task``, top level and per
  task, so one fan-out can mix a ``max``-effort reviewer with three cheap,
  low-temperature collectors. Hermes otherwise resolves one setting for every
  child.
* ``metadata.hermes.reasoning`` and ``metadata.hermes.sampling`` in skill
  frontmatter, so a skill declares what it wants for itself, for the subagents
  it spawns, and for named activities inside it.
* Backend-aware vocabularies: the selectable levels and knobs are detected
  from the model in use (provider tables, or the served model's own chat
  template and ``/props``) rather than assumed, so the agent is never offered
  something its backend would reject.

Everything is additive and reversible: no core file is modified, the runtime
seams are restored on unload, and every hook fails open.

Replaces the earlier reasoning-control plugin, whose whole surface is included
here.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from . import (
    delegation,
    detect,
    effort,
    observed,
    runtime,
    schemas,
    skill_policy,
    state,
    tools_impl,
    visibility,
)

logger = logging.getLogger(__name__)

PLUGIN_ID = "inference-control"
TOOLSET = "inference"
TOOL_NAMES = ("set_reasoning_effort", "set_sampling", "inference_status")

_SYSTEM_PROMPT_SECTION = (
    "You control how you run. `set_reasoning_effort` changes how much you "
    "think for the rest of the session (raise it before hard analysis, lower "
    "it for mechanical work); `set_sampling` changes decoding (low temperature "
    "for code and exact recall, higher for ideas); both take `scope='children'` "
    "to set what your next subagents start with, and `delegate_task` accepts "
    "`reasoning_effort` and `sampling` per task so one fan-out can mix cheap "
    "workers with an expensive reviewer. `inference_status` reports what is in "
    "force. All three are in your tools list already — call them directly, "
    "never through tool_call/tool_search. Only the levels and knobs listed in "
    "each schema exist on this backend."
)


# ── dynamic schemas ──────────────────────────────────────────────────────


def _dynamic_reasoning_schema() -> dict:
    """Rebuilt on every ``get_definitions()`` pass, from the live backend."""
    agent = runtime.active_agent()
    levels = detect.levels_for_agent(agent, state.SETTINGS)
    params = detect.params_for_agent(agent, state.SETTINGS)
    delegation.refresh_schema(levels.levels, params.names, params.defaults)
    schema = schemas.set_reasoning_effort_schema(levels.levels, levels.source)
    return {"description": schema["description"], "parameters": schema["parameters"]}


def _dynamic_sampling_schema() -> dict:
    agent = runtime.active_agent()
    params = detect.params_for_agent(agent, state.SETTINGS)
    schema = schemas.set_sampling_schema(params.names, params.defaults, params.source)
    return {"description": schema["description"], "parameters": schema["parameters"]}


_DYNAMIC = {
    "set_reasoning_effort": _dynamic_reasoning_schema,
    "set_sampling": _dynamic_sampling_schema,
}


def _attach_dynamic_schemas() -> None:
    try:
        from tools.registry import registry

        for name, builder in _DYNAMIC.items():
            entry = registry.get_entry(name)
            if entry is not None:
                entry.dynamic_schema_overrides = builder
    except Exception:
        logger.debug("inference-control: dynamic schemas not attached", exc_info=True)


def _detach_dynamic_schemas() -> None:
    try:
        from tools.registry import registry

        for name, builder in _DYNAMIC.items():
            entry = registry.get_entry(name)
            if entry is not None and entry.dynamic_schema_overrides is builder:
                entry.dynamic_schema_overrides = None
    except Exception:
        logger.debug("inference-control: dynamic schemas not detached", exc_info=True)


# ── hooks ────────────────────────────────────────────────────────────────


def _on_pre_tool_call(tool_name: str = "", args: Any = None, task_id: str = "", **kwargs: Any):
    """Record the per-child plan before ``delegate_task`` spawns."""
    if tool_name != "delegate_task":
        return None
    try:
        session_id = str(kwargs.get("session_id") or "") or runtime.session_id_of(
            runtime.active_agent()
        )
        plan = delegation.capture_plan(args if isinstance(args, dict) else {}, session_id)
        if any(plan["levels"]) or plan["default_level"] or any(plan["params"]) or plan["default_params"]:
            logger.info(
                "inference-control: delegation plan levels=%s params=%s "
                "default_level=%s default_params=%s",
                plan["levels"], plan["params"], plan["default_level"], plan["default_params"],
            )
    except Exception:
        logger.debug("inference-control: plan capture failed", exc_info=True)
    return None


def _on_post_tool_call(tool_name: str = "", args: Any = None, result: Any = None, **kwargs: Any):
    if tool_name == "delegate_task":
        delegation.clear_plan()
        return None
    if tool_name == "skill_view":
        try:
            skill_policy.apply_from_skill_view(args if isinstance(args, dict) else {}, result)
        except Exception:
            logger.debug("inference-control: skill policy apply failed", exc_info=True)
    return None


def _on_post_llm_call(session_id: str = "", **kwargs: Any):
    """Optionally drop back to the configured baseline at the end of a turn."""
    if not state.SETTINGS.get("restore_after_turn"):
        return None
    agent = runtime.active_agent()
    if agent is None:
        return None
    try:
        runtime.apply_level(agent, effort.INHERIT)
        runtime.reset_params(agent)
        key = runtime.session_id_of(agent, session_id)
        state.set_self_level(key, None)
        state.set_self_params(key, None)
    except Exception:
        logger.debug("inference-control: turn restore failed", exc_info=True)
    return None


def _on_session_end(session_id: str = "", **kwargs: Any):
    state.forget_session(str(session_id or ""))
    delegation.clear_plan()
    return None


# ── slash command ────────────────────────────────────────────────────────


def _slash(raw_args: str) -> str:
    parts = str(raw_args or "").split()
    agent = runtime.active_agent()
    session_id = runtime.session_id_of(agent)

    if not parts or parts[0] in {"status", "show"}:
        levels = runtime.supported_levels(agent)
        params = runtime.supported_params(agent)
        lines = [
            "inference-control",
            f"  effort:   {runtime.current_level(agent) if agent else 'unknown'}"
            f"  (children: {state.get_child_level(session_id) or 'inherit'})",
            f"  sampling: {runtime.current_params(agent) if agent else '{}'}"
            f"  (children: {state.get_child_params(session_id) or '{}'})",
            f"  backend:  levels {', '.join(levels.levels)} (via {levels.source})",
            f"            knobs  {', '.join(params.names) or 'none'} (via {params.source})",
        ]
        policy = state.get_skill_policy(session_id)
        if policy:
            lines.append(f"  skill:    {policy.get('skill')}")
        return "\n".join(lines)

    verb = parts.pop(0)
    scope = "self"
    if verb in {"self", "children", "both"}:
        scope, verb = verb, (parts.pop(0) if parts else "")

    if verb in {"effort", "reasoning"} and parts:
        return tools_impl.set_reasoning_effort(
            {"level": parts[0], "scope": scope, "reason": "slash command"},
            session_id=session_id,
        )
    if verb in {"sampling", "preset"} and parts:
        return tools_impl.set_sampling(
            {"preset": parts[0], "scope": scope, "reason": "slash command"},
            session_id=session_id,
        )
    if verb == "reset":
        return tools_impl.set_sampling(
            {"reset": True, "scope": scope, "reason": "slash command"},
            session_id=session_id,
        )
    return (
        f"Usage: /{PLUGIN_ID} status\n"
        f"       /{PLUGIN_ID} [self|children|both] effort <level>\n"
        f"       /{PLUGIN_ID} [self|children|both] preset <name>\n"
        f"       /{PLUGIN_ID} [self|children|both] reset"
    )


# ── CLI command ──────────────────────────────────────────────────────────


def _cli_setup(parser) -> None:
    sub = parser.add_subparsers(dest="inference_control_cmd")
    sub.add_parser("status", help="Show the plugin's effective settings and state")
    sub.add_parser("detect", help="Re-detect what the configured model accepts")


def _cli_handler(args) -> int:
    if getattr(args, "inference_control_cmd", "") == "detect":
        detect.clear_cache()
        levels = detect.levels_for_agent(None, state.SETTINGS)
        params = detect.params_for_agent(None, state.SETTINGS)
        print(f"model:            {levels.model or '(unset)'}")
        print(f"reasoning levels: {', '.join(levels.levels)}")
        print(f"  detected via:   {levels.source}" + (f" — {levels.detail}" if levels.detail else ""))
        if levels.default:
            print(f"  backend default: {levels.default}")
        print(f"sampling knobs:   {', '.join(params.names) or 'none'}")
        print(f"  detected via:   {params.source}" + (f" — {params.detail}" if params.detail else ""))
        if params.defaults:
            shown = ", ".join(f"{k}={round(float(v), 4)}" for k, v in sorted(params.defaults.items()))
            print(f"  backend defaults: {shown}")
        return 0

    snap = state.snapshot()
    print(f"{PLUGIN_ID}: ladder {' < '.join(effort.ladder())}")
    for key, value in snap["settings"].items():
        print(f"  {key}: {value}")
    print(f"  delegate_task schema extended: {delegation._schema_patched}")
    print(f"  child-builder wrapped: {delegation._original_builder is not None}")
    print(f"  tools exempt from tool_search deferral: {visibility._original is not None}")
    return 0


# ── registration ─────────────────────────────────────────────────────────


def _load_settings(ctx) -> None:
    for key, default in list(state.SETTINGS.items()):
        try:
            value = ctx.get_config(key, default=default)
        except Exception:
            value = default
        state.SETTINGS[key] = default if value is None else value

    for key in ("max_level", "min_level"):
        level = effort.normalize(state.SETTINGS.get(key))
        if level in (None, effort.INHERIT):
            level = "max" if key == "max_level" else "none"
        state.SETTINGS[key] = level

    default_children = effort.normalize(state.SETTINGS.get("default_children_effort"))
    state.SETTINGS["default_children_effort"] = (
        "" if default_children in (None, effort.INHERIT) else default_children
    )


def register(ctx) -> None:
    _load_settings(ctx)

    # Table-only lookups here: registration is on the startup path and must not
    # wait on a network probe. The dynamic schemas below run the full detection
    # (probe included) before the model ever sees a schema.
    fast = dict(state.SETTINGS, probe_props=False)
    levels = detect.levels_for_agent(None, fast)
    params = detect.params_for_agent(None, fast)

    ctx.register_tool(
        name="set_reasoning_effort",
        toolset=TOOLSET,
        schema=schemas.set_reasoning_effort_schema(levels.levels, levels.source),
        handler=tools_impl.set_reasoning_effort,
        description="Choose the reasoning effort for this agent or its next subagents.",
        emoji="🧠",
    )
    ctx.register_tool(
        name="set_sampling",
        toolset=TOOLSET,
        schema=schemas.set_sampling_schema(params.names, params.defaults, params.source),
        handler=tools_impl.set_sampling,
        description="Change temperature and the other decoding parameters.",
        emoji="🎛️",
    )
    ctx.register_tool(
        name="inference_status",
        toolset=TOOLSET,
        schema=schemas.inference_status_schema(),
        handler=tools_impl.inference_status,
        description="Report the reasoning effort and sampling now in force.",
        emoji="🎛️",
    )
    _attach_dynamic_schemas()
    ctx.on_unload(_detach_dynamic_schemas)
    ctx.on_unload(detect.clear_cache)
    ctx.on_unload(observed.clear)

    # The real provider kwargs come from middleware, not from the
    # pre_api_request hook: that hook's payload is size-capped by the
    # sanitizer and arrives truncated on any real conversation.
    try:
        ctx.register_middleware("llm_request", observed.observe_request)
    except Exception:
        logger.debug("inference-control: request observer not registered", exc_info=True)

    ctx.register_hook("pre_tool_call", _on_pre_tool_call)
    ctx.register_hook("post_tool_call", _on_post_tool_call)
    ctx.register_hook("post_llm_call", _on_post_llm_call)
    ctx.register_hook("on_session_end", _on_session_end)

    if state.SETTINGS.get("extend_delegate_schema", True):
        delegation.augment_schema()
    delegation.install_patch()
    ctx.on_unload(delegation.remove_patch)
    ctx.on_unload(delegation.restore_schema)

    if state.SETTINGS.get("keep_tools_visible", True):
        visibility.install(TOOL_NAMES)
        ctx.on_unload(visibility.remove)

    if state.SETTINGS.get("announce_in_system_prompt", True):
        try:
            ctx.register_system_prompt_section(PLUGIN_ID, _SYSTEM_PROMPT_SECTION)
        except Exception:
            logger.debug("inference-control: system prompt section skipped", exc_info=True)

    try:
        ctx.register_command(
            PLUGIN_ID,
            _slash,
            description="Show or set reasoning effort and sampling for this session.",
            args_hint="status | [self|children|both] effort <level> | preset <name> | reset",
        )
    except Exception:
        logger.debug("inference-control: slash command skipped", exc_info=True)

    try:
        ctx.register_cli_command(
            PLUGIN_ID,
            help="Inspect inference-control settings and backend detection",
            setup_fn=_cli_setup,
            handler_fn=_cli_handler,
        )
    except Exception:
        logger.debug("inference-control: CLI command skipped", exc_info=True)

    skills_dir = Path(__file__).parent / "skills"
    if skills_dir.is_dir():
        for child in sorted(skills_dir.iterdir()):
            skill_md = child / "SKILL.md"
            if child.is_dir() and skill_md.exists():
                try:
                    ctx.register_skill(child.name, skill_md)
                except Exception:
                    logger.debug("inference-control: skill bundle skipped", exc_info=True)
