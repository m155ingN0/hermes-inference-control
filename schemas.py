"""Model-facing tool schemas, built from what the backend actually accepts."""

from __future__ import annotations

from typing import Optional, Sequence

from . import effort, params as P, state


# ── reasoning ────────────────────────────────────────────────────────────


def effort_examples(levels: Optional[Sequence[str]]) -> tuple:
    """Concrete (strong, weak) level names to quote in a description.

    Naming a level the backend does not have ("raise it to 'high'") teaches
    the model to ask for something that will be clamped or rejected, so the
    examples come from the detected set.
    """
    available = list(levels) if levels else list(effort.ladder())
    usable = [lvl for lvl in available if lvl != "none"] or available
    return usable[-1], usable[0]


def _levels_enum(levels: Optional[Sequence[str]]) -> list:
    base = list(levels) if levels else list(effort.ladder())
    return base + [effort.INHERIT]


def set_reasoning_effort_schema(levels: Optional[Sequence[str]] = None,
                                source: str = "") -> dict:
    strong, weak = effort_examples(levels)
    note = ""
    if levels:
        via = f" (detected from {source})" if source else ""
        note = (
            f" This backend accepts exactly: {', '.join(levels)}{via}; anything "
            "else is clamped down to the nearest level it does implement."
        )
    return {
        "name": "set_reasoning_effort",
        "description": (
            "Choose how much thinking to spend, for yourself and/or for the "
            "subagents you spawn next. Takes effect on your next model call "
            "in this session; it does not rewrite history or the system "
            f"prompt. Raise it (e.g. '{strong}') before hard reasoning -- "
            "debugging, architecture, ambiguous requirements, careful review. "
            f"Lower it (e.g. '{weak}') for mechanical work -- file collection, "
            "reformatting, running known commands -- so long sessions and "
            "fan-outs stay affordable. Use scope='children' to set the default "
            "for subagents without changing your own." + note
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "level": {
                    "type": "string",
                    "enum": _levels_enum(levels),
                    "description": (
                        "Target effort. Only the levels listed in this enum "
                        "exist on this backend -- they are detected from it, "
                        "not assumed. 'inherit' restores the configured "
                        "default. Anything else is clamped down to the nearest "
                        "level the backend implements, never up."
                    ),
                },
                "activity": {
                    "type": "string",
                    "description": (
                        "Named activity from the active skill's "
                        "metadata.hermes.reasoning.activities map (e.g. "
                        "'research', 'cleanup'). Resolves to that activity's "
                        "level; ignored when 'level' is given."
                    ),
                },
                "scope": {
                    "type": "string",
                    "enum": ["self", "children", "both"],
                    "description": (
                        "'self' (default) changes your own level. 'children' "
                        "sets the default for subagents you spawn next, "
                        "leaving yours alone. 'both' does each."
                    ),
                },
                "reason": {
                    "type": "string",
                    "description": (
                        "One line on why this level fits the work ahead. "
                        "Logged for the user; keep it short."
                    ),
                },
            },
            "required": [],
        },
    }


# ── sampling ─────────────────────────────────────────────────────────────


def param_property(name: str, default=None) -> dict:
    spec = P.spec(name)
    doc = spec.doc
    if isinstance(default, (int, float)) and not isinstance(default, bool):
        doc += f" Backend default: {round(float(default), 4)}."
    return {
        "type": "number" if spec.kind == "float" else "integer",
        "minimum": spec.low,
        "maximum": spec.high,
        "description": doc,
    }


def set_sampling_schema(names: Optional[Sequence[str]] = None,
                        defaults: Optional[dict] = None, source: str = "") -> dict:
    names = list(state.allowed(names or ()))
    defaults = defaults or {}
    listing = ", ".join(names) if names else "none detected"
    preset_map = state.presets()
    return {
        "name": "set_sampling",
        "description": (
            "Change the decoding parameters -- temperature and the rest of the "
            "sampling knobs -- for yourself and/or for the subagents you spawn "
            "next. Takes effect on your next model call in this session; it "
            "does not rewrite history or the system prompt. Lower temperature "
            "(preset 'precise') for code, exact recall and structured output, "
            "where one right answer exists; raise it ('creative') for "
            "brainstorming and prose. Reset when the task changes character. "
            f"This backend accepts: {listing}"
            + (f" (detected from {source})." if source else ".")
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "preset": {
                    "type": "string",
                    "enum": sorted(preset_map),
                    "description": (
                        "A named starting point applied before 'params': "
                        + "; ".join(
                            f"{n} = {', '.join(f'{k}={v}' for k, v in sorted(vals.items()))}"
                            for n, vals in sorted(preset_map.items())
                        )
                        + ". Knobs the backend lacks are skipped."
                    ),
                },
                "params": {
                    "type": "object",
                    "description": (
                        "Explicit values, overriding the preset. Only the "
                        "listed knobs exist on this backend; anything else is "
                        "rejected, and out-of-range values are clamped."
                    ),
                    "properties": {
                        name: param_property(name, defaults.get(name)) for name in names
                    },
                    "additionalProperties": False,
                },
                "activity": {
                    "type": "string",
                    "description": (
                        "Named activity from the active skill's "
                        "metadata.hermes.sampling.activities map. Ignored when "
                        "'preset' or 'params' is given."
                    ),
                },
                "scope": {
                    "type": "string",
                    "enum": ["self", "children", "both"],
                    "description": (
                        "'self' (default) changes your own decoding. "
                        "'children' sets what the subagents you spawn next "
                        "start with, leaving yours alone. 'both' does each."
                    ),
                },
                "reset": {
                    "type": "boolean",
                    "description": (
                        "Drop every sampling override and return to the "
                        "configured defaults. Applied before preset/params, so "
                        "you can reset and re-set in one call."
                    ),
                },
                "reason": {
                    "type": "string",
                    "description": "One line on why these values fit the work ahead.",
                },
            },
            "required": [],
        },
    }


# ── status ───────────────────────────────────────────────────────────────


def inference_status_schema() -> dict:
    return {
        "name": "inference_status",
        "description": (
            "Report everything currently in force: your reasoning effort and "
            "sampling parameters, what your next subagents will start with, "
            "any policy a loaded skill asked for, the levels and knobs this "
            "backend actually accepts (with its defaults), and the operator's "
            "limits. Call it when unsure whether an earlier setting still "
            "applies, or before tuning blind."
        ),
        "parameters": {"type": "object", "properties": {}, "required": []},
    }
