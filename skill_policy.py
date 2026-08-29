"""Per-skill and per-activity inference policy, declared in frontmatter.

Skills are knowledge documents — Hermes has no declarative field for how hard
to think or how to decode while one is active. ``metadata.hermes`` is an open
namespace (the core's condition/config extractors ignore keys they don't
know), so this plugin reads two more blocks there:

```yaml
metadata:
  hermes:
    reasoning:
      self: high                       # level while this skill is active
      children: low                    # default for subagents it spawns
      activities:
        research: xhigh
        cleanup: minimal
    sampling:
      self: precise                    # a preset name, or an explicit mapping
      children: {temperature: 0.2}
      activities:
        brainstorm: creative
        extraction: {temperature: 0.0, top_k: 1}
```

Both accept a bare shorthand: ``reasoning: high`` and ``sampling: precise``
mean "self". The policy is picked up when the agent loads the skill with
``skill_view`` — nothing has to be duplicated into config.yaml. ``self`` is
applied immediately; ``children`` becomes the session default for delegated
subagents; ``activities`` are named phases the agent selects by name.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional

from . import effort, params as P, runtime, state

logger = logging.getLogger(__name__)

_MAX_SKILL_BYTES = 512_000


def _hermes_block(frontmatter: Dict[str, Any]) -> dict:
    if not isinstance(frontmatter, dict):
        return {}
    metadata = frontmatter.get("metadata")
    hermes = metadata.get("hermes") if isinstance(metadata, dict) else None
    return hermes if isinstance(hermes, dict) else {}


def _parse_reasoning(raw: Any) -> Optional[dict]:
    if raw is None:
        return None
    policy: Dict[str, Any] = {"activities": {}}
    if isinstance(raw, str) or raw is False:
        level = effort.normalize(raw)
        if level and level != effort.INHERIT:
            policy["self"] = state.bound(level)
        return policy if policy.get("self") else None
    if not isinstance(raw, dict):
        return None
    for key in ("self", "children"):
        level = effort.normalize(raw.get(key)) if key in raw else None
        if level and level != effort.INHERIT:
            policy[key] = state.bound(level)
    activities = raw.get("activities")
    if isinstance(activities, dict):
        for name, value in activities.items():
            level = effort.normalize(value)
            if level and level != effort.INHERIT:
                policy["activities"][str(name).strip().lower()] = state.bound(level)
    if not (policy.get("self") or policy.get("children") or policy["activities"]):
        return None
    return policy


def _resolve_params(raw: Any) -> Optional[dict]:
    """A preset name or an explicit mapping → a canonical param mapping."""
    if isinstance(raw, str):
        preset = state.presets().get(raw.strip().lower())
        return dict(preset) if preset else None
    if not isinstance(raw, dict):
        return None
    values = {}
    for key, value in raw.items():
        name = P.canonical(key)
        if name:
            values[name] = value
    return values or None


def _parse_sampling(raw: Any) -> Optional[dict]:
    if raw is None:
        return None
    policy: Dict[str, Any] = {"activities": {}}
    if isinstance(raw, str):
        values = _resolve_params(raw)
        if not values:
            return None
        policy["self"] = values
        return policy
    if not isinstance(raw, dict):
        return None
    for key in ("self", "children"):
        values = _resolve_params(raw.get(key)) if key in raw else None
        if values:
            policy[key] = values
    activities = raw.get("activities")
    if isinstance(activities, dict):
        for name, value in activities.items():
            values = _resolve_params(value)
            if values:
                policy["activities"][str(name).strip().lower()] = values
    if not (policy.get("self") or policy.get("children") or policy["activities"]):
        return None
    return policy


def parse_policy(frontmatter: Dict[str, Any], skill_name: str = "") -> Optional[dict]:
    """Extract both blocks from parsed frontmatter, or None when neither exists."""
    hermes = _hermes_block(frontmatter)
    reasoning = _parse_reasoning(hermes.get("reasoning"))
    sampling = _parse_sampling(hermes.get("sampling"))
    if not reasoning and not sampling:
        return None
    policy: Dict[str, Any] = {"skill": skill_name}
    if reasoning:
        policy["reasoning"] = reasoning
    if sampling:
        policy["sampling"] = sampling
    return policy


def policy_from_file(skill_md: Path, skill_name: str = "") -> Optional[dict]:
    """Read a SKILL.md and return its inference policy, if any."""
    try:
        path = Path(skill_md)
        if not path.is_file() or path.stat().st_size > _MAX_SKILL_BYTES:
            return None
        text = path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return None
    try:
        from agent.skill_utils import parse_frontmatter

        frontmatter, _ = parse_frontmatter(text)
    except Exception:
        frontmatter = _parse_frontmatter_fallback(text)
    return parse_policy(frontmatter or {}, skill_name or path.parent.name)


def _parse_frontmatter_fallback(text: str) -> Dict[str, Any]:
    """YAML frontmatter parse for use outside a Hermes process (tests)."""
    if not text.startswith("---"):
        return {}
    parts = text.split("---", 2)
    if len(parts) < 3:
        return {}
    try:
        import yaml

        loaded = yaml.safe_load(parts[1])
        return loaded if isinstance(loaded, dict) else {}
    except Exception:
        return {}


def _source_path_from_result(result: Any) -> Optional[str]:
    if not isinstance(result, str) or "_source_path" not in result:
        return None
    try:
        payload = json.loads(result)
    except Exception:
        return None
    if not isinstance(payload, dict) or payload.get("success") is False:
        return None
    path = payload.get("_source_path")
    return str(path) if path else None


def _resolve_by_name(name: str) -> Optional[Path]:
    """Fallback lookup when the tool result carried no source path."""
    bare = str(name or "").split(":")[-1].strip().strip("/")
    if not bare:
        return None
    try:
        from agent.skill_utils import get_all_skills_dirs

        roots = get_all_skills_dirs()
    except Exception:
        return None
    for root in roots:
        try:
            direct = Path(root) / bare / "SKILL.md"
            if direct.is_file():
                return direct
            for candidate in Path(root).glob(f"*/{bare}/SKILL.md"):
                return candidate
        except Exception:
            continue
    return None


def apply_from_skill_view(args: Dict[str, Any], result: Any) -> Optional[dict]:
    """``post_tool_call`` handler for ``skill_view``.

    A skill that declares nothing leaves the previous policy untouched, so
    reading a reference file mid-workflow never silently resets anything.
    """
    if not state.SETTINGS.get("apply_skill_policy", True):
        return None
    args = args or {}
    if args.get("file_path"):
        return None  # a linked file, not the skill's own SKILL.md

    name = str(args.get("name") or "")
    path = _source_path_from_result(result) or _resolve_by_name(name)
    if not path:
        return None

    policy = policy_from_file(Path(path), name)
    if not policy:
        return None

    agent = runtime.active_agent()
    session_id = runtime.session_id_of(agent)
    state.set_skill_policy(session_id, policy)
    if agent is None:
        return policy

    reasoning = policy.get("reasoning") or {}
    if reasoning.get("self"):
        try:
            applied = runtime.apply_level(agent, reasoning["self"])
            state.set_self_level(session_id, applied)
            logger.info(
                "inference-control: skill '%s' set reasoning effort to '%s'",
                policy.get("skill") or name, applied,
            )
        except Exception:
            logger.debug("inference-control: skill level apply failed", exc_info=True)

    sampling = policy.get("sampling") or {}
    if sampling.get("self"):
        try:
            clean, _, _ = runtime.sanitize_params(
                sampling["self"], runtime.supported_params(agent).names
            )
            if clean:
                in_force = runtime.apply_params(agent, clean)
                state.set_self_params(session_id, in_force)
                logger.info(
                    "inference-control: skill '%s' set sampling to %s",
                    policy.get("skill") or name, clean,
                )
        except Exception:
            logger.debug("inference-control: skill sampling apply failed", exc_info=True)
    return policy
