"""What the backend in use actually accepts — reasoning levels and samplers.

One module for both, because both answers come from the same places and, for a
local server, from the same HTTP response. A llama.cpp-style ``/props`` carries
the served model's chat template (which enumerates the reasoning efforts it
validates against) *and* ``default_generation_settings.params`` (every sampler
the server exposes, with its live default). Fetching it once and caching it
serves both detections.

Why detect at all: offering a knob the backend does not implement is not free.

* ``reasoning_effort: high`` against a Qwen3-family GGUF returns HTTP 500 —
  ``Unexpected reasoning effort high. Supported types are xhigh (default),
  medium, and low`` — raised by the chat template itself.
* ``top_k`` passed as a top-level kwarg raises ``TypeError`` inside the OpenAI
  SDK before any request is sent, and an unknown body field earns a 400 from a
  strict server.

Resolution order (levels): explicit setting → provider profile attribute →
the canonical tables in ``agent/reasoning_effort.py`` → the served model's chat
template → the full ladder (unrestricted).

Resolution order (samplers): explicit setting → the served model's ``/props``
→ a per-provider table → the OpenAI standard set.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
import urllib.parse
import urllib.request
from typing import Any, Dict, Optional, Sequence, Tuple

from . import effort, params as P

logger = logging.getLogger(__name__)

PROBE_TIMEOUT_SECONDS = 2.0
_NEGATIVE_TTL_SECONDS = 300.0

_LOCK = threading.RLock()
_LEVEL_CACHE: Dict[tuple, "LevelDetection"] = {}
_PARAM_CACHE: Dict[tuple, "ParamDetection"] = {}
_PROPS_CACHE: Dict[Tuple[str, str], Tuple[Optional[dict], float]] = {}


# ── shared identity + /props probe ───────────────────────────────────────


def identity(agent: Any = None) -> Tuple[str, str, str, str]:
    """(model, provider, base_url, api_mode) for the live agent, else config."""
    if agent is not None:
        return (
            str(getattr(agent, "model", "") or ""),
            str(getattr(agent, "provider", "") or ""),
            str(getattr(agent, "base_url", "") or ""),
            str(getattr(agent, "api_mode", "") or ""),
        )
    try:
        from hermes_cli.config import load_config

        cfg = (load_config() or {}).get("model") or {}
        return (
            str(cfg.get("default") or ""),
            str(cfg.get("provider") or ""),
            str(cfg.get("base_url") or ""),
            str(cfg.get("api_mode") or ""),
        )
    except Exception:
        return ("", "", "", "")


def _props_root(base_url: str) -> str:
    root = (base_url or "").rstrip("/")
    for suffix in ("/v1", "/openai/v1", "/api/v1"):
        if root.endswith(suffix):
            return root[: -len(suffix)]
    return root


def _describes_a_model(payload: Optional[dict]) -> bool:
    """Does this ``/props`` describe a served model, or is it a stub?

    A llama.cpp *router* (``role: "router"``, several models behind one port)
    answers the bare ``/props`` with a stub: no ``chat_template`` and
    ``default_generation_settings.params: null``. That detects as nothing and
    falls through to the unrestricted ladder, which is the whole failure this
    module exists to prevent — so a stub is treated as no answer at all.
    """
    if not isinstance(payload, dict):
        return False
    if chat_template_of(payload):
        return True
    settings = payload.get("default_generation_settings")
    return isinstance(settings, dict) and isinstance(settings.get("params"), dict)


def _get_props(url: str) -> Optional[dict]:
    try:
        request = urllib.request.Request(url, headers={"Accept": "application/json"})
        with urllib.request.urlopen(request, timeout=PROBE_TIMEOUT_SECONDS) as response:
            loaded = json.loads(response.read().decode("utf-8", errors="replace"))
        return loaded if isinstance(loaded, dict) else None
    except Exception as exc:
        logger.debug("inference-control: /props probe failed for %s (%s)", url, exc)
        return None


def fetch_props(base_url: str, model: str = "") -> Optional[dict]:
    """GET ``/props`` once per (endpoint, model); failures cached as unknown.

    ``/props?model=<id>`` is asked for first whenever the model is known: a
    router serves the real per-model props only there, while a single-model
    llama-server ignores the query string and answers the same either way. The
    bare path stays as the fallback for servers that reject the query.
    """
    root = _props_root(base_url)
    if not root:
        return None
    key = (root, model or "")
    with _LOCK:
        cached = _PROPS_CACHE.get(key)
        if cached is not None:
            payload, stamp = cached
            if payload is not None or (time.monotonic() - stamp) < _NEGATIVE_TTL_SECONDS:
                return payload

    urls = [f"{root}/props"]
    if model:
        urls.insert(0, f"{root}/props?model={urllib.parse.quote(model, safe='')}")

    payload = None
    for url in urls:
        candidate = _get_props(url)
        if _describes_a_model(candidate):
            payload = candidate
            break
        if payload is None:
            payload = candidate

    with _LOCK:
        # Only a real answer is cached for good; a stub is cached negatively so
        # a model that was not resident yet is re-probed after the TTL.
        _PROPS_CACHE[key] = (
            payload if _describes_a_model(payload) else None, time.monotonic()
        )
    return payload


# ── reasoning levels ─────────────────────────────────────────────────────


class LevelDetection:
    __slots__ = ("levels", "source", "default", "model", "detail", "_ts")

    def __init__(self, levels: Sequence[str], source: str, default: Optional[str] = None,
                 model: str = "", detail: str = ""):
        ladder = effort.ladder()
        ordered = tuple(l for l in ladder if l in set(levels)) or ladder
        self.levels = ordered
        self.source = source
        self.default = default
        self.model = model
        self.detail = detail
        self._ts = time.monotonic()

    @property
    def restricted(self) -> bool:
        return self.source != "ladder" and set(self.levels) != set(effort.ladder())

    def as_dict(self) -> dict:
        payload = {"levels": list(self.levels), "source": self.source, "model": self.model or None}
        if self.default:
            payload["backend_default"] = self.default
        if self.detail:
            payload["detail"] = self.detail
        return payload


def _levels_from_provider_profile(provider: str):
    if not provider:
        return None
    try:
        from providers import get_provider_profile

        profile = get_provider_profile(provider)
    except Exception:
        return None
    for attr in ("supported_reasoning_efforts", "reasoning_efforts"):
        declared = getattr(profile, attr, None)
        try:
            if callable(declared):
                declared = declared()
            if declared:
                return tuple(declared), attr
        except Exception:
            continue
    return None


def _levels_from_table(model: str, provider: str, api_mode: str, base_url: str):
    try:
        from agent import reasoning_effort as core
    except Exception:
        return None

    slug = f"{provider} {model} {base_url}".lower()
    mode = (api_mode or "").strip().lower()

    if mode == "codex_responses" or "codex" in slug or "gpt-5" in slug:
        return core.codex_supported_efforts(model), "codex"
    if "kimi" in slug or "moonshot" in slug:
        return core.kimi_supported_efforts(model), "moonshot/kimi"
    if "grok" in slug or "x.ai" in slug or provider.lower() in {"xai", "x-ai"}:
        modern = re.search(r"grok-?([5-9]|4\.[6-9])", slug)
        return (core.XAI_GROK46_EFFORTS if modern else core.XAI_LEGACY_EFFORTS), "xai"
    if "glm-5.3" in slug:
        return core.GLM53_EFFORTS, "glm-5.3"
    if "glm-5.2" in slug:
        return core.GLM52_EFFORTS, "glm-5.2"
    if "deepseek" in slug:
        return core.DEEPSEEK_V4_EFFORTS, "deepseek"
    if "ollama.com" in slug or provider.lower() in {"ollama-cloud", "ollama_cloud"}:
        return core.OLLAMA_CLOUD_EFFORTS, "ollama-cloud"
    if "solar" in slug or "upstage" in slug:
        return core.SOLAR_EFFORTS, "upstage/solar"
    if "tokenhub" in slug:
        return core.TOKENHUB_EFFORTS, "tokenhub"
    if "openrouter" in slug or provider.lower() in {"nous", "nous-portal", "nousresearch"}:
        return core.OPENAI_COMPAT_WIRE_EFFORTS, "openai-compatible wire"
    if "github" in slug:
        try:
            from hermes_cli.models import github_model_reasoning_efforts

            declared = github_model_reasoning_efforts(model)
            if declared:
                return tuple(declared), "github-models"
        except Exception:
            pass
    return None


_TUPLE_RE = re.compile(
    r"reasoning_effort[^\n]{0,80}?\b(?:not\s+)?in\s*[\(\[]([^)\]]{0,200})[\)\]]", re.IGNORECASE
)
_EQUALITY_RE = re.compile(r"reasoning_effort\s*==\s*['\"]([a-z]+)['\"]", re.IGNORECASE)
_DEFAULT_RE = re.compile(r"reasoning_effort\s*\|\s*default\(\s*['\"]([a-z]+)['\"]", re.IGNORECASE)
_QUOTED_RE = re.compile(r"['\"]([a-z]+)['\"]")


def levels_from_chat_template(template: str) -> Tuple[Tuple[str, ...], Optional[str]]:
    """Extract the efforts a Jinja chat template validates against."""
    if not template or "reasoning_effort" not in template:
        return (), None
    ladder = set(effort.ladder())
    found: list = []
    for match in _TUPLE_RE.finditer(template):
        found.extend(t for t in _QUOTED_RE.findall(match.group(1)) if t in ladder)
    if not found:
        found = [t for t in _EQUALITY_RE.findall(template) if t in ladder]
    default_match = _DEFAULT_RE.search(template)
    default = default_match.group(1) if default_match else None
    if default in ladder and default not in found and found:
        found.append(default)
    ordered = tuple(l for l in effort.ladder() if l in set(found))
    return ordered, (default if default in ladder else None)


def chat_template_of(payload: Optional[dict]) -> Optional[str]:
    if not isinstance(payload, dict):
        return None
    template = payload.get("chat_template")
    if not template:
        settings = payload.get("default_generation_settings")
        if isinstance(settings, dict):
            template = settings.get("chat_template")
    return template if isinstance(template, str) else None


def detect_levels(model: str = "", provider: str = "", base_url: str = "", api_mode: str = "",
                  *, settings: Optional[dict] = None) -> LevelDetection:
    settings = settings or {}

    configured = settings.get("supported_levels")
    if configured:
        levels = [l for l in (effort.normalize(v) for v in configured) if l and l != effort.INHERIT]
        if levels:
            return LevelDetection(levels, "setting", model=model)

    declared = _levels_from_provider_profile(provider)
    if declared:
        return LevelDetection(declared[0], "provider-profile", model=model, detail=declared[1])

    table = _levels_from_table(model, provider, api_mode, base_url)
    if table:
        return LevelDetection(table[0], "provider-table", model=model, detail=table[1])

    if settings.get("probe_props", True):
        template = chat_template_of(fetch_props(base_url, model))
        if template:
            levels, default = levels_from_chat_template(template)
            if levels:
                return LevelDetection(
                    levels, "chat-template", default=default, model=model,
                    detail=f"{base_url} /props",
                )

    return LevelDetection(effort.ladder(), "ladder", model=model)


def levels_for_agent(agent: Any = None, settings: Optional[dict] = None,
                     refresh: bool = False) -> LevelDetection:
    model, provider, base_url, api_mode = identity(agent)
    settings = settings or {}
    key = (
        model, provider, base_url, api_mode,
        str(sorted(settings.get("supported_levels") or [])),
        bool(settings.get("probe_props", True)),
    )
    with _LOCK:
        cached = _LEVEL_CACHE.get(key)
        if cached is not None and not refresh:
            if cached.source != "ladder" or (time.monotonic() - cached._ts) < _NEGATIVE_TTL_SECONDS:
                return cached
    found = detect_levels(model, provider, base_url, api_mode, settings=settings)
    with _LOCK:
        _LEVEL_CACHE[key] = found
    if found.restricted:
        logger.info(
            "inference-control: %s accepts reasoning levels %s (via %s)",
            model or "the configured model", ", ".join(found.levels), found.source,
        )
    return found


# ── sampling parameters ──────────────────────────────────────────────────

#: Knobs the OpenAI SDK takes as real keyword arguments.
OPENAI_STANDARD = ("temperature", "top_p", "presence_penalty", "frequency_penalty", "seed")
#: OpenRouter forwards the local sampler family to the upstream engine.
OPENROUTER_EXTRA = ("top_k", "min_p", "repetition_penalty", "top_a")
#: Local OpenAI-compatible servers (Ollama, LM Studio, vLLM).
LOCAL_EXTRA = ("top_k", "min_p", "typical_p", "repeat_penalty", "repeat_last_n")
#: Anthropic Messages accepts exactly these three.
ANTHROPIC_SET = ("temperature", "top_p", "top_k")


class ParamDetection:
    __slots__ = ("names", "defaults", "source", "model", "detail", "_ts")

    def __init__(self, names: Sequence[str], source: str, defaults: Optional[dict] = None,
                 model: str = "", detail: str = ""):
        known = {n for n in (P.canonical(n) for n in names) if n}
        self.names = tuple(n for n in P.PARAMS if n in known)
        self.defaults = {k: v for k, v in (defaults or {}).items() if k in known}
        self.source = source
        self.model = model
        self.detail = detail
        self._ts = time.monotonic()

    def as_dict(self) -> dict:
        payload: Dict[str, Any] = {
            "params": list(self.names), "source": self.source, "model": self.model or None,
        }
        if self.defaults:
            payload["backend_defaults"] = self.defaults
        if self.detail:
            payload["detail"] = self.detail
        return payload


def params_from_props(payload: Optional[dict]) -> Tuple[Tuple[str, ...], Dict[str, Any]]:
    """Sampler names + live defaults from a llama.cpp-style ``/props``."""
    if not isinstance(payload, dict):
        return (), {}
    settings = payload.get("default_generation_settings")
    live = settings.get("params") if isinstance(settings, dict) else None
    if not isinstance(live, dict):
        return (), {}
    names, defaults = [], {}
    for raw_name, value in live.items():
        name = P.canonical(raw_name)
        if not name:
            continue
        names.append(name)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            defaults[name] = value
    return tuple(names), defaults


def _params_from_table(model: str, provider: str, api_mode: str, base_url: str):
    slug = f"{provider} {model} {base_url}".lower()
    mode = (api_mode or "").strip().lower()
    if mode == "anthropic_messages" or "anthropic" in slug:
        return ANTHROPIC_SET, "anthropic-messages"
    if mode == "codex_responses" or "codex" in slug:
        return ("temperature", "top_p", "seed"), "codex-responses"
    if "openrouter" in slug:
        return OPENAI_STANDARD + OPENROUTER_EXTRA, "openrouter"
    if "ollama" in slug or "lmstudio" in slug or "127.0.0.1" in slug or "localhost" in slug:
        return OPENAI_STANDARD + LOCAL_EXTRA, "local openai-compatible"
    if "openai.com" in slug or provider.strip().lower() == "openai":
        return OPENAI_STANDARD, "openai"
    return None


def detect_params(model: str = "", provider: str = "", base_url: str = "", api_mode: str = "",
                  *, settings: Optional[dict] = None) -> ParamDetection:
    settings = settings or {}

    configured = settings.get("supported_params")
    if configured:
        names = [n for n in (P.canonical(v) for v in configured) if n]
        if names:
            return ParamDetection(names, "setting", model=model)

    if settings.get("probe_props", True):
        names, defaults = params_from_props(fetch_props(base_url, model))
        if names:
            return ParamDetection(
                names, "props", defaults=defaults, model=model, detail=f"{base_url} /props"
            )

    table = _params_from_table(model, provider, api_mode, base_url)
    if table:
        return ParamDetection(table[0], "provider-table", model=model, detail=table[1])

    return ParamDetection(OPENAI_STANDARD, "openai-standard", model=model)


def params_for_agent(agent: Any = None, settings: Optional[dict] = None,
                     refresh: bool = False) -> ParamDetection:
    model, provider, base_url, api_mode = identity(agent)
    settings = settings or {}
    key = (
        model, provider, base_url, api_mode,
        str(sorted(settings.get("supported_params") or [])),
        bool(settings.get("probe_props", True)),
    )
    with _LOCK:
        cached = _PARAM_CACHE.get(key)
        if cached is not None and not refresh:
            weak = cached.source in {"openai-standard", "provider-table"}
            if not weak or (time.monotonic() - cached._ts) < _NEGATIVE_TTL_SECONDS:
                return cached
    found = detect_params(model, provider, base_url, api_mode, settings=settings)
    with _LOCK:
        _PARAM_CACHE[key] = found
    logger.info(
        "inference-control: %s accepts %d sampler(s) via %s",
        model or "the configured model", len(found.names), found.source,
    )
    return found


def clamp_to_supported(level: str, levels: Sequence[str]) -> str:
    """Clamp a reasoning level onto *levels* using Hermes' own policy."""
    if level == effort.INHERIT or not levels:
        return level
    if level in levels:
        return level
    try:
        from agent.reasoning_effort import clamp_effort

        return clamp_effort(level, list(levels)) or level
    except Exception:
        ladder = effort.ladder()
        weaker = [l for l in levels if ladder.index(l) < ladder.index(level)]
        return max(weaker, key=ladder.index) if weaker else min(levels, key=ladder.index)


def clear_cache() -> None:
    with _LOCK:
        _LEVEL_CACHE.clear()
        _PARAM_CACHE.clear()
        _PROPS_CACHE.clear()
