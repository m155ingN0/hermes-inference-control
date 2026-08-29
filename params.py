"""Sampling-parameter vocabulary: what each knob is, and where it rides.

Two facts drive this table.

**Wire placement.** Hermes calls ``client.chat.completions.create(**api_kwargs)``
against the OpenAI SDK, whose signature is a fixed list. ``temperature`` and
``top_p`` are real keyword arguments; ``top_k``, ``min_p``, ``repeat_penalty``
and friends are not, and passing one at the top level raises ``TypeError``
before a request is ever sent. Those must travel inside ``extra_body``, which
the SDK splices into the JSON body — exactly where llama.cpp, Ollama, LM Studio
and OpenRouter read them from. Every knob therefore declares ``wire="top"`` or
``wire="body"``, and the plugin routes it accordingly.

**Ranges.** A model asked to "raise the temperature" will happily emit 5.0.
Each knob carries the range its backends accept so the plugin can clamp instead
of letting the provider 400.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

TOP = "top"
BODY = "body"


class Param:
    __slots__ = ("name", "kind", "low", "high", "wire", "doc")

    def __init__(self, name: str, kind: str, low: float, high: float, wire: str, doc: str):
        self.name = name
        self.kind = kind  # "float" | "int"
        self.low = low
        self.high = high
        self.wire = wire
        self.doc = doc

    def coerce(self, value: Any) -> Tuple[Optional[Any], Optional[str]]:
        """Return (clamped_value, note) or (None, error)."""
        if isinstance(value, bool):
            return None, f"{self.name} expects a number, got a boolean"
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None, f"{self.name} expects a number, got {value!r}"
        note = None
        if number < self.low or number > self.high:
            note = f"{self.name} {number} clamped into [{self.low}, {self.high}]"
            number = max(self.low, min(self.high, number))
        if self.kind == "int":
            number = int(round(number))
        return number, note


def _p(name, kind, low, high, wire, doc):
    return Param(name, kind, low, high, wire, doc)


#: Every knob the plugin knows how to place on the wire.
PARAMS: Dict[str, Param] = {
    p.name: p
    for p in (
        _p("temperature", "float", 0.0, 2.0, TOP,
           "Randomness of the next-token distribution. Low = repeatable, high = varied."),
        _p("top_p", "float", 0.0, 1.0, TOP,
           "Nucleus sampling: keep the smallest set of tokens whose probability sums to this."),
        _p("top_k", "int", 0, 500, BODY,
           "Keep only the K most likely tokens. 0 disables the cutoff."),
        _p("min_p", "float", 0.0, 1.0, BODY,
           "Drop tokens below this fraction of the top token's probability."),
        _p("typical_p", "float", 0.0, 1.0, BODY,
           "Locally-typical sampling; 1.0 disables it."),
        _p("top_n_sigma", "float", -1.0, 10.0, BODY,
           "Keep tokens within N standard deviations of the top logit. -1 disables."),
        _p("presence_penalty", "float", -2.0, 2.0, TOP,
           "Penalise tokens that already appeared at all."),
        _p("frequency_penalty", "float", -2.0, 2.0, TOP,
           "Penalise tokens in proportion to how often they appeared."),
        _p("repeat_penalty", "float", 0.0, 2.0, BODY,
           "llama.cpp repetition penalty over the last repeat_last_n tokens."),
        _p("repeat_last_n", "int", -1, 8192, BODY,
           "How many recent tokens the repetition penalty looks at."),
        _p("repetition_penalty", "float", 0.0, 2.0, BODY,
           "OpenRouter/vLLM spelling of the repetition penalty."),
        _p("seed", "int", -1, 2**31 - 1, TOP,
           "Fix the RNG seed for reproducible sampling."),
        _p("mirostat", "int", 0, 2, BODY,
           "Mirostat mode: 0 off, 1 v1, 2 v2. Overrides top_k/top_p when on."),
        _p("mirostat_tau", "float", 0.0, 10.0, BODY, "Mirostat target entropy."),
        _p("mirostat_eta", "float", 0.0, 1.0, BODY, "Mirostat learning rate."),
        _p("dynatemp_range", "float", 0.0, 5.0, BODY,
           "Dynamic-temperature span around `temperature`. 0 disables."),
        _p("dynatemp_exponent", "float", 0.0, 10.0, BODY, "Dynamic-temperature curve."),
        _p("xtc_probability", "float", 0.0, 1.0, BODY, "Exclude-top-choices probability."),
        _p("xtc_threshold", "float", 0.0, 1.0, BODY, "Exclude-top-choices threshold."),
        _p("dry_multiplier", "float", 0.0, 5.0, BODY, "DRY repetition-penalty strength. 0 disables."),
        _p("dry_base", "float", 1.0, 4.0, BODY, "DRY penalty base."),
        _p("dry_allowed_length", "int", 0, 64, BODY, "DRY: repeat length allowed before penalising."),
        _p("dry_penalty_last_n", "int", -1, 8192, BODY, "DRY lookback window."),
        _p("min_keep", "int", 0, 100, BODY, "Minimum tokens a sampler chain must keep."),
        _p("top_a", "float", 0.0, 1.0, BODY, "OpenRouter top-a sampling. 0 disables."),
    )
}

#: Aliases a model might reasonably emit.
ALIASES = {
    "temp": "temperature",
    "topp": "top_p",
    "top-p": "top_p",
    "topk": "top_k",
    "top-k": "top_k",
    "minp": "min_p",
    "min-p": "min_p",
    "rep_pen": "repeat_penalty",
    "repetition-penalty": "repetition_penalty",
}

#: Named starting points. Only the knobs a backend actually has are applied.
DEFAULT_PRESETS: Dict[str, Dict[str, float]] = {
    "deterministic": {"temperature": 0.0, "top_p": 1.0, "top_k": 1},
    "precise": {"temperature": 0.15, "top_p": 0.9, "top_k": 20, "min_p": 0.05},
    "balanced": {"temperature": 0.7, "top_p": 0.95, "top_k": 40, "min_p": 0.05},
    "creative": {"temperature": 1.1, "top_p": 0.98, "top_k": 80, "min_p": 0.02},
}


def canonical(name: Any) -> Optional[str]:
    key = str(name or "").strip().lower()
    key = ALIASES.get(key, key)
    return key if key in PARAMS else None


def spec(name: str) -> Optional[Param]:
    return PARAMS.get(name)


def split_by_wire(values: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Split canonical values into (top-level kwargs, extra_body fields)."""
    top: Dict[str, Any] = {}
    body: Dict[str, Any] = {}
    for name, value in values.items():
        param = PARAMS.get(name)
        if param is None:
            continue
        (top if param.wire == TOP else body)[name] = value
    return top, body
