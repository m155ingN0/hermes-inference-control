---
name: inference-control
description: Tune your own reasoning effort and sampling, per subagent and per skill activity.
version: 1.0.0
author: inference-control plugin
license: MIT
platforms: [linux, macos, windows]
metadata:
  hermes:
    tags: [reasoning, sampling, temperature, delegation, cost-control]
    related_skills: [hermes-subagent-delegation]
    requires_tools: [set_reasoning_effort, set_sampling]
    reasoning:
      activities:
        planning: high
        research: medium
        implementation: high
        mechanical: low
        review: xhigh
    sampling:
      activities:
        planning: balanced
        extraction: deterministic
        implementation: precise
        brainstorm: creative
---

# Inference Control

How to spend thinking and how to decode — deliberately, per phase, per
subagent.

## When to Use

- A subtask is much harder (or much easier) than the rest of the session.
- The work changes character: exact extraction, then open brainstorming.
- You are about to fan out with `delegate_task` and the workers are not all
  equally hard.
- You are writing a skill whose phases deserve different settings.

## What exists on this backend

Both vocabularies are **detected**, not assumed: reasoning levels come from
provider tables or the served model's own chat template, sampling knobs from
the server's reported defaults. `inference_status` shows exactly what is
available and how it was found. Only what appears in each tool's schema
exists; out-of-range asks are clamped down, never up.

## Reasoning effort

The ladder is `none < minimal < low < medium < high < xhigh < max < ultra`,
narrowed to what the backend implements.

| Work | Where on the ladder |
|---|---|
| File collection, greps, formatting, running a known command | the weakest level offered |
| Ordinary edits, summarizing, routine review | the middle |
| Debugging, design, ambiguous requirements, multi-file analysis | near the top |
| Final adversarial review of something expensive to get wrong | the strongest offered |

```
set_reasoning_effort(level="xhigh", reason="root-causing a race condition")
set_reasoning_effort(level="low",   reason="mechanical rename across 40 files")
set_reasoning_effort(level="inherit")          # back to the configured default
```

## Sampling

```
set_sampling(preset="precise",  reason="writing code")
set_sampling(preset="creative", reason="naming candidates")
set_sampling(params={"temperature": 0.0, "top_k": 1}, reason="exact extraction")
set_sampling(reset=true)
```

Rules of thumb: temperature near 0 when exactly one answer is right (code,
extraction, structured output, arithmetic); mid-range for ordinary prose and
review; high only when you want variety. `top_k` / `top_p` / `min_p` trim the
tail — tighten them together with temperature rather than instead of it.

Both settings take effect on your **next** model call in this session; they do
not rewrite history or the system prompt. A subagent calling either changes
its own run, not its parent's.

## Per-subagent

`delegate_task` takes `reasoning_effort` and `sampling` per task — this is the
part plain Hermes cannot do, since it resolves one setting for every child.

When `delegation.max_concurrent_children` is 1, Hermes refuses a multi-task
batch outright; delegate one at a time and give each call its own settings:

```
delegate_task(goal="List every call site of parse_config()",
              reasoning_effort="low",   sampling={"temperature": 0.0})
delegate_task(goal="Diagnose why the retry loop deadlocks",
              reasoning_effort="xhigh", sampling={"temperature": 0.3})
```

Where the cap allows a batch:

```
delegate_task(tasks=[
  {"goal": "List every call site of parse_config()",
   "reasoning_effort": "low",   "sampling": {"temperature": 0.0}},
  {"goal": "Diagnose why the retry loop deadlocks",
   "reasoning_effort": "xhigh", "sampling": {"temperature": 0.3}},
])
```

Or a default for a whole fan-out, without touching your own run:

```
set_reasoning_effort(level="low", scope="children")
set_sampling(preset="precise",    scope="children")
```

Precedence: per-task value > top-level value on the call > `scope="children"` >
skill `children:` > the plugin's configured default > Hermes' own resolution.
Already-running children keep what they started with.

## Per-skill and per-activity

A skill declares what it wants in frontmatter; it is applied on `skill_view`:

```yaml
metadata:
  hermes:
    reasoning:
      self: high
      children: low
      activities: {research: medium, review: xhigh}
    sampling:
      self: precise
      children: {temperature: 0.2}
      activities: {brainstorm: creative, extraction: {temperature: 0.0, top_k: 1}}
```

Inside such a skill, switch phase by name instead of hard-coding values:

```
set_reasoning_effort(activity="review")
set_sampling(activity="brainstorm")
```

This skill defines `planning`, `research`, `implementation`, `mechanical` and
`review` for reasoning, and `planning`, `extraction`, `implementation` and
`brainstorm` for sampling.

## Verification

`inference_status` reports both settings, the children defaults, the active
skill policy, the backend's real vocabularies and the operator's limits. It
also reports an `effective` value per knob — override, else what the **last
actual request** carried, else the backend default, each labelled with its
source — plus `runtime` (model, api_mode, max output tokens, context window)
and `last_request`, the inference slice of the real call. Use it when you need
to know what you are running with, not what was configured.
`/inference-control status` shows the same from a chat session;
`hermes inference-control detect` re-runs detection from the terminal.

## Pitfalls

- Raising effort does not retroactively improve a reply already produced — set
  it *before* the hard turn.
- `none` disables thinking entirely; a model whose template has no "off"
  switch will not offer it.
- Sampling knobs the backend lacks are reported under `ignored` rather than
  silently dropped — read the tool result.
- Mirostat, when non-zero, overrides `top_k`/`top_p` on llama.cpp.
