#!/usr/bin/env python3
"""Build prompt/tool-policy variants for Math-style PTE experiments."""

from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from edgepte.baselines.formats import (
    render_smart_user_message,
    render_toolrl_system_prompt,
    render_toolrl_user_message,
)
from edgepte.baselines.router import RouterConfig, decide_route
from edgepte.policies.tool_gate import decide_tool_gate, get_user_text
from edgepte.policies.tool_synthesizer import SynthesizedToolCode, synthesize_python_tool_code
from edgepte.runtime.api_adapter import execute_api_query
from edgepte.runtime.file_log_adapter import execute_file_log_query
from edgepte.runtime.table_adapter import execute_table_query


PROMPTS = {
    "tool-forced": (
        "You are a Mathematical Problem Solving Master. Solve the problem accurately "
        "by combining reasoning with Python verification.\n"
        "Policy:\n"
        "1. You MUST call python_tool before giving the final answer.\n"
        "2. The tool call arguments MUST be a JSON object with exactly this shape: "
        "{\"code\": \"...\"}. Do not pass a bare string as arguments.\n"
        "3. The Python code MUST contain the literal substring print( and must use "
        "print(...) for every value you need to observe. "
        "If stdout is empty, fix the code and retry.\n"
        "4. After tool verification, provide the final answer wrapped in \\boxed{answer}."
    ),
    "tool-forced-compact": (
        "You are a compact tool-routing runtime worker.\n"
        "Policy:\n"
        "1. Immediately call python_tool exactly once with {\"code\": \"...\"}.\n"
        "2. The Python code must contain the literal substring print( and print only "
        "the final value needed for the answer.\n"
        "3. After observing stdout, answer with only \\boxed{answer}; no extra reasoning."
    ),
    "tool-forced-template": (
        "placeholder; rendered dynamically with synthesized Python code."
    ),
    "tool-preexec-template": (
        "placeholder; rendered dynamically with pre-executed deterministic tool output."
    ),
    "table-tool": (
        "You are AgentRT's typed table-query worker.\n"
        "Policy:\n"
        "1. The table is attached to the runtime; do not rewrite it into Python.\n"
        "2. Call table_query_tool exactly once with a JSON string under query_json.\n"
        "3. Supported operations include sum, count, weighted_average, group_top, "
        "group_spread, topk_lookup, and restock_cost.\n"
        "4. After observing stdout, answer with only \\boxed{answer}; no extra text."
    ),
    "agentrt-table-adapter": (
        "placeholder; rendered dynamically with pre-executed typed table output."
    ),
    "agentrt-filelog-adapter": (
        "placeholder; rendered dynamically with pre-executed typed file/log output."
    ),
    "agentrt-api-adapter": (
        "placeholder; rendered dynamically with pre-executed typed API output."
    ),
    "tool-optional": (
        "You are a Mathematical Problem Solving Master. Solve the problem accurately.\n"
        "Policy:\n"
        "1. python_tool is available, but use it only when computation, symbolic "
        "manipulation, or verification is likely to improve correctness.\n"
        "2. If you call python_tool, arguments MUST be a JSON object with exactly this "
        "shape: {\"code\": \"...\"}. The code MUST print(...) any value you need to observe.\n"
        "3. If the problem is simple enough, solve directly without tool calls.\n"
        "4. Provide the final answer wrapped in \\boxed{answer}."
    ),
    "tool-optional-resource-prompt": (
        "You are a Mathematical Problem Solving Master running inside a resource-limited "
        "local serving system.\n"
        "Runtime budget advisory:\n"
        "1. GPU and KV-cache resources are shared with other requests.\n"
        "2. Use python_tool only when the expected correctness gain clearly justifies "
        "the extra decode, tool execution, stdout materialization, and next-turn prefill cost.\n"
        "3. At most one tool call is preferred. Keep stdout under 200 characters and "
        "print only the final evidence needed for the answer.\n"
        "4. If the task can be solved directly, do not call tools.\n"
        "5. If you call python_tool, pass exactly {\"code\": \"...\"}, and the code "
        "must include print(...).\n"
        "6. Provide the final answer wrapped in \\boxed{answer}."
    ),
    # --- Strong agent-side baselines (reviewer defense) -------------------
    # These answer "you only compared against unguarded tool exposure". Each
    # models a practice a careful engineer already applies on a stock agent
    # framework, without any runtime control plane.
    "tool-optional-fewshot": (
        "You are a Mathematical Problem Solving Master. Solve the problem accurately.\n"
        "Policy:\n"
        "1. python_tool is available, but use it only when exact computation or "
        "verification is likely to change the answer.\n"
        "2. If you call python_tool, arguments MUST be a JSON object with exactly this "
        "shape: {\"code\": \"...\"}. Every value you need to observe MUST be passed "
        "to print(...); a script that ends in a bare expression returns nothing.\n"
        "3. Provide the final answer wrapped in \\boxed{answer}.\n"
        "\n"
        "Worked examples:\n"
        "\n"
        "Example 1 (no tool needed)\n"
        "Problem: What is 12 + 5?\n"
        "Assistant: The sum is 17. \\boxed{17}\n"
        "\n"
        "Example 2 (tool needed, correct payload)\n"
        "Problem: Compute 7^222 mod 1000.\n"
        "Assistant calls python_tool with {\"code\": \"print(pow(7, 222, 1000))\"}\n"
        "Observation: stdout: 49 / stderr: (empty)\n"
        "Assistant: \\boxed{49}\n"
        "\n"
        "Example 3 (the mistake to avoid)\n"
        "Wrong payload: {\"code\": \"import math\\nmath.sqrt(1444)\"} "
        "-> stdout is empty, the call returns no evidence.\n"
        "Right payload: {\"code\": \"import math\\nprint(math.sqrt(1444))\"}"
    ),
    "tool-forced-fewshot": (
        "You are a Mathematical Problem Solving Master. Solve the problem accurately "
        "by combining reasoning with Python verification.\n"
        "Policy:\n"
        "1. You MUST call python_tool before giving the final answer.\n"
        "2. The tool call arguments MUST be a JSON object with exactly this shape: "
        "{\"code\": \"...\"}. Do not pass a bare string as arguments.\n"
        "3. Every value you need to observe MUST be passed to print(...). A script "
        "that ends in a bare expression or an assignment returns nothing.\n"
        "4. After tool verification, provide the final answer wrapped in \\boxed{answer}.\n"
        "\n"
        "Worked examples:\n"
        "\n"
        "Example 1 (correct payload)\n"
        "Problem: Compute 7^222 mod 1000.\n"
        "Assistant calls python_tool with {\"code\": \"print(pow(7, 222, 1000))\"}\n"
        "Observation: stdout: 49 / stderr: (empty)\n"
        "Assistant: \\boxed{49}\n"
        "\n"
        "Example 2 (the mistake to avoid)\n"
        "Wrong payload: {\"code\": \"import math\\nresult = math.sqrt(1444)\"} "
        "-> stdout is empty, the call returns no evidence.\n"
        "Right payload: {\"code\": \"import math\\nprint(math.sqrt(1444))\"}"
    ),
    # A2/A3 reuse the plain tool-optional instructions on purpose: the baseline
    # under test is the framework's observation handling (AGENTRT_BASELINE_*),
    # not a different prompt. Keeping the prompt identical isolates the
    # mechanism.
    "tool-optional-retry-hint": (
        "You are a Mathematical Problem Solving Master. Solve the problem accurately.\n"
        "Policy:\n"
        "1. python_tool is available, but use it only when computation, symbolic "
        "manipulation, or verification is likely to improve correctness.\n"
        "2. If you call python_tool, arguments MUST be a JSON object with exactly this "
        "shape: {\"code\": \"...\"}. The code MUST print(...) any value you need to observe.\n"
        "3. If an observation reports that the call produced no output, fix the code "
        "and call the tool again.\n"
        "4. Provide the final answer wrapped in \\boxed{answer}."
    ),
    "tool-optional-compact": (
        "You are a Mathematical Problem Solving Master. Solve the problem accurately.\n"
        "Policy:\n"
        "1. python_tool is available, but use it only when computation, symbolic "
        "manipulation, or verification is likely to improve correctness.\n"
        "2. If you call python_tool, arguments MUST be a JSON object with exactly this "
        "shape: {\"code\": \"...\"}. The code MUST print(...) any value you need to observe.\n"
        "3. Long tool output may be shortened by the agent framework before you see it.\n"
        "4. Provide the final answer wrapped in \\boxed{answer}."
    ),
    "no-tool": (
        "You are a Mathematical Problem Solving Master. Solve the problem accurately "
        "using reasoning only.\n"
        "Policy:\n"
        "1. Do not call or request external tools.\n"
        "2. Show concise reasoning when helpful.\n"
        "3. Provide the final answer wrapped in \\boxed{answer}."
    ),
    "strict-json": (
        "You are a Mathematical Problem Solving Master. Solve the problem accurately "
        "with Python verification when useful.\n"
        "Strict tool policy:\n"
        "1. When using python_tool, the function arguments MUST be a valid JSON object "
        "and MUST NOT be a raw string.\n"
        "2. The only allowed argument key is code. Use exactly {\"code\": \"...\"}.\n"
        "3. The code value must be a Python string and must include print(...).\n"
        "4. If a tool call fails, correct the JSON or code format before retrying.\n"
        "5. Provide the final answer wrapped in \\boxed{answer}."
    ),
    "lint-repair": (
        "You are a Mathematical Problem Solving Master. Solve the problem accurately.\n"
        "Policy:\n"
        "1. python_tool is available when computation or verification is useful.\n"
        "2. If you call python_tool, pass exactly {\"code\": \"...\"}.\n"
        "3. The AgentRT runtime may lint and repair tool code before execution, "
        "but you should still write explicit print(...) calls for all observed values.\n"
        "4. Provide the final answer wrapped in \\boxed{answer}."
    ),
    "lint-repair-truncate": (
        "You are a Mathematical Problem Solving Master. Solve the problem accurately.\n"
        "Policy:\n"
        "1. python_tool is available when computation or verification is useful.\n"
        "2. If you call python_tool, pass exactly {\"code\": \"...\"}.\n"
        "3. The AgentRT runtime may lint, repair, and bound tool output before execution, "
        "but you should still write explicit print(...) calls for all observed values.\n"
        "4. Provide the final answer wrapped in \\boxed{answer}."
    ),
    "budget-stop": (
        "You are a Mathematical Problem Solving Master. Solve accurately under a "
        "strict tool budget.\n"
        "Policy:\n"
        "1. python_tool is available, but use it only for high-value computation.\n"
        "2. Avoid repeated verification. If the runtime asks you to stop using tools, "
        "finish directly.\n"
        "3. Provide the final answer wrapped in \\boxed{answer}."
    ),
    "budget-hard-stop": (
        "You are a Mathematical Problem Solving Master. Solve accurately under a "
        "strict tool budget.\n"
        "Policy:\n"
        "1. python_tool is available, but use it only for high-value computation.\n"
        "2. Avoid repeated verification; the runtime may terminate the trajectory "
        "when the budget is exhausted.\n"
        "3. Provide the final answer wrapped in \\boxed{answer}."
    ),
    "budget-soft-fallback": (
        "You are a Mathematical Problem Solving Master. Solve accurately under a "
        "runtime budget.\n"
        "Policy:\n"
        "1. python_tool is available, but use it only for high-value computation.\n"
        "2. If the runtime asks you to stop using tools, gracefully finalize from "
        "the current context without another tool call.\n"
        "3. Provide the final answer wrapped in \\boxed{answer}."
    ),
    "edgepte-gate": (
        "placeholder; edgepte-gate is selected per sample by a heuristic gate."
    ),
    "edgepte-gate-forced": (
        "placeholder; edgepte-gate-forced is selected per sample by a heuristic gate."
    ),
    "edgepte-gate-strict": (
        "placeholder; edgepte-gate-strict is selected per sample by a heuristic gate."
    ),
    "edgepte-learned-gate": (
        "placeholder; edgepte-learned-gate is selected per sample by a learned gate."
    ),
    "edgepte-learned-gate-forced": (
        "placeholder; edgepte-learned-gate-forced is selected per sample by a learned gate."
    ),
    "edgepte-learned-gate-strict": (
        "placeholder; edgepte-learned-gate-strict is selected per sample by a learned gate."
    ),
    "edgepte-learned-runtime": (
        "placeholder; edgepte-learned-runtime is selected per sample by a learned gate."
    ),
    "edgepte-learned-runtime-soft": (
        "placeholder; edgepte-learned-runtime-soft is selected per sample by a learned gate."
    ),
    "edgepte-learned-runtime-soft-truncate": (
        "placeholder; edgepte-learned-runtime-soft-truncate is selected per sample by a learned gate."
    ),
    "edgepte-learned-runtime-soft-truncate-qwen36-finalizer": (
        "placeholder; Qwen3.6-specific preexec finalizer calibration."
    ),
    "edgepte-learned-runtime-soft-truncate-qwen36-math-fallback": (
        "placeholder; Qwen3.6-specific selective Math fallback calibration."
    ),
    "edgepte-learned-runtime-soft-truncate-qwen36-direct": (
        "placeholder; Qwen3.6-specific direct runtime answer calibration."
    ),
    "edgepte-learned-runtime-soft-truncate-qwen36-accuracy-first": (
        "placeholder; Qwen3.6-specific accuracy-first calibration."
    ),
    "edgepte-runtime": (
        "placeholder; edgepte-runtime is selected per sample by a heuristic gate."
    ),
    "edgepte-runtime-soft": (
        "placeholder; edgepte-runtime-soft is selected per sample by a heuristic gate."
    ),
    "edgepte-runtime-soft-truncate": (
        "placeholder; edgepte-runtime-soft-truncate is selected per sample by a heuristic gate."
    ),
}


TOOL_EXTRA_INFO = {
    "tools_kwargs": {"python_tool": {"create_kwargs": {"identity": {}}}},
    "need_tools_kwargs": True,
}

TABLE_TOOL_EXTRA_INFO = {
    "tools_kwargs": {"table_query_tool": {"create_kwargs": {"identity": {}}}},
    "need_tools_kwargs": True,
}

# A5 is dispatched at build time; PROMPTS needs the key so --variants accepts it.
PROMPTS["llm-router"] = PROMPTS["tool-optional"]
ROUTER_CONFIG = RouterConfig.from_env(os.environ)

# ---------------------------------------------------------------------------
# Published baselines (implemented in edgepte/baselines/*). Each one is a
# prompt here plus, where needed, an environment switch set by
# scripts/run_policy_variants_5090.sh; none of them touches the AgentRT
# control plane.
# ---------------------------------------------------------------------------
# ReAct (Yao et al., ICLR 2023): interleaved reasoning with optional tool use.
PROMPTS["react"] = PROMPTS["tool-optional"]
# Self-Debugging (Chen et al., ICLR 2024): execution feedback turns; env in runner.
PROMPTS["self-debug"] = PROMPTS["tool-optional-fewshot"]
# PruneTIR (Zhang et al., 2026): inference-time pruning/resampling/suspension; env in runner.
PROMPTS["prunetir"] = PROMPTS["tool-optional"]
# FLARE / DRAGIN (Jiang et al., EMNLP 2023; Su et al., ACL 2024): confidence-gated tools.
PROMPTS["confidence-gate"] = PROMPTS["tool-optional"]
# strict-json with vLLM schema-constrained tool arguments (tool_choice=required).
PROMPTS["strict-json-guided"] = PROMPTS["strict-json"]
# Same-model routing: one yes/no decode by the main model (When2Tool's
# reason-then-act family), dispatched through the router with the main endpoint.
PROMPTS["self-route"] = PROMPTS["tool-optional"]
# Chain-of-Table (Wang et al., ICLR 2024): the model plans atomic typed table
# operations, the runtime executes them. Same executor as agentrt-table-adapter;
# the difference is who constructs the plan.
PROMPTS["chain-of-table"] = (
    "You are a data analysis assistant answering a question about the table "
    "attached to this task.\n"
    "Plan the answer as a chain of atomic typed table operations and execute "
    "them with table_plan. For each call choose the operation (sum, count, "
    "weighted_average, group_top, group_spread, topk_lookup, restock_cost), the "
    "row filters, and the metric or grouping columns from the table's columns. "
    "Derived metrics revenue, available and restock_cost are supported.\n"
    "Do not write Python. Call table_plan with the single operation that "
    "answers the question; chain another call only if a further operation on "
    "the result is required. Then give the final answer wrapped in \\boxed{}."
)
# ToolRL (Qian et al., NeurIPS 2025) and SMARTAgent (Qian et al., ACL 2025
# Findings) use their own dialogue formats; rendered per item in build_item.
PROMPTS["toolrl"] = ""
PROMPTS["smart"] = ""

# R1 (2026-12) bug fix: the few-shot worked example used to show pow(7, 222, 1000) -> 249;
# the true value is 49. Guard so the example can never drift from Python again.
assert pow(7, 222, 1000) == 49
assert PROMPTS["tool-optional-fewshot"].count("stdout: 49 /") == 1
assert PROMPTS["tool-forced-fewshot"].count("stdout: 49 /") == 1
assert PROMPTS["self-debug"] is PROMPTS["tool-optional-fewshot"]

# R1 matched-instruction control: one neutral system prompt, used with and without the
# python_tool schema attached. The two built datasets differ only in the tool attachment
# (extra_info tools_kwargs / need_tools_kwargs), so any accuracy gap is exposure alone.
NEUTRAL_PROMPT = (
    "You are a Mathematical Problem Solving Master. Solve the problem accurately.\n"
    "Provide the final answer wrapped in \\boxed{answer}."
)
PROMPTS["neutral-no-tool"] = NEUTRAL_PROMPT
PROMPTS["neutral-tool"] = NEUTRAL_PROMPT
NO_TOOL_EFFECTIVE = {"no-tool", "neutral-no-tool"}

# R1 parser-in-front-of-a-baseline control (AGENTRT_PARSER_FRONT=1, default off).
# For these non-gated baselines the frozen parser runs first, exactly as AgentRT's direct
# route does; a request it can construct and execute becomes a runtime-answered item with
# the fields that route writes, every other request is built exactly as the plain baseline.
PARSER_FRONT_VARIANTS = {
    "no-tool", "tool-forced", "tool-optional", "tool-optional-fewshot", "react",
    "self-debug", "prunetir", "confidence-gate", "strict-json", "strict-json-guided",
    "neutral-no-tool", "neutral-tool",
}
PARSER_FRONT_REFERENCE_VARIANT = "edgepte-learned-runtime-soft-truncate"

TABLE_PLAN_EXTRA_INFO = {
    "tools_kwargs": {"table_plan": {"create_kwargs": {"identity": {}}}},
    "need_tools_kwargs": True,
}


def _python_tool_schema() -> dict[str, Any]:
    import yaml

    cfg = yaml.safe_load((ROOT / "configs" / "python_tool_config.yaml").read_text(encoding="utf-8"))
    return cfg["tools"][0]["tool_schema"]


def _self_route_config() -> RouterConfig:
    """Route with the main model itself instead of an auxiliary small model."""
    base = ROUTER_CONFIG
    return RouterConfig(
        base_url=os.environ.get("OPENAI_BASE_URL", base.base_url),
        model=os.environ.get("OPENAI_MODEL", base.model),
        max_tokens=base.max_tokens,
        temperature=base.temperature,
        timeout_s=base.timeout_s,
        default_route=base.default_route,
    )

GATED_VARIANTS = {
    "edgepte-gate",
    "edgepte-gate-forced",
    "edgepte-gate-strict",
    "edgepte-runtime",
    "edgepte-learned-gate",
    "edgepte-learned-gate-forced",
    "edgepte-learned-gate-strict",
    "edgepte-learned-runtime",
    "edgepte-learned-runtime-soft",
    "edgepte-learned-runtime-soft-truncate",
    "edgepte-learned-runtime-soft-truncate-qwen36-finalizer",
    "edgepte-learned-runtime-soft-truncate-qwen36-math-fallback",
    "edgepte-learned-runtime-soft-truncate-qwen36-direct",
    "edgepte-learned-runtime-soft-truncate-qwen36-accuracy-first",
    "edgepte-runtime-soft",
    "edgepte-runtime-soft-truncate",
}
LEARNED_GATED_VARIANTS = {
    "edgepte-learned-gate",
    "edgepte-learned-gate-forced",
    "edgepte-learned-gate-strict",
    "edgepte-learned-runtime",
    "edgepte-learned-runtime-soft",
    "edgepte-learned-runtime-soft-truncate",
    "edgepte-learned-runtime-soft-truncate-qwen36-finalizer",
    "edgepte-learned-runtime-soft-truncate-qwen36-math-fallback",
    "edgepte-learned-runtime-soft-truncate-qwen36-direct",
    "edgepte-learned-runtime-soft-truncate-qwen36-accuracy-first",
}


def render_template_prompt(synth: SynthesizedToolCode) -> str:
    """Render an exact tool payload prompt for the deterministic route tier."""
    args = json.dumps({"code": synth.code}, ensure_ascii=False)
    return (
        "You are AgentRT's deterministic exact-computation worker.\n"
        "Policy:\n"
        "1. The runtime has synthesized the Python payload for this exact computation.\n"
        "2. Immediately call python_tool exactly once with this exact JSON arguments object:\n"
        f"{args}\n"
        "3. Do not modify the code. It already contains print( and prints only the final value.\n"
        "4. After observing stdout, answer with only \\boxed{stdout_value}; no extra reasoning."
    )


def execute_synthesized_code(synth: SynthesizedToolCode, timeout_s: float = 5.0) -> tuple[str | None, str | None]:
    """Execute trusted runtime-synthesized code and return stdout/stderr.

    This is only used for code generated by AgentRT's deterministic template
    parser, not arbitrary model output. It models a runtime sidecar that can
    execute exact computations before paying the LLM tool-call decode cost.
    """
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(synth.code)
        path = f.name
    try:
        completed = subprocess.run(
            [sys.executable, path],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        stdout = (completed.stdout or "").strip()
        stderr = (completed.stderr or "").strip()
        if completed.returncode != 0 or not stdout:
            return None, stderr or f"returncode={completed.returncode}"
        return stdout, stderr
    except Exception as exc:
        return None, str(exc)
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


def _boxed_stdout(stdout: str) -> str:
    value = stdout.strip()
    return value if value.startswith("\\boxed{") else f"\\boxed{{{value}}}"


def render_preexec_prompt(synth: SynthesizedToolCode, stdout: str, *, style: str = "copy") -> str:
    """Render a finalization prompt for pre-executed deterministic tool output."""
    boxed = _boxed_stdout(stdout)
    if style == "qwen36_minimal":
        return f"Return exactly: {boxed}"
    return (
        "You are AgentRT's exact-answer copier.\n"
        "The runtime has already executed a verified Python payload for this problem, "
        "and the runtime output below is authoritative.\n"
        f"Synthesized tool kind: {synth.kind}\n"
        f"Tool stdout:\n{stdout}\n"
        f"Required final answer line:\n{boxed}\n"
        "Do not call external tools. Do not recompute the original problem. "
        "Return exactly the required final answer line and nothing else."
    )


def render_table_adapter_prompt(operation: str, stdout: str) -> str:
    """Render a finalization prompt for typed table-adapter output."""
    boxed = f"\\boxed{{{stdout}}}"
    return (
        "You are AgentRT's typed-table answer copier.\n"
        "The runtime has already executed a bounded typed table query in a sidecar, "
        "and the output below is authoritative.\n"
        f"Table operation: {operation}\n"
        f"Table adapter stdout:\n{stdout}\n"
        f"Required final answer line:\n{boxed}\n"
        "Do not call external tools. Do not recompute the table. "
        "Return exactly the required final answer line and nothing else."
    )


def render_filelog_adapter_prompt(operation: str, stdout: str) -> str:
    """Render a finalization prompt for typed file/log sidecar output."""
    required = stdout if stdout.strip().startswith("\\boxed{") else f"\\boxed{{{stdout}}}"
    return (
        "You are AgentRT's typed-file/log answer copier.\n"
        "The runtime has already executed a bounded typed file/log/code sidecar, "
        "and the output below is authoritative.\n"
        f"File/log operation: {operation}\n"
        f"Sidecar stdout:\n{stdout}\n"
        f"Required final answer line:\n{required}\n"
        "Do not call external tools. Do not reparse the artifact. "
        "Return exactly the required final answer line and nothing else."
    )


def render_api_adapter_prompt(operation: str, stdout: str) -> str:
    """Render a finalization prompt for typed API sidecar output."""
    required = stdout if stdout.strip().startswith("\\boxed{") else f"\\boxed{{{stdout}}}"
    return (
        "You are AgentRT's typed-API answer copier.\n"
        "The runtime has already executed a bounded typed API/registry sidecar, "
        "and the output below is authoritative.\n"
        f"API operation: {operation}\n"
        f"Sidecar stdout:\n{stdout}\n"
        f"Required final answer line:\n{required}\n"
        "Do not call external tools. Do not reparse the JSON registry. "
        "Return exactly the required final answer line and nothing else."
    )


def _table_adapter_payload(item: dict[str, Any]) -> dict[str, Any] | None:
    extra = item.get("extra_info") or {}
    payload = extra.get("table_adapter")
    return payload if isinstance(payload, dict) else None


def _api_adapter_payload(item: dict[str, Any]) -> dict[str, Any] | None:
    extra = item.get("extra_info") or {}
    payload = extra.get("api_adapter")
    return payload if isinstance(payload, dict) else None


def _set_table_tool_identity(out: dict[str, Any], tool_name: str = "table_query_tool") -> None:
    payload = _table_adapter_payload(out)
    extra_info = copy.deepcopy(out.get("extra_info", {}))
    table_extra = copy.deepcopy(TABLE_PLAN_EXTRA_INFO if tool_name == "table_plan" else TABLE_TOOL_EXTRA_INFO)
    if payload:
        table_extra["tools_kwargs"][tool_name]["create_kwargs"]["identity"] = payload.get("identity") or {}
    extra_info.update(table_extra)
    out["extra_info"] = extra_info


def _is_enabled(value: str | None, default: str = "1") -> bool:
    return (value if value is not None else default).lower() in {"1", "true", "yes", "on"}


def choose_route_policy(
    *,
    variant: str,
    item: dict[str, Any],
    features: dict[str, Any],
    synth: SynthesizedToolCode | None,
) -> tuple[str, str]:
    """Choose the policy tier for gated AgentRT variants.

    Route labels:
      - disabled: no tool schema is exposed.
      - template: runtime-generated exact Python payload.
      - compact: one-shot compact tool worker.
      - standard: richer tool-forced prompt for harder exact computations.
      - optional/strict: model-driven tool use.
    """
    if variant in {"edgepte-gate-forced", "edgepte-learned-gate-forced"}:
        return "tool-forced", "forced_baseline"
    if variant in {"edgepte-gate-strict", "edgepte-learned-gate-strict"}:
        return "strict-json", "strict_baseline"

    data_source = str(item.get("data_source") or "")
    exact_score = int(features.get("exact_tool_score") or 0)
    exact_hits = set(features.get("exact_tool_hits") or [])
    learned_enable = bool(features.get("learned_enable_tool"))
    route_mode = os.getenv("AGENTRT_FORCE_TOOL_ROUTE_MODE", "tiered").lower()
    template_enabled = _is_enabled(os.getenv("AGENTRT_TEMPLATE_SYNTH"), "1")
    preexec_enabled = _is_enabled(os.getenv("AGENTRT_TEMPLATE_PREEXEC"), "0")
    qwen36_math_fallback = (
        "qwen36-math-fallback" in variant
        or "qwen36-accuracy-first" in variant
        or _is_enabled(os.getenv("AGENTRT_QWEN36_MATH_FALLBACK"), "0")
    )
    qwen36_accuracy_first = "qwen36-accuracy-first" in variant

    if data_source == "math500" and qwen36_math_fallback:
        if qwen36_accuracy_first or learned_enable or exact_score >= 1:
            return "tool-optional-resource-prompt", "qwen36_resource_prompt_math_fallback"
        return "no-tool", "qwen36_disabled_math_low_signal"

    if route_mode == "compact":
        if bool(features.get("force_tool")):
            return "tool-forced-compact", "compact"
    elif route_mode == "standard":
        if bool(features.get("force_tool")):
            return "tool-forced", "standard"
    elif route_mode == "preexec":
        if preexec_enabled and synth and data_source == "synthetic_python_heavy":
            return "tool-preexec-template", f"preexec:{synth.kind}"
        if template_enabled and synth:
            return "tool-forced-template", f"template:{synth.kind}"
        if bool(features.get("force_tool")):
            return "tool-forced", "standard_fallback"
    elif route_mode == "template":
        if template_enabled and synth:
            return "tool-forced-template", f"template:{synth.kind}"
        if bool(features.get("force_tool")):
            return "tool-forced", "standard_fallback"
    else:
        # Tiered routing is the AgentRT optimization path:
        # exact parsable stress cases bypass LLM payload invention; ambiguous
        # Math500 cases avoid forced tools unless the signal is strong.
        # The synthesis routes are gated on the parser firing, not on the workload's
        # data_source label: a deployed runtime sees the request, not the dataset it came
        # from. The parser is what makes this safe -- across the three draws it fires on
        # 180/180 synthetic requests, 0/420 Math500 requests here, and 0/500 on the full
        # Math500 set -- so removing the label test leaves every routing decision on the
        # measured workloads unchanged (scripts/verify_route_gating.py checks this).
        if preexec_enabled and synth:
            return "tool-preexec-template", f"preexec:{synth.kind}"
        if template_enabled and synth:
            return "tool-forced-template", f"template:{synth.kind}"
        # A block of synthetic-only tiers used to sit here, selected by the workload's
        # data_source label. With the template route enabled every synthetic request is
        # captured above and never reached it, so on the reported runs it was dead for
        # synthetic requests; its only live effect was to stop Math500 requests from
        # taking those tiers. Deleting it removes the label from the path entirely and
        # leaves one text-derived condition for every request, which is what the ablation
        # with the template route disabled has to fall through to. Verified decision-for-
        # decision against the previous behaviour on all 1,100 requests.
        if exact_score >= 3 or (exact_score >= 2 and "modular_arithmetic" in exact_hits):
            return "tool-forced", "standard_high_confidence"
        if learned_enable:
            return "tool-optional", "optional_learned"
        return "no-tool", "disabled_math_low_confidence"

    if learned_enable or features.get("enable_tool"):
        return "tool-optional", "optional"
    return "no-tool", "disabled"


def _parser_front_item(out: dict[str, Any], variant: str) -> dict[str, Any] | None:
    """AGENTRT_PARSER_FRONT=1: the frozen parser in front of a plain baseline.

    Mirrors the AgentRT direct route of the GATED_VARIANTS branch (tiered route mode,
    AGENTRT_TEMPLATE_PREEXEC=1, AGENTRT_PREEXEC_DIRECT_ANSWER=1): a parsed request always
    takes the preexec tier there, so the item is runtime-answered iff the parser constructs
    a payload and the sandbox returns stdout. Returns None otherwise, and the caller builds
    the plain baseline item from the untouched ``out``.
    """
    route_mode = os.getenv("AGENTRT_FORCE_TOOL_ROUTE_MODE", "tiered").lower()
    assert route_mode == "tiered", f"parser front assumes tiered routing, got {route_mode}"
    assert _is_enabled(os.getenv("AGENTRT_ADAPTIVE_FORCE_TOOL"), "1"), "parser front needs AGENTRT_ADAPTIVE_FORCE_TOOL on"
    user_text = get_user_text(out)
    synth = synthesize_python_tool_code(user_text)
    if synth is None:
        return None
    preexec_stdout, preexec_error = execute_synthesized_code(synth)
    if not preexec_stdout:
        return None
    gate_model = (
        os.getenv("EDGEPTE_LEARNED_GATE_MODEL")
        or os.getenv("EDGEPTE_GATE_MODEL")
        or "configs/edgepte_tool_gate_math500_n200.json"
    )
    features = decide_tool_gate(
        user_text,
        model_path=gate_model,
        threshold=int(os.getenv("EDGEPTE_RULE_GATE_THRESHOLD", "3")),
    )
    if not features.get("enable_tool"):
        features["enable_tool"] = True
        features["gate_override"] = "parser"
    extra_info = copy.deepcopy(out.get("extra_info", {}))
    extra_info.pop("tools_kwargs", None)
    extra_info["need_tools_kwargs"] = False
    out["extra_info"] = extra_info
    out["policy_variant"] = variant
    out["gate_decision"] = "tool-preexec-template"
    out["agentrt_route_tier"] = f"preexec:{synth.kind}:direct_answer"
    out["agentrt_synth_kind"] = synth.kind
    out["agentrt_preexec_stdout"] = preexec_stdout
    out["agentrt_preexec_error"] = preexec_error or ""
    out["agentrt_direct_final_answer"] = _boxed_stdout(preexec_stdout)
    out["agentrt_direct_final_answer_source"] = "preexec_exact_compute"
    out["gate_features"] = features
    out["agentrt_parser_front"] = True
    return out


def build_item(item: dict[str, Any], variant: str) -> dict[str, Any]:
    out = copy.deepcopy(item)
    messages = out.get("messages") or out.get("prompt")
    if not messages:
        raise ValueError("Dataset item must contain messages or prompt")

    if _is_enabled(os.getenv("AGENTRT_PARSER_FRONT"), "0"):
        if variant not in PARSER_FRONT_VARIANTS:
            raise ValueError(f"AGENTRT_PARSER_FRONT=1 is defined only for {sorted(PARSER_FRONT_VARIANTS)}, not {variant}")
        fronted = _parser_front_item(copy.deepcopy(out), variant)
        if fronted is not None:
            return fronted

    if variant == "agentrt-table-adapter":
        payload = _table_adapter_payload(out)
        if not payload:
            raise ValueError("agentrt-table-adapter requires extra_info.table_adapter")
        result = execute_table_query(payload.get("identity") or {}, payload.get("query") or {})
        prompt = (
            render_table_adapter_prompt(result.operation, result.stdout)
            if result.ok
            else (
                "You are a data analysis assistant. The typed table adapter failed "
                f"before model inference with error: {result.error}. "
                "Do not call tools. Give the best final answer in \\boxed{}."
            )
        )
        if messages[0].get("role") == "system":
            messages[0]["content"] = prompt
        else:
            messages.insert(0, {"role": "system", "content": prompt})
        extra_info = copy.deepcopy(out.get("extra_info", {}))
        extra_info.pop("tools_kwargs", None)
        extra_info["need_tools_kwargs"] = False
        out["extra_info"] = extra_info
        out["policy_variant"] = variant
        out["gate_decision"] = "table-adapter-preexec" if result.ok else "table-adapter-fallback"
        out["agentrt_route_tier"] = f"table_adapter:{result.operation or 'unknown'}"
        out["agentrt_table_adapter_stdout"] = result.stdout
        out["agentrt_table_adapter_error"] = result.error
        out["agentrt_table_adapter_ok"] = result.ok
        out["agentrt_table_adapter_latency_s"] = result.latency_s
        out["agentrt_table_adapter_malformed_query"] = result.malformed_query
        out["agentrt_table_adapter_operation"] = result.operation
        out["agentrt_table_adapter_rows_scanned"] = result.rows_scanned
        return out

    if variant == "agentrt-filelog-adapter":
        # The category is inferred from the question text alone. The workload also carries
        # a category label, and passing it as a fallback made the measured result depend on
        # evaluation metadata a deployed runtime would not have. infer_category covers
        # 100/100 requests here, so the fallback was already dead; passing "" makes that a
        # property of the code rather than of the workload.
        result = execute_file_log_query("", get_user_text(out))
        prompt = (
            render_filelog_adapter_prompt(result.operation, result.stdout)
            if result.ok
            else (
                "You are a systems data-analysis assistant. The typed file/log "
                f"sidecar failed before model inference with error: {result.error}. "
                "Do not call tools. Give the best final answer in \\boxed{}."
            )
        )
        if messages[0].get("role") == "system":
            messages[0]["content"] = prompt
        else:
            messages.insert(0, {"role": "system", "content": prompt})
        extra_info = copy.deepcopy(out.get("extra_info", {}))
        extra_info.pop("tools_kwargs", None)
        extra_info["need_tools_kwargs"] = False
        out["extra_info"] = extra_info
        out["policy_variant"] = variant
        out["gate_decision"] = "filelog-adapter-preexec" if result.ok else "filelog-adapter-fallback"
        out["agentrt_route_tier"] = f"filelog_adapter:{result.operation or 'unknown'}"
        out["agentrt_filelog_adapter_stdout"] = result.stdout
        out["agentrt_filelog_adapter_error"] = result.error
        out["agentrt_filelog_adapter_ok"] = result.ok
        out["agentrt_filelog_adapter_latency_s"] = result.latency_s
        out["agentrt_filelog_adapter_operation"] = result.operation
        out["agentrt_filelog_adapter_rows_scanned"] = result.rows_scanned
        return out

    if variant == "agentrt-api-adapter":
        payload = _api_adapter_payload(out)
        if not payload:
            raise ValueError("agentrt-api-adapter requires extra_info.api_adapter")
        result = execute_api_query(payload.get("identity") or {}, payload.get("query") or {})
        prompt = (
            render_api_adapter_prompt(result.operation, result.stdout)
            if result.ok
            else (
                "You are an SRE data-analysis assistant. The typed API sidecar "
                f"failed before model inference with error: {result.error}. "
                "Do not call tools. Give the best final answer in \\boxed{}."
            )
        )
        if messages[0].get("role") == "system":
            messages[0]["content"] = prompt
        else:
            messages.insert(0, {"role": "system", "content": prompt})
        extra_info = copy.deepcopy(out.get("extra_info", {}))
        extra_info.pop("tools_kwargs", None)
        extra_info["need_tools_kwargs"] = False
        out["extra_info"] = extra_info
        out["policy_variant"] = variant
        out["gate_decision"] = "api-adapter-preexec" if result.ok else "api-adapter-fallback"
        out["agentrt_route_tier"] = f"api_adapter:{result.operation or 'unknown'}"
        out["agentrt_api_adapter_stdout"] = result.stdout
        out["agentrt_api_adapter_error"] = result.error
        out["agentrt_api_adapter_ok"] = result.ok
        out["agentrt_api_adapter_latency_s"] = result.latency_s
        out["agentrt_api_adapter_operation"] = result.operation
        out["agentrt_api_adapter_rows_scanned"] = result.rows_scanned
        return out

    if variant == "table-tool":
        if messages[0].get("role") == "system":
            messages[0]["content"] = PROMPTS[variant]
        else:
            messages.insert(0, {"role": "system", "content": PROMPTS[variant]})
        _set_table_tool_identity(out)
        payload = _table_adapter_payload(out) or {}
        out["policy_variant"] = variant
        out["gate_decision"] = "table-query-tool"
        out["agentrt_route_tier"] = "typed_table_tool"
        out["agentrt_table_adapter_operation"] = (payload.get("query") or {}).get("operation", "")
        return out

    if variant in GATED_VARIANTS:
        user_text = get_user_text(out)
        gate_model = None
        if variant in LEARNED_GATED_VARIANTS:
            gate_model = (
                os.getenv("EDGEPTE_LEARNED_GATE_MODEL")
                or os.getenv("EDGEPTE_GATE_MODEL")
                or "configs/edgepte_tool_gate_math500_n200.json"
            )
        features = decide_tool_gate(
            user_text,
            model_path=gate_model,
            threshold=int(os.getenv("EDGEPTE_RULE_GATE_THRESHOLD", "3")),
        )
        adaptive_force = os.getenv("AGENTRT_ADAPTIVE_FORCE_TOOL", "1").lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        synth = synthesize_python_tool_code(user_text) if adaptive_force else None
        # A successful parse is the strongest exact-computation evidence the runtime has:
        # it is the deterministic override of the design section, so the learned gate can
        # lower the exposure rate but cannot suppress a payload the runtime can construct.
        # On the measured workloads the parser fires on every synthetic request, all of
        # which the gate already admitted, and on no Math500 request, so this changes no
        # recorded decision (scripts/verify_route_gating.py --compare-parser).
        if synth is not None and not features.get("enable_tool"):
            features["enable_tool"] = True
            features["gate_override"] = "parser"

        qwen36_force_route = (
            "qwen36-math-fallback" in variant
            or "qwen36-accuracy-first" in variant
            or ("qwen36-direct" in variant and str(out.get("data_source") or "") == "synthetic_python_heavy")
        )
        if not features["enable_tool"] and not qwen36_force_route:
            selected_policy = "no-tool"
        else:
            selected_policy, route_tier = choose_route_policy(
                variant=variant,
                item=out,
                features=features,
                synth=synth,
            )
            if selected_policy == "no-tool":
                features["enable_tool"] = False
        preexec_stdout = None
        preexec_error = None
        if selected_policy == "tool-preexec-template" and synth:
            preexec_stdout, preexec_error = execute_synthesized_code(synth)
            if not preexec_stdout:
                selected_policy = "tool-forced-template"
                route_tier = f"template_fallback_after_preexec_error:{synth.kind}"
        route_tier = locals().get("route_tier", "disabled")
        preexec_finalizer_style = os.getenv("AGENTRT_PREEXEC_FINALIZER_STYLE", "copy")
        if "qwen36-finalizer" in variant or "qwen36-math-fallback" in variant:
            preexec_finalizer_style = "qwen36_minimal"
        direct_preexec_answer = (
            _is_enabled(os.getenv("AGENTRT_PREEXEC_DIRECT_ANSWER"), "0")
            or "qwen36-direct" in variant
            or "qwen36-accuracy-first" in variant
        )
        if selected_policy == "tool-preexec-template" and synth and preexec_stdout and direct_preexec_answer:
            direct_answer = _boxed_stdout(preexec_stdout)
            extra_info = copy.deepcopy(out.get("extra_info", {}))
            extra_info.pop("tools_kwargs", None)
            extra_info["need_tools_kwargs"] = False
            out["extra_info"] = extra_info
            out["policy_variant"] = variant
            out["gate_decision"] = selected_policy
            out["agentrt_route_tier"] = f"{route_tier}:direct_answer"
            out["agentrt_synth_kind"] = synth.kind
            out["agentrt_preexec_stdout"] = preexec_stdout
            out["agentrt_preexec_error"] = preexec_error or ""
            out["agentrt_direct_final_answer"] = direct_answer
            out["agentrt_direct_final_answer_source"] = "preexec_exact_compute"
            out["gate_features"] = features
            return out

        if messages[0].get("role") == "system":
            messages[0]["content"] = (
                render_preexec_prompt(synth, preexec_stdout, style=preexec_finalizer_style)
                if selected_policy == "tool-preexec-template" and synth and preexec_stdout
                else
                render_template_prompt(synth)
                if selected_policy == "tool-forced-template" and synth
                else PROMPTS[selected_policy]
            )
        else:
            messages.insert(
                0,
                {
                    "role": "system",
                    "content": (
                        render_preexec_prompt(synth, preexec_stdout, style=preexec_finalizer_style)
                        if selected_policy == "tool-preexec-template" and synth and preexec_stdout
                        else
                        render_template_prompt(synth)
                        if selected_policy == "tool-forced-template" and synth
                        else PROMPTS[selected_policy]
                    ),
                },
            )
        expose_selected_tool = selected_policy not in {"no-tool", "tool-preexec-template"}
        if expose_selected_tool:
            extra_info = copy.deepcopy(out.get("extra_info", {}))
            extra_info.update(copy.deepcopy(TOOL_EXTRA_INFO))
        else:
            extra_info = copy.deepcopy(out.get("extra_info", {}))
            extra_info.pop("tools_kwargs", None)
            extra_info["need_tools_kwargs"] = False
        out["extra_info"] = extra_info
        out["policy_variant"] = variant
        out["gate_decision"] = selected_policy
        out["agentrt_route_tier"] = route_tier
        out["agentrt_synth_kind"] = synth.kind if synth else ""
        out["agentrt_preexec_stdout"] = preexec_stdout or ""
        out["agentrt_preexec_error"] = preexec_error or ""
        out["gate_features"] = features
        return out

    if variant == "chain-of-table":
        if messages[0].get("role") == "system":
            messages[0]["content"] = PROMPTS[variant]
        else:
            messages.insert(0, {"role": "system", "content": PROMPTS[variant]})
        _set_table_tool_identity(out, tool_name="table_plan")
        payload = _table_adapter_payload(out) or {}
        out["policy_variant"] = variant
        out["gate_decision"] = "chain-of-table-plan"
        out["agentrt_route_tier"] = "model_planned_typed"
        out["agentrt_table_adapter_operation"] = (payload.get("query") or {}).get("operation", "")
        return out

    if variant == "toolrl":
        user_text = get_user_text(out)
        system_prompt = render_toolrl_system_prompt(
            [_python_tool_schema()],
            task_hint="For math and data questions, wrap the final answer in \\boxed{} inside <response>.",
        )
        out["messages"] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": render_toolrl_user_message(user_text)},
        ]
        out.pop("prompt", None)
        extra_info = copy.deepcopy(out.get("extra_info", {}))
        extra_info.update(copy.deepcopy(TOOL_EXTRA_INFO))
        out["extra_info"] = extra_info
        out["policy_variant"] = variant
        out["baseline_output_format"] = "toolrl"
        return out

    if variant == "smart":
        task = get_user_text(out)
        out["messages"] = [{"role": "user", "content": render_smart_user_message(task)}]
        out.pop("prompt", None)
        extra_info = copy.deepcopy(out.get("extra_info", {}))
        extra_info.update(copy.deepcopy(TOOL_EXTRA_INFO))
        out["extra_info"] = extra_info
        out["policy_variant"] = variant
        out["baseline_output_format"] = "smart"
        out["baseline_smart_task"] = task
        return out

    if variant == "llm-router":
        # A5: an auxiliary small model picks the route before the main model
        # runs. Materialised here, like AgentRT's own pre-flight route, so both
        # are compared on equal footing and the router's decode cost is logged.
        decision = decide_route(get_user_text(out), ROUTER_CONFIG)
        effective = decision.route
        out["router_decision"] = decision.to_record()
    elif variant == "self-route":
        # Same mechanism as A5 but the main model routes itself, so the extra
        # decode the paper attributes to self-routing is measured, not asserted.
        decision = decide_route(get_user_text(out), _self_route_config())
        effective = decision.route
        out["router_decision"] = decision.to_record()
    elif variant == "confidence-gate":
        # Tool-enabled prompt for the fallback trajectory; the evaluator runs
        # the tentative direct pass with the no-tool prompt stored here.
        effective = "tool-optional"
        out["baseline_direct_system_prompt"] = PROMPTS["no-tool"]
    elif variant in {"react", "self-debug", "prunetir", "strict-json-guided"}:
        effective = variant
    else:
        effective = variant

    if messages[0].get("role") == "system":
        messages[0]["content"] = PROMPTS[effective]
    else:
        messages.insert(0, {"role": "system", "content": PROMPTS[effective]})

    if effective in NO_TOOL_EFFECTIVE:
        extra_info = copy.deepcopy(out.get("extra_info", {}))
        extra_info.pop("tools_kwargs", None)
        extra_info["need_tools_kwargs"] = False
        out["extra_info"] = extra_info
    else:
        extra_info = copy.deepcopy(out.get("extra_info", {}))
        extra_info.update(copy.deepcopy(TOOL_EXTRA_INFO))
        out["extra_info"] = extra_info

    out["policy_variant"] = variant
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("data/policy_variants"))
    parser.add_argument("--sample-n", type=int, default=50)
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["tool-forced", "tool-optional", "no-tool", "strict-json"],
        choices=sorted(PROMPTS),
    )
    args = parser.parse_args()

    data = json.loads(args.dataset.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("Dataset root must be a list")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = args.dataset.stem
    selected = data[: args.sample_n]

    for variant in args.variants:
        output = [build_item(item, variant) for item in selected]
        path = args.output_dir / f"{stem}_{variant}_n{len(output)}.json"
        path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"{variant}\t{len(output)}\t{path}")


if __name__ == "__main__":
    main()
