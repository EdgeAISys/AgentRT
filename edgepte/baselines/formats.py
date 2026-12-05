"""Prompt/output formats of published tool-use checkpoints used as baselines.

Two trained baselines expect their own dialogue formats rather than the
OpenAI tools API that the rest of the evaluator uses:

* **ToolRL** (Qian et al., NeurIPS 2025; checkpoint
  ``emrecanacikgoz/Qwen2.5-7B-Instruct-ToolRL-grpo-cold``). Tools are listed
  in the system prompt; the model emits ``<think>`` + ``<tool_call>`` (JSON
  with ``name``/``parameters``) and/or ``<response>``; observations go back as
  ``<obs>`` inside a user turn. Reproduced from the repository's BFCL handler
  (``benchmarks/BFCL/rlla_qwen.py``).
* **SMARTAgent** (Qian et al., ACL 2025 Findings; checkpoints
  ``emrecanacikgoz/SMARTAgent-*``). A single user message carries the
  instruction, ``### Task`` and ``### Reasoning Steps``; the model appends
  ``- Step N: name (tool: Code)`` steps with a fenced Python block and ends
  with ``### Final Response``. Code output is written back as ``- Output:``
  and the same user message is rewritten. Reproduced from
  ``inference/inference_smart.py`` and ``data_inference/domain_math_smart.json``.

Everything here is pure string handling so it can be unit-tested without a
model; the evaluator wires it into the loop when
``AGENTRT_BASELINE_OUTPUT_FORMAT`` is ``toolrl`` or ``smart``.
"""

from __future__ import annotations

import json
import re
import uuid
from typing import Any

# ---------------------------------------------------------------------------
# ToolRL
# ---------------------------------------------------------------------------

TOOLRL_SYSTEM_PROMPT = """You are a helpful multi-turn dialogue assistant capable of leveraging tool calls to solve user tasks and provide structured chat responses.

**Available Tools**
In your response, you can use the following tools:
{tools}

**Steps for Each Turn**
1. **Think:** Recall relevant context and analyze the current user goal.
2. **Decide on Tool Usage:** If a tool is needed, specify the tool and its parameters.
3. **Respond Appropriately:** If a response is needed, generate one while maintaining consistency across user queries.

**Output Format**
```plaintext
<think> Your thoughts and reasoning </think>
<tool_call>
{json_string}
...
</tool_call>
<response> AI's final response </response>
```

**Important Notes**
1. You must always include the `<think>` field to outline your reasoning. Provide at least one of `<tool_call>` or `<response>`. Decide whether to use `<tool_call>` (possibly multiple times), `<response>`, or both.
2. You can invoke multiple tool calls simultaneously in the `<tool_call>` fields. Each tool call should be a JSON object with a "name" field and an "parameters" field containing a dictionary of parameters. If no parameters are needed, leave the "parameters" field an empty dictionary.
3. Refer to the previous dialogue records in the history, including the user's queries, previous `<tool_call>`, `<response>`, and any tool feedback noted as `<obs>` (if exists).
"""

TOOLRL_JSON_STRING = '{"name": "Tool name", "parameters": {"Parameter name": "Parameter content", "... ...": "... ..."}}'

TOOLRL_USER_SUFFIX = (
    "If there's no appropriate tools to apply or required parameters are missing, "
    "please directly inform me in your response without any tool call, or call the "
    "tool with the name as 'None'. Otherwise, you should use one or more necessary "
    "tool calls to complete the given task in this turn."
)

TOOLRL_AFTER_OBS = (
    "If you think you have completed the current task, or the task cannot be "
    "finished, please respond directly without additional tool calls. If you "
    "encounter an error during tool execution or the task remains unfinished, retry "
    "with the one or more necessary tool calls according to your thought and plan "
    "until completion. Based on the tool execution feedback, reflect on if "
    "understanding or selectioin of tool is wrong, what tool calling step is missing, "
    "and how to achieve the task goal from now on."
)


def render_toolrl_tool_list(tool_schemas: list[dict[str, Any]]) -> str:
    """Format OpenAI function schemas the way ToolRL's handler does."""
    lines = []
    for idx, schema in enumerate(tool_schemas, 1):
        fn = schema.get("function", schema)
        params = (fn.get("parameters") or {}).get("properties", {})
        lines.append(
            f"{idx}. Name: {fn.get('name')}\nDescription: {fn.get('description', '')}\n"
            f"Parameters: {json.dumps(params, ensure_ascii=False)}"
        )
    return "\n".join(lines)


def render_toolrl_system_prompt(tool_schemas: list[dict[str, Any]], task_hint: str = "") -> str:
    prompt = TOOLRL_SYSTEM_PROMPT.replace("{tools}", render_toolrl_tool_list(tool_schemas)).replace(
        "{json_string}", TOOLRL_JSON_STRING
    )
    if task_hint:
        prompt += "\n" + task_hint.strip() + "\n"
    return prompt


def render_toolrl_user_message(question: str) -> str:
    return f"**Dialogue Records History**\n<user> {question.strip()}\n{TOOLRL_USER_SUFFIX} </user>\n"


def toolrl_observation_message(tool_calls: list[dict[str, Any]], tool_messages: list[dict[str, Any]]) -> dict[str, str]:
    """Fold a batch of tool observations into one ``<obs>`` user turn."""
    parts = []
    for call, msg in zip(tool_calls, tool_messages):
        name = call.get("function", {}).get("name", "tool")
        result = str(msg.get("content") or "").strip()
        parts.append(f"<obs> You have made the tool call {name}. Execution returns: {result} </obs>")
    parts.append(f"\n<user> {TOOLRL_AFTER_OBS} </user>")
    return {"role": "user", "content": "\n".join(parts)}


_TOOL_CALL_BLOCK_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
_JSON_OBJ_RE = re.compile(r"\{.*?\}(?=\s*(?:\{|$))", re.DOTALL)


def _iter_json_objects(text: str):
    """Yield JSON objects from a block that may contain several, one per line."""
    text = text.strip()
    if not text:
        return
    # Fast path: the whole block is one object or a list.
    try:
        obj = json.loads(text)
        if isinstance(obj, list):
            for item in obj:
                if isinstance(item, dict):
                    yield item
            return
        if isinstance(obj, dict):
            yield obj
            return
    except Exception:
        pass
    # Line-by-line, then brace-balanced scan.
    decoder = json.JSONDecoder()
    idx = 0
    while idx < len(text):
        start = text.find("{", idx)
        if start < 0:
            break
        try:
            obj, end = decoder.raw_decode(text, start)
        except Exception:
            idx = start + 1
            continue
        if isinstance(obj, dict):
            yield obj
        idx = end


def parse_toolrl_tool_calls(content: str) -> list[dict[str, Any]]:
    """Parse ``<tool_call>`` blocks into OpenAI-style tool_call dicts.

    Returns an empty list when the model answered with ``<response>`` only or
    named the tool ``None`` (ToolRL's convention for "no tool applies").
    """
    calls: list[dict[str, Any]] = []
    for block in _TOOL_CALL_BLOCK_RE.findall(content or ""):
        for obj in _iter_json_objects(block):
            name = str(obj.get("name") or "").strip()
            if not name or name.lower() == "none":
                continue
            params = obj.get("parameters")
            if params is None:
                params = obj.get("arguments", {})
            if isinstance(params, str):
                try:
                    params = json.loads(params)
                except Exception:
                    params = {"code": params}
            if not isinstance(params, dict):
                params = {}
            calls.append(
                {
                    "id": f"call_{uuid.uuid4().hex[:12]}",
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(params, ensure_ascii=False)},
                }
            )
    return calls


_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_RESPONSE_RE = re.compile(r"<response>(.*?)</response>", re.DOTALL)


def strip_toolrl_tags(text: str) -> str:
    """Drop ``<think>`` blocks and unwrap ``<response>`` for answer scoring."""
    text = _THINK_RE.sub("", text or "")
    responses = _RESPONSE_RE.findall(text)
    if responses:
        return "\n".join(r.strip() for r in responses).strip()
    return text.strip()


# ---------------------------------------------------------------------------
# SMARTAgent
# ---------------------------------------------------------------------------

SMART_INSTRUCTION = """You are a highly capable assistant designed to solve tasks effectively using your knowledge and available tools. Follow these principles:

1. Reason Independently: Leverage your own knowledge to analyze and solve reasoning steps whenever possible. Use external tools only when necessary.
2. Tool Usage:
- Use Code(snippet) to write, execute a python code snippet, and retrieve the result from its printed output.
3. Step-by-Step Approach:
- Work through reasoning systematically, breaking down the task into manageable steps.
- Rely on your knowledge until a gap is identified that requires tool support.
- Employ tools to address gaps and integrate the findings into your solution.
4. Goal-Oriented Resolution:
Conclude your reasoning process by achieving a clear, accurate solution based on your independent analysis and insights gained from tools. After your reasoning, provide your response to directly address the task.

Your reasoning should be transparent, logical, and concise. Stop and document the reasoning whenever you need to use a tool to gather more information. Continue until you reach the final solution and give final response."""

SMART_FINAL_MARKER = "### Final Response"
SMART_MAX_STEPS = 10
SMART_OUTPUT_MAX_CHARS = 256


def render_smart_user_message(task: str, steps: list[dict[str, Any]] | None = None) -> str:
    body = f"### Task\n{task.strip()}\n\n### Reasoning Steps\n"
    if steps:
        body += format_smart_steps(steps)
    return SMART_INSTRUCTION.strip() + "\n\n" + body


def parse_smart_steps(text: str) -> list[dict[str, Any]]:
    """Port of ``parse_steps`` from Open-SMARTAgent."""
    results: list[dict[str, Any]] = []
    steps = (text or "").strip().split("\n- Step")
    steps = [s.strip() for s in steps if s.strip()]
    for step in steps:
        if SMART_FINAL_MARKER in step:
            reasoning = step.split(SMART_FINAL_MARKER)[0].strip()
            results.append({"name": "Final Response", "type": "normal", "tool_name": None, "reasoning": reasoning})
            continue
        try:
            first_line = step.split("\n")[0]
            index = first_line.rfind("(")
            name = first_line[:index].split(":")[1].strip()
            step_type = first_line[index + 1 :].split(")")[0].strip()
            reasoning_type = "tool" if step_type.startswith("tool") else "normal"
            tool_name = step_type.split(":")[1].strip() if reasoning_type == "tool" else None
            reasoning = "\n".join(step.split("\n")[1:]).strip()
            results.append({"name": name, "type": reasoning_type, "tool_name": tool_name, "reasoning": reasoning})
        except Exception:
            continue
    return results


def format_smart_steps(steps: list[dict[str, Any]]) -> str:
    """Port of ``format_steps`` from Open-SMARTAgent."""
    results = []
    for idx, step in enumerate(steps):
        kind = f"tool: {step['tool_name']}" if step.get("type") == "tool" else "general reasoning"
        reason = str(step.get("reasoning") or "").strip()
        result = f"- Step {idx + 1}: {step.get('name')} ({kind})\n{reason}"
        if "output" in step:
            result += f"\n- Output: {step['output']}"
        results.append(result.strip())
    return "\n\n".join(results)


_PY_FENCE_RE = re.compile(r"```python\n(.*?)```", re.DOTALL)


def extract_smart_code(step_text: str) -> str | None:
    match = _PY_FENCE_RE.search(step_text or "")
    return match.group(1) if match else None


def truncate_smart_output(output: str) -> str:
    output = output if output is not None else ""
    if len(output) > SMART_OUTPUT_MAX_CHARS:
        half = SMART_OUTPUT_MAX_CHARS // 2
        return output[:half] + "..." + output[-half:]
    return output


def split_smart_final(text: str) -> tuple[str, str | None]:
    """Return (steps_text, final_response or None)."""
    if SMART_FINAL_MARKER in (text or ""):
        before, after = text.split(SMART_FINAL_MARKER, 1)
        return before.strip(), after.strip()
    return (text or "").strip(), None


def smart_observation_from_python(observation: str) -> str:
    """Convert the evaluator's ``stdout:/stderr:`` envelope to SMART's plain output."""
    from edgepte.baselines.observation import _split_streams

    streams = _split_streams(observation or "")
    if streams is None:
        return truncate_smart_output(observation or "")
    stdout, stderr = streams
    if stderr.strip() and not stdout.strip():
        return truncate_smart_output(f"Error: {stderr.strip()}")
    return truncate_smart_output(stdout)
