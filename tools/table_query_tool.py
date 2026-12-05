import json
from typing import Any, Optional, Tuple
from uuid import uuid4

from core.rollout_trace import rollout_trace_op
from edgepte.runtime.output_guard import truncate_tool_output
from edgepte.runtime.table_adapter import execute_table_query, parse_query
from schemas.tool_schemas import OpenAIFunctionToolSchema
from tools.base_tool import BaseTool


class TableQueryTool(BaseTool):
    """Typed table-query sidecar for bounded table QA."""

    def __init__(self, config: dict, tool_schema: OpenAIFunctionToolSchema):
        super().__init__(config, tool_schema)

    async def create(self, instance_id: Optional[str] = None, identity: dict = None, **kwargs) -> str:
        if instance_id is None:
            instance_id = str(uuid4())
        identity = identity or {}
        self._instance_dict[instance_id] = {
            "identity": identity,
            "history": [],
            "operation_count": 0,
        }
        return instance_id

    @rollout_trace_op
    async def execute(self, instance_id: str, parameters: dict[str, Any], **kwargs) -> Tuple[str, float, dict]:
        state = self._instance_dict.get(instance_id) or {}
        identity = state.get("identity") or {}
        try:
            query = parse_query(parameters.get("query", parameters.get("query_json", parameters)))
        except Exception as exc:
            result = execute_table_query(identity, {"operation": "__malformed__"})
            result.error = str(exc)
            result.malformed_query = True
            response = f"error: malformed query: {exc}"
            metrics = {"agentrt_table_adapter": result.to_metrics(), "query": parameters}
            return response, 0.0, metrics

        result = execute_table_query(identity, query)
        stdout_max_chars = int(self.config.get("stdout_max_chars", 512) or 0)
        stdout_max_lines = int(self.config.get("stdout_max_lines", 20) or 0)
        stdout, truncation = truncate_tool_output(
            result.stdout,
            max_chars=stdout_max_chars,
            max_lines=stdout_max_lines,
            mode=str(self.config.get("truncation_mode", "head_tail")),
        )
        response = f"stdout:\n{stdout}\nstderr:\n{result.error}".strip()
        state["operation_count"] = int(state.get("operation_count") or 0) + 1
        state.setdefault("history", []).append(
            {
                "query": query,
                "stdout": stdout,
                "error": result.error,
                "adapter": result.to_metrics(),
                "truncation": truncation,
            }
        )
        metrics = {
            "query": json.dumps(query, ensure_ascii=False),
            "stdout": stdout,
            "stderr": result.error,
            "operation_count": state["operation_count"],
            "agentrt_table_adapter": result.to_metrics(),
            "edgepte_output_truncation": {"stdout": truncation, "stderr": {"truncated": False}},
        }
        return response, 0.0, metrics

    async def calc_reward(self, instance_id: str, **kwargs) -> float:
        return 0.0

