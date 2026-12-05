import logging
import os
import subprocess
import sys
import tempfile
import time
from typing import Any, Optional, Tuple
from uuid import uuid4

from tools.base_tool import BaseTool
from schemas.tool_schemas import OpenAIFunctionToolSchema
from core.rollout_trace import rollout_trace_op
from edgepte.runtime.linter import lint_python_tool_code, repair_no_print
from edgepte.runtime.output_guard import truncate_tool_output

from concurrent.futures import ThreadPoolExecutor

# Import sandbox_fusion - this should be available in the environment
try:
    from sandbox_fusion import (
        run_code, RunCodeRequest,
        run_concurrent,
        set_endpoint,
    )
except ImportError:
    # Fallback if sandbox_fusion is not available
    logger = logging.getLogger(__name__)
    logger.warning("sandbox_fusion not available. PythonTool will not work without it.")
    run_code = None
    RunCodeRequest = None
    run_concurrent = None
    set_endpoint = None

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

# Set sandbox endpoint
PYTHON_SERVICE_URL = os.getenv("PYTHON_SERVICE_URL", os.getenv("SANDBOX_URL", "http://localhost:8080"))
USE_LOCAL_SUBPROCESS = PYTHON_SERVICE_URL in {"local", "local-subprocess", "subprocess"} or PYTHON_SERVICE_URL.startswith("local://")
USE_DOCKER_SUBPROCESS = PYTHON_SERVICE_URL in {"docker", "docker-subprocess"} or PYTHON_SERVICE_URL.startswith("docker://")
EDGEPTE_LINTER_MODE = os.getenv("EDGEPTE_LINTER_MODE", "off").lower()
EDGEPTE_REJECT_FORBIDDEN_IMPORTS = os.getenv("EDGEPTE_REJECT_FORBIDDEN_IMPORTS", "0").lower() in {"1", "true", "yes", "on"}
EDGEPTE_EMPTY_STDOUT_REPAIR = os.getenv("EDGEPTE_EMPTY_STDOUT_REPAIR", "0").lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int = 0) -> int:
    try:
        return int(os.getenv(name, str(default)) or default)
    except ValueError:
        return default


EDGEPTE_STDOUT_MAX_CHARS = _env_int("EDGEPTE_STDOUT_MAX_CHARS", 0)
EDGEPTE_STDERR_MAX_CHARS = _env_int("EDGEPTE_STDERR_MAX_CHARS", 0)
EDGEPTE_STDOUT_MAX_LINES = _env_int("EDGEPTE_STDOUT_MAX_LINES", 0)
EDGEPTE_STDERR_MAX_LINES = _env_int("EDGEPTE_STDERR_MAX_LINES", 0)
EDGEPTE_TRUNCATION_MODE = os.getenv("EDGEPTE_TRUNCATION_MODE", "head_tail").lower()
PYTHON_LOCAL_TIMEOUT_S = _env_int("PYTHON_LOCAL_TIMEOUT_S", 30)
EDGEPTE_DOCKER_TIMEOUT_S = _env_int("EDGEPTE_DOCKER_TIMEOUT_S", 3)
EDGEPTE_DOCKER_IMAGE = os.getenv("EDGEPTE_DOCKER_IMAGE", "agentrt-python-sandbox:3.11")
EDGEPTE_DOCKER_CPUS = os.getenv("EDGEPTE_DOCKER_CPUS", "1")
EDGEPTE_DOCKER_MEMORY = os.getenv("EDGEPTE_DOCKER_MEMORY", "512m")
EDGEPTE_DOCKER_PIDS_LIMIT = os.getenv("EDGEPTE_DOCKER_PIDS_LIMIT", "64")
EDGEPTE_DOCKER_USER = os.getenv("EDGEPTE_DOCKER_USER", "65532:65532")
if set_endpoint:
    set_endpoint(PYTHON_SERVICE_URL)


class PythonTool(BaseTool):
    """Tool for executing Python code in a sandboxed environment."""
    
    def __init__(self, config: dict, tool_schema: OpenAIFunctionToolSchema):
        super().__init__(config, tool_schema)
        self._pool = ThreadPoolExecutor(max_workers=4)

    async def create(self, instance_id: Optional[str] = None, identity: dict = None, **kwargs) -> str:
        """Create a tool instance."""
        if instance_id is None:
            instance_id = str(uuid4())
        self._instance_dict[instance_id] = {
            "history": [],
            "current_result": "",
            "operation_count": 0
        }
        return instance_id

    async def _run_in_sandbox(self, code: str):
        """
        Execute code in sandbox using concurrent interface.
        """
        if USE_DOCKER_SUBPROCESS:
            with tempfile.TemporaryDirectory(prefix="agentrt-docker-") as tmpdir:
                path = os.path.join(tmpdir, "script.py")
                with open(path, "w", encoding="utf-8") as f:
                    f.write(code)
                os.chmod(tmpdir, 0o755)
                os.chmod(path, 0o444)
                start = time.perf_counter()
                try:
                    completed = subprocess.run(
                        [
                            "docker",
                            "run",
                            "--rm",
                            "--network",
                            "none",
                            "--cpus",
                            EDGEPTE_DOCKER_CPUS,
                            "--memory",
                            EDGEPTE_DOCKER_MEMORY,
                            "--pids-limit",
                            EDGEPTE_DOCKER_PIDS_LIMIT,
                            "--user",
                            EDGEPTE_DOCKER_USER,
                            "--read-only",
                            "--tmpfs",
                            "/tmp:rw,nosuid,size=64m",
                            "--security-opt",
                            "no-new-privileges",
                            "--cap-drop",
                            "ALL",
                            "-v",
                            f"{tmpdir}:/workspace:ro",
                            EDGEPTE_DOCKER_IMAGE,
                            "python",
                            "/workspace/script.py",
                        ],
                        capture_output=True,
                        text=True,
                        timeout=EDGEPTE_DOCKER_TIMEOUT_S + 2,
                    )
                    execution_time = time.perf_counter() - start
                except subprocess.TimeoutExpired as exc:
                    execution_time = time.perf_counter() - start
                    completed = subprocess.CompletedProcess(
                        args=exc.cmd,
                        returncode=124,
                        stdout=exc.stdout or "",
                        stderr=(exc.stderr or "") + "\n[Timeout] Docker sandbox timeout",
                    )

            class _RunResult:
                pass

            run_result = _RunResult()
            run_result.stdout = completed.stdout
            run_result.stderr = completed.stderr
            run_result.execution_time = execution_time
            run_result.returncode = completed.returncode
            run_result.sandbox_backend = "docker"

            class _CodeResult:
                pass

            code_result = _CodeResult()
            code_result.run_result = run_result

            return code_result

        if USE_LOCAL_SUBPROCESS:
            with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
                f.write(code)
                path = f.name
            start = time.perf_counter()
            try:
                completed = subprocess.run(
                    [sys.executable, path],
                    capture_output=True,
                    text=True,
                    timeout=PYTHON_LOCAL_TIMEOUT_S,
                )
                execution_time = time.perf_counter() - start
            except subprocess.TimeoutExpired as exc:
                execution_time = time.perf_counter() - start
                completed = subprocess.CompletedProcess(
                    args=exc.cmd,
                    returncode=124,
                    stdout=exc.stdout or "",
                    stderr=(exc.stderr or "") + f"\n[Timeout] Local subprocess timeout after {PYTHON_LOCAL_TIMEOUT_S}s",
                )
            finally:
                try:
                    os.unlink(path)
                except OSError:
                    pass

            class _RunResult:
                pass

            run_result = _RunResult()
            run_result.stdout = completed.stdout
            run_result.stderr = completed.stderr
            run_result.execution_time = execution_time
            run_result.returncode = completed.returncode
            run_result.sandbox_backend = "local-subprocess"

            class _CodeResult:
                pass

            code_result = _CodeResult()
            code_result.run_result = run_result

            return code_result

        if not run_code or not RunCodeRequest or not run_concurrent:
            raise ImportError("sandbox_fusion is not available")
        
        req = RunCodeRequest(code=code, language="python", run_timeout=30)
        # run_concurrent returns List[Result], we only send one, take index 0
        results = run_concurrent(
            run_code,
            args=[[req]],  # Note: double nested list, each element is *args
        )
        logger.debug(f"[Python Tool] results: {results[0]}")
        return results[0]

    @rollout_trace_op
    async def execute(self, instance_id: str, parameters: dict[str, Any], **kwargs) -> Tuple[str, float, dict]:
        """Execute Python code in sandbox."""
        # 1. Parameter validation
        if "code" not in parameters:
            error_msg = "Missing parameter 'code'"
            print(f"[❌ Python] {error_msg}")
            logger.error("PythonTool execution error: missing parameter 'code'")
            return error_msg, 0.0, {}

        original_code = parameters["code"]
        if not isinstance(original_code, str):
            error_msg = "Parameter 'code' must be a string"
            print(f"[❌ Python] {error_msg}")
            logger.error("PythonTool execution error: 'code' must be a string")
            return error_msg, 0.0, {}

        lint_result = lint_python_tool_code(
            original_code,
            mode=EDGEPTE_LINTER_MODE,
            reject_forbidden_imports=EDGEPTE_REJECT_FORBIDDEN_IMPORTS,
        )
        if not lint_result.ok:
            error_msg = "EdgePTE linter rejected Python code"
            print(f"[🛑 EdgePTE] {error_msg}: {lint_result.to_metrics()}")
            return error_msg, 0.0, {"edgepte_linter": lint_result.to_metrics()}

        code = lint_result.code
        if lint_result.repaired:
            print(f"[🛠️ EdgePTE] Repaired Python tool code: {lint_result.repair_reason}")
        
        code_preview = code[:100] + "..." if len(code) > 100 else code
        print(f"[🐍 Python] Executing code ({len(code)} chars): {code_preview}")
        print(f"[🐍 Python] Calling Python service: {PYTHON_SERVICE_URL}")
        
        # 2. Execute in remote sandbox
        try:
            t0 = time.perf_counter()
            code_result = await self._run_in_sandbox(code)
            t1 = time.perf_counter()
            elapsed = t1 - t0
            print(f"[🐍 Python] Execution completed in {elapsed:.3f}s")
        except Exception as e:
            error_msg = f"Sandbox execution exception: {e}"
            print(f"[❌ Python] {error_msg}")
            logger.error(f"PythonTool sandbox execution exception: {e}")
            return error_msg, 0.0, {"error": str(e)}

        # 3. Assemble results
        stdout_raw = code_result.run_result.stdout or ""
        stderr_raw = code_result.run_result.stderr or ""
        reexecuted_after_empty_stdout = False
        empty_stdout_repair_reason = None

        if (
            EDGEPTE_EMPTY_STDOUT_REPAIR
            and EDGEPTE_LINTER_MODE == "repair"
            and not lint_result.repaired
            and not stdout_raw.strip()
            and not stderr_raw.strip()
        ):
            try:
                repaired_code, empty_stdout_repair_reason = repair_no_print(original_code)
                if repaired_code != code:
                    print(f"[🛠️ EdgePTE] Empty stdout repair: {empty_stdout_repair_reason}")
                    t0 = time.perf_counter()
                    code_result = await self._run_in_sandbox(repaired_code)
                    t1 = time.perf_counter()
                    elapsed += t1 - t0
                    code = repaired_code
                    reexecuted_after_empty_stdout = True
                    stdout_raw = code_result.run_result.stdout or ""
                    stderr_raw = code_result.run_result.stderr or ""
            except Exception as e:
                stderr_raw += f"\n[EdgePTE repair failed] {e}"

        sandbox_exit_code = getattr(code_result.run_result, "returncode", None)
        sandbox_backend = getattr(
            code_result.run_result,
            "sandbox_backend",
            "docker" if USE_DOCKER_SUBPROCESS else "local-subprocess" if USE_LOCAL_SUBPROCESS else "sandbox_fusion",
        )
        timeout_threshold = EDGEPTE_DOCKER_TIMEOUT_S if USE_DOCKER_SUBPROCESS else PYTHON_LOCAL_TIMEOUT_S
        if sandbox_exit_code == 124 or code_result.run_result.execution_time >= timeout_threshold:
            stderr_raw += f"\n[Timeout] Execution time reached {code_result.run_result.execution_time:.3f}s"
            print(f"[⚠️ Python] Execution timeout/near-timeout")

        stdout, stdout_truncation = truncate_tool_output(
            stdout_raw,
            max_chars=EDGEPTE_STDOUT_MAX_CHARS,
            max_lines=EDGEPTE_STDOUT_MAX_LINES,
            mode=EDGEPTE_TRUNCATION_MODE,
        )
        stderr, stderr_truncation = truncate_tool_output(
            stderr_raw,
            max_chars=EDGEPTE_STDERR_MAX_CHARS,
            max_lines=EDGEPTE_STDERR_MAX_LINES,
            mode=EDGEPTE_TRUNCATION_MODE,
        )
        if stdout_truncation["truncated"]:
            print(
                "[✂️ EdgePTE] stdout truncated: "
                f"{stdout_truncation['original_chars']} -> {stdout_truncation['returned_chars']} chars"
            )
        if stderr_truncation["truncated"]:
            print(
                "[✂️ EdgePTE] stderr truncated: "
                f"{stderr_truncation['original_chars']} -> {stderr_truncation['returned_chars']} chars"
            )

        result_text = f"stdout:\n{stdout}\nstderr:\n{stderr}".strip()
        
        # Print execution results
        if stdout:
            stdout_preview = stdout[:200] + "..." if len(stdout) > 200 else stdout
            print(f"[🐍 Python] stdout ({len(stdout)} chars): {stdout_preview}")
        if stderr:
            stderr_preview = stderr[:200] + "..." if len(stderr) > 200 else stderr
            print(f"[⚠️ Python] stderr ({len(stderr)} chars): {stderr_preview}")
        if not stdout and not stderr:
            print(f"[🐍 Python] No output (empty stdout and stderr)")
        
        self._instance_dict[instance_id]["current_result"] = result_text
        self._instance_dict[instance_id]["operation_count"] += 1
        self._instance_dict[instance_id]["history"].append({
            "original_code": original_code,
            "code": code,
            "stdout": stdout,
            "stderr": stderr,
            "stdout_original_chars": stdout_truncation["original_chars"],
            "stderr_original_chars": stderr_truncation["original_chars"],
            "edgepte_linter": lint_result.to_metrics(),
            "edgepte_empty_stdout_repair": {
                "enabled": EDGEPTE_EMPTY_STDOUT_REPAIR,
                "reexecuted": reexecuted_after_empty_stdout,
                "repair_reason": empty_stdout_repair_reason,
            },
            "edgepte_output_truncation": {
                "stdout": stdout_truncation,
                "stderr": stderr_truncation,
            },
            "sandbox_backend": sandbox_backend,
            "sandbox_exit_code": sandbox_exit_code,
        })

        # 4. Response, reward, metrics
        response = result_text if result_text else "Finished execution."
        print(f"[✅ Python] Execution completed successfully")
        reward = 0.0  # Always 0
        metrics = {
            "original_code": original_code,
            "code": code,
            "stdout": stdout,
            "stderr": stderr,
            "stdout_original_chars": stdout_truncation["original_chars"],
            "stdout_returned_chars": stdout_truncation["returned_chars"],
            "stderr_original_chars": stderr_truncation["original_chars"],
            "stderr_returned_chars": stderr_truncation["returned_chars"],
            "operation_count": self._instance_dict[instance_id]["operation_count"],
            "edgepte_linter": lint_result.to_metrics(),
            "edgepte_empty_stdout_repair": {
                "enabled": EDGEPTE_EMPTY_STDOUT_REPAIR,
                "reexecuted": reexecuted_after_empty_stdout,
                "repair_reason": empty_stdout_repair_reason,
            },
            "edgepte_output_truncation": {
                "stdout": stdout_truncation,
                "stderr": stderr_truncation,
            },
            "sandbox_backend": sandbox_backend,
            "sandbox_exit_code": sandbox_exit_code,
        }
        return response, reward, metrics

    async def calc_reward(self, instance_id: str, **kwargs) -> float:
        """Calculate tool reward."""
        return 0.0
