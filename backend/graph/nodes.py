import asyncio
import json
import os
import re
import time
from langchain_openai import ChatOpenAI
from ..executor import SandboxExecutor
from .prompts import ALLOWED_PACKAGES_TEXT, CODER_PROMPT, DEBUGGER_PROMPT, PLANNER_PROMPT
from .state import AutoMLState


def _fmt_log(message: str, tag: str = "info") -> str:
    ts = time.strftime("%H:%M:%S")
    return f"[{ts}] [{tag.upper()}] {message}"


def _strip_code_fences(raw: str) -> str:
    code = raw.strip()
    code = re.sub(r"^```python\s*", "", code, flags=re.IGNORECASE)
    code = re.sub(r"^```\s*", "", code)
    code = re.sub(r"\s*```$", "", code)
    return code.strip()


def _parse_metrics(stdout: str) -> dict[str, float]:
    metrics: dict[str, float] = {}
    for line in stdout.splitlines():
        if "[METRIC]" in line and "=" in line:
            try:
                key_part, val_part = line.replace("[METRIC]", "").strip().split("=", 1)
                key = key_part.strip().lower().replace(" ", "_")
                metrics[key] = float(val_part.strip())
            except ValueError:
                continue
    return metrics


def _get_llm() -> ChatOpenAI:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key or "your-openai-api-key" in api_key:
        raise ValueError(
            "OPENAI_API_KEY is not configured. Please set OPENAI_API_KEY in your .env file."
        )
    model = os.getenv("OPENAI_MODEL", "gpt-4o").strip() or "gpt-4o"
    return ChatOpenAI(model=model, api_key=api_key, temperature=0)


def make_nodes(executor: SandboxExecutor):
    """Creates LangGraph node callables bound to the configured SandboxExecutor."""

    async def profile_node(state: AutoMLState) -> dict:
        profile_res = await asyncio.to_thread(executor.profile, state["csv_content"])
        target = state["target_variable"]

        numeric_cols = [c for c in profile_res.get("numeric_columns", []) if c != target]
        categorical_cols = [c for c in profile_res.get("categorical_columns", []) if c != target]

        num_rows = profile_res.get("num_rows", 0)
        num_cols = profile_res.get("num_cols", 0)
        return {
            "status": "profiling",
            "profile": profile_res,
            "numeric_cols": numeric_cols,
            "categorical_cols": categorical_cols,
            "logs": [
                _fmt_log(
                    f"Profiling complete: Ingested {num_rows} rows, {num_cols} columns.",
                    "ok",
                ),
                _fmt_log(f"Columns metadata: {json.dumps(profile_res.get('dtypes', {}))}", "info"),
            ],
        }

    async def planner_node(state: AutoMLState) -> dict:
        llm = _get_llm()
        profile = state["profile"]
        chain = PLANNER_PROMPT | llm
        response = await chain.ainvoke({
            "model_name": state["selected_model"],
            "task": state["task_type"],
            "target": state["target_variable"],
            "num_rows": profile.get("num_rows", 0),
            "num_cols": profile.get("num_cols", 0),
            "dtypes": json.dumps(profile.get("dtypes", {})),
            "missing": json.dumps(profile.get("missing_counts", {})),
            "unique_counts": json.dumps(profile.get("unique_counts", {})),
            "numeric_cols": json.dumps(state.get("numeric_cols", [])),
            "categorical_cols": json.dumps(state.get("categorical_cols", [])),
            "allowed_packages": ALLOWED_PACKAGES_TEXT,
        })
        plan_text = str(response.content).strip()
        preview_logs = [
            _fmt_log(f"Plan Preview: {line}", "agent")
            for line in plan_text.splitlines()[:6]
            if line.strip()
        ]
        return {
            "status": "planning",
            "plan": plan_text,
            "logs": [
                _fmt_log("Statistical pipeline plan generated successfully by Planner Agent.", "ok"),
                *preview_logs,
            ],
        }

    async def coder_node(state: AutoMLState) -> dict:
        llm = _get_llm()
        chain = CODER_PROMPT | llm
        response = await chain.ainvoke({
            "model_name": state["selected_model"],
            "task": state["task_type"],
            "target": state["target_variable"],
            "plan": state["plan"],
            "numeric_cols": repr(state.get("numeric_cols", [])),
            "categorical_cols": repr(state.get("categorical_cols", [])),
            "allowed_packages": ALLOWED_PACKAGES_TEXT,
        })
        code = _strip_code_fences(str(response.content))
        return {
            "status": "generating",
            "code": code,
            "attempts": 0,
            "logs": [_fmt_log("ML training script successfully drafted by Coder Agent.", "ok")],
        }

    async def execute_node(state: AutoMLState) -> dict:
        attempt = state.get("attempts", 0) + 1
        max_attempts = state.get("max_attempts", 5)
        timeout = int(os.getenv("SANDBOX_TIMEOUT_SECONDS", "60"))

        exec_res = await asyncio.to_thread(
            executor.execute,
            run_id=state["run_id"],
            script_content=state["code"],
            csv_content=state["csv_content"],
            timeout=timeout,
        )
        metrics = _parse_metrics(exec_res.stdout)

        step_logs = [
            _fmt_log(
                f"[TRY {attempt}/{max_attempts}] Executed training script in isolated subprocess (exit_code={exec_res.exit_code}).",
                "system",
            )
        ]
        for line in exec_res.stdout.splitlines():
            if line.strip():
                step_logs.append(_fmt_log(f"Sandbox stdout: {line}", "ok"))
        if exec_res.exit_code != 0:
            for line in exec_res.stderr.splitlines()[:15]:
                stripped = line.strip()
                if not stripped:
                    continue
                if "Matplotlib is building the font cache" in stripped:
                    step_logs.append(_fmt_log(f"Sandbox notice: {stripped}", "info"))
                else:
                    step_logs.append(_fmt_log(f"Sandbox stderr: {stripped}", "err"))

        return {
            "status": "training",
            "attempts": attempt,
            "exit_code": exec_res.exit_code,
            "stdout": exec_res.stdout,
            "stderr": exec_res.stderr,
            "metrics": metrics,
            "bundle_path": exec_res.bundle_path,
            "logs": step_logs,
        }

    async def debugger_node(state: AutoMLState) -> dict:
        llm = _get_llm()
        task = state["task_type"]
        score_key = "r2_score" if task == "regression" else "accuracy"
        score = state.get("metrics", {}).get(score_key, 0.0)
        threshold = state["min_threshold"]

        if state.get("exit_code", 1) != 0:
            error_context = (
                f"Runtime Crash Error (Exit Code {state.get('exit_code')}):\n"
                f"{state.get('stderr', '')}"
            )
            reason_log = f"Attempt {state['attempts']} crashed. Invoking Debugger Agent to repair script..."
        else:
            error_context = (
                f"Model validation performance failed to meet the requirement. "
                f"Current {score_key} = {score:.4f}. Target threshold = {threshold}."
            )
            reason_log = (
                f"Target threshold not met ({score_key}={score:.4f} < {threshold}). "
                f"Invoking Debugger Agent to optimize model..."
            )

        chain = DEBUGGER_PROMPT | llm
        response = await chain.ainvoke({
            "error_context": error_context,
            "original_code": state["code"],
            "plan": state["plan"],
            "allowed_packages": ALLOWED_PACKAGES_TEXT,
        })
        repaired_code = _strip_code_fences(str(response.content))
        return {
            "status": "debugging",
            "code": repaired_code,
            "logs": [
                _fmt_log(reason_log, "warn"),
                _fmt_log("Debugger Agent produced updated training script.", "agent"),
            ],
        }

    async def package_node(state: AutoMLState) -> dict:
        bundle_path = state.get("bundle_path")
        bundle_url = f"/static/bundles/{state['run_id']}.zip" if bundle_path and os.path.exists(bundle_path) else None
        task = state["task_type"]
        score_key = "r2_score" if task == "regression" else "accuracy"
        score = state.get("metrics", {}).get(score_key, 0.0)

        final_logs = []
        if state.get("exit_code", 1) != 0:
            final_logs.append(
                _fmt_log(
                    f"Pipeline failed after {state.get('attempts', 0)} attempts (exit_code={state.get('exit_code')}).",
                    "err",
                )
            )
            return {
                "status": "failed",
                "bundle_url": None,
                "logs": final_logs,
            }

        if score >= state["min_threshold"]:
            final_logs.append(
                _fmt_log(
                    f"Performance target achieved: {score_key} {score:.4f} >= threshold {state['min_threshold']}.",
                    "ok",
                )
            )
        else:
            final_logs.append(
                _fmt_log(
                    f"Completed max {state.get('max_attempts', 5)} attempts with best {score_key}={score:.4f}.",
                    "warn",
                )
            )

        if bundle_url:
            final_logs.append(_fmt_log("Saved trained model artifact bundle (.zip).", "ok"))
        final_logs.append(_fmt_log("AutoML LangGraph pipeline finished successfully!", "ok"))

        return {
            "status": "complete",
            "bundle_url": bundle_url,
            "logs": final_logs,
        }

    return {
        "profile": profile_node,
        "plan": planner_node,
        "code": coder_node,
        "execute": execute_node,
        "debug": debugger_node,
        "package": package_node,
    }
