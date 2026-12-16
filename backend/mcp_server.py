import asyncio
import io
from pathlib import Path
import shutil
import sys
import time
from dotenv import load_dotenv
from fastmcp import FastMCP
import pandas as pd

from .executor import get_executor
from .graph.workflow import automl_graph
from .store import run_store

# Load root .env if present without overriding env vars passed by Claude Desktop
_ROOT_ENV = Path(__file__).resolve().parent.parent / ".env"
if _ROOT_ENV.exists():
    load_dotenv(dotenv_path=_ROOT_ENV, override=False)

mcp = FastMCP(
    "NexAlpha-AutoML",
    instructions=(
        "Autonomous LangGraph AutoML engineer. First call profile_dataset(file_path) to inspect "
        "a local CSV/Excel file, then call start_automl_run(...) to launch the multi-agent "
        "Planner -> Coder -> Execute -> Debugger pipeline, and poll get_automl_status(run_id) "
        "until status is 'complete' or 'failed'."
    ),
)

_executor = get_executor()
_MCP_TOKEN_ID = "mcp-local"


def _read_dataset_as_csv(path: Path) -> str:
    if path.suffix.lower() in (".xlsx", ".xls"):
        df = pd.read_excel(io.BytesIO(path.read_bytes()))
        return df.to_csv(index=False)
    return path.read_text(encoding="utf-8", errors="ignore")


async def _run_mcp_pipeline(run_id: str, save_dir: Path) -> None:
    record = run_store.get_run(run_id, _MCP_TOKEN_ID)
    if not record:
        return

    config = {"configurable": {"thread_id": f"{_MCP_TOKEN_ID}:{run_id}"}}
    initial_state = {
        "run_id": record.id,
        "token_id": _MCP_TOKEN_ID,
        "dataset_name": record.dataset_name,
        "csv_content": record.csv_content,
        "target_variable": record.target_variable,
        "task_type": record.task_type,
        "selected_model": record.selected_model,
        "min_threshold": record.min_threshold,
        "attempts": 0,
        "max_attempts": 5,
        "logs": [],
    }

    try:
        run_store.update_run(run_id, status="profiling")
        async for chunk in automl_graph.astream(initial_state, config=config, stream_mode="updates"):
            for _node_name, delta in chunk.items():
                if not isinstance(delta, dict):
                    continue
                if delta.get("logs"):
                    run_store.append_logs(run_id, delta["logs"])
                updates = {
                    k: delta[k]
                    for k in ("status", "plan", "metrics", "bundle_url")
                    if k in delta
                }
                if updates:
                    run_store.update_run(run_id, **updates)

        final_rec = run_store.get_run(run_id, _MCP_TOKEN_ID)
        if final_rec and final_rec.bundle_url:
            src_bundle = Path(final_rec.bundle_url.lstrip("/"))
            if src_bundle.exists():
                save_dir.mkdir(parents=True, exist_ok=True)
                dest_bundle = save_dir / f"nexalpha_bundle_{run_id[:8]}.zip"
                shutil.copy2(src_bundle, dest_bundle)
                run_store.update_run(run_id, bundle_url=str(dest_bundle))
                ts = time.strftime("%H:%M:%S")
                run_store.append_logs(run_id, [f"[{ts}] [OK] Exported bundle to: {dest_bundle}"])
    except Exception as exc:
        ts = time.strftime("%H:%M:%S")
        run_store.append_logs(run_id, [f"[{ts}] [ERR] Pipeline failed: {exc}"])
        run_store.update_run(run_id, status="failed")


@mcp.tool()
def profile_dataset(file_path: str) -> dict:
    """
    Profile a local CSV or Excel dataset.
    Returns row/column counts, column data types, missing value counts, and unique value counts.
    """
    path = Path(file_path).expanduser().resolve()
    if not path.exists():
        return {"error": f"File not found: {path}"}
    if path.suffix.lower() not in (".csv", ".xlsx", ".xls"):
        return {"error": "Unsupported file format. Provide a .csv, .xlsx, or .xls file."}

    try:
        csv_content = _read_dataset_as_csv(path)
        profile = _executor.profile(csv_content)
        profile["file_path"] = str(path)
        return profile
    except Exception as exc:
        return {"error": f"Failed to profile dataset: {exc}"}


@mcp.tool()
async def start_automl_run(
    file_path: str,
    target_variable: str,
    task_type: str = "classification",
    selected_model: str = "Random Forest",
    min_threshold: float = 0.85,
    output_dir: str = "",
) -> dict:
    """
    Start an autonomous LangGraph AutoML training run (Planner -> Coder -> Execute <-> Debugger -> Package).
    Returns immediately with a run_id; call get_automl_status(run_id) to track progress and retrieve metrics/bundle path.
    """
    path = Path(file_path).expanduser().resolve()
    if not path.exists():
        return {"error": f"File not found: {path}"}
    if task_type not in ("classification", "regression"):
        return {"error": "task_type must be 'classification' or 'regression'."}

    try:
        csv_content = _read_dataset_as_csv(path)
    except Exception as exc:
        return {"error": f"Failed to read dataset: {exc}"}

    record = run_store.create_run(
        token_id=_MCP_TOKEN_ID,
        dataset_name=path.name,
        target_variable=target_variable,
        task_type=task_type,
        selected_model=selected_model,
        min_threshold=float(min_threshold),
        csv_content=csv_content,
    )

    save_dir = Path(output_dir).expanduser().resolve() if output_dir.strip() else path.parent
    run_store.update_run(record.id, status="queued")
    asyncio.create_task(_run_mcp_pipeline(record.id, save_dir))

    return {
        "run_id": record.id,
        "status": "queued",
        "output_dir": str(save_dir),
        "next_step": f"Poll get_automl_status(run_id='{record.id}') every few seconds until status is 'complete' or 'failed'.",
    }


@mcp.tool()
def get_automl_status(run_id: str) -> dict:
    """
    Check the live status, execution logs, 8-stage statistical plan, validation metrics,
    and final exported .zip bundle path of an AutoML run.
    """
    record = run_store.get_run(run_id, _MCP_TOKEN_ID)
    if not record:
        return {"error": f"Run '{run_id}' not found."}

    data = record.to_public_dict()
    data["recent_logs"] = data["logs"][-20:]
    return data


def main() -> None:
    # Ensure stdio MCP transport is never polluted by encoding errors
    try:
        if sys.stderr.encoding != "utf-8":
            sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
