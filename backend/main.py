import asyncio
import io
import os
import sys
import time
from pathlib import Path
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import pandas as pd

# Ensure UTF-8 streams on Windows
try:
    if sys.stdout.encoding != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8")
    if sys.stderr.encoding != "utf-8":
        sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

# Always load root .env regardless of working directory, overriding any stale shell env var
_ROOT_ENV = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(dotenv_path=_ROOT_ENV, override=True)

from .auth import get_token_id
from .graph.workflow import automl_graph
from .store import run_store

MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "5"))
MAX_CONCURRENT_RUNS = int(os.getenv("MAX_CONCURRENT_RUNS", "1"))
_execution_semaphore = asyncio.Semaphore(MAX_CONCURRENT_RUNS)

app = FastAPI(title="AutoML-LangGraph Backend", version="1.0.0")

os.makedirs("static/bundles", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _thread_id(token_id: str, run_id: str) -> str:
    return f"{token_id}:{run_id}"


async def _run_langgraph_pipeline(run_id: str, token_id: str) -> None:
    record = run_store.get_run(run_id, token_id)
    if not record:
        return

    config = {"configurable": {"thread_id": _thread_id(token_id, run_id)}}
    initial_state = {
        "run_id": record.id,
        "token_id": record.token_id,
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
        async with _execution_semaphore:
            run_store.update_run(run_id, status="profiling")
            next_step_hints = {
                "profile": ("planning", "Invoking Planner Agent to generate concise 8-stage modeling plan..."),
                "plan": ("generating", "Invoking Coder Agent to synthesize training pipeline script..."),
                "code": ("training", "Submitting generated script to isolated execution sandbox..."),
                "debug": ("training", "Re-executing repaired/optimized script in isolated sandbox..."),
            }
            async for chunk in automl_graph.astream(initial_state, config=config, stream_mode="updates"):
                for node_name, delta in chunk.items():
                    if not isinstance(delta, dict):
                        continue
                    if "logs" in delta and delta["logs"]:
                        run_store.append_logs(run_id, delta["logs"])
                    updates = {}
                    for field_name in ("status", "plan", "metrics", "bundle_url"):
                        if field_name in delta:
                            updates[field_name] = delta[field_name]
                    if updates:
                        run_store.update_run(run_id, **updates)

                    if node_name in next_step_hints:
                        next_status, hint_msg = next_step_hints[node_name]
                        ts = time.strftime("%H:%M:%S")
                        run_store.update_run(run_id, status=next_status)
                        run_store.append_logs(run_id, [f"[{ts}] [AGENT] {hint_msg}"])
    except Exception as exc:
        ts = time.strftime("%H:%M:%S")
        run_store.append_logs(run_id, [f"[{ts}] [ERR] Pipeline crashed: {exc}"])
        run_store.update_run(run_id, status="failed")


@app.get("/")
def read_root():
    return {
        "message": "AutoML-LangGraph API online",
        "checkpointer": "InMemorySaver",
        "auth_mode": "X-Token-Id (multi-user testing)",
    }


@app.post("/api/upload")
async def upload_dataset(
    file: UploadFile = File(...),
    target_variable: str = Form("purchased"),
    task_type: str = Form("classification"),
    selected_model: str = Form("Random Forest"),
    min_threshold: float = Form(0.90),
    token_id: str = Depends(get_token_id),
):
    filename = file.filename or "dataset.csv"
    if not filename.endswith((".csv", ".xlsx", ".xls")):
        raise HTTPException(status_code=400, detail="Unsupported file format. Upload CSV or Excel.")

    content = await file.read()
    max_bytes = MAX_UPLOAD_MB * 1024 * 1024
    if len(content) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"Dataset exceeds v1 upload limit of {MAX_UPLOAD_MB} MB.",
        )

    if filename.endswith((".xlsx", ".xls")):
        df_temp = pd.read_excel(io.BytesIO(content))
        csv_content = df_temp.to_csv(index=False)
    else:
        csv_content = content.decode("utf-8", errors="ignore")

    record = run_store.create_run(
        token_id=token_id,
        dataset_name=filename,
        target_variable=target_variable,
        task_type=task_type,
        selected_model=selected_model,
        min_threshold=min_threshold,
        csv_content=csv_content,
    )

    return {
        "run_id": record.id,
        "token_id": token_id,
        "dataset_name": record.dataset_name,
        "status": record.status,
        "message": "Dataset uploaded and run initialized successfully.",
    }


@app.post("/api/runs/{run_id}/trigger")
async def trigger_pipeline(
    run_id: str,
    token_id: str = Depends(get_token_id),
):
    record = run_store.get_run(run_id, token_id)
    if not record:
        raise HTTPException(status_code=404, detail="AutoML Run not found for this token_id.")

    if record.status != "pending":
        raise HTTPException(status_code=400, detail=f"Run already triggered. Status: {record.status}")

    run_store.update_run(run_id, status="queued")
    asyncio.create_task(_run_langgraph_pipeline(run_id, token_id))

    return {
        "run_id": run_id,
        "thread_id": _thread_id(token_id, run_id),
        "message": "AutoML LangGraph execution triggered in the background.",
    }


@app.get("/api/runs")
def get_all_runs(token_id: str = Depends(get_token_id)):
    return run_store.list_runs(token_id)


@app.get("/api/runs/{run_id}/status")
def get_run_status(run_id: str, token_id: str = Depends(get_token_id)):
    record = run_store.get_run(run_id, token_id)
    if not record:
        raise HTTPException(status_code=404, detail="Run not found for this token_id.")

    return {
        "run_id": record.id,
        "token_id": record.token_id,
        "status": record.status,
        "metrics": record.metrics,
        "logs": record.logs,
        "plan": record.plan,
        "bundle_url": record.bundle_url,
        "created_at": record.created_at,
    }


@app.get("/api/runs/{run_id}/checkpoint")
def get_run_checkpoint(run_id: str, token_id: str = Depends(get_token_id)):
    """Inspect the live LangGraph InMemorySaver checkpoint for this token_id:run_id."""
    record = run_store.get_run(run_id, token_id)
    if not record:
        raise HTTPException(status_code=404, detail="Run not found for this token_id.")

    config = {"configurable": {"thread_id": _thread_id(token_id, run_id)}}
    snapshot = automl_graph.get_state(config)
    values = dict(snapshot.values) if snapshot and snapshot.values else {}
    values.pop("csv_content", None)  # Keep checkpoint payload lightweight
    return {
        "thread_id": _thread_id(token_id, run_id),
        "next": list(snapshot.next) if snapshot else [],
        "values": values,
    }
