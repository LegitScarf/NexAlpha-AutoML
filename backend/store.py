from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime, timezone
import os
import threading
import time
import uuid
from typing import Any


@dataclass
class RunRecord:
    id: str
    token_id: str
    dataset_name: str
    target_variable: str
    task_type: str
    selected_model: str
    min_threshold: float
    csv_content: str = ""
    status: str = "pending"
    metrics: dict[str, Any] = field(default_factory=dict)
    logs: list[str] = field(default_factory=list)
    plan: str = ""
    bundle_url: str | None = None
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.id,
            "token_id": self.token_id,
            "dataset_name": self.dataset_name,
            "target_variable": self.target_variable,
            "task_type": self.task_type,
            "selected_model": self.selected_model,
            "min_threshold": self.min_threshold,
            "status": self.status,
            "metrics": self.metrics,
            "logs": list(self.logs),
            "plan": self.plan,
            "bundle_url": self.bundle_url,
            "created_at": self.created_at,
        }


class InMemoryRunStore:
    """
    Thread-safe in-memory run registry with strict token_id scoping and LRU eviction.
    """

    def __init__(self, max_runs: int = 50):
        self._runs: OrderedDict[str, RunRecord] = OrderedDict()
        self._lock = threading.Lock()
        self._max_runs = max_runs

    def create_run(
        self,
        *,
        token_id: str,
        dataset_name: str,
        target_variable: str,
        task_type: str,
        selected_model: str,
        min_threshold: float,
        csv_content: str,
    ) -> RunRecord:
        run_id = str(uuid.uuid4())
        record = RunRecord(
            id=run_id,
            token_id=token_id,
            dataset_name=dataset_name,
            target_variable=target_variable,
            task_type=task_type,
            selected_model=selected_model,
            min_threshold=min_threshold,
            csv_content=csv_content,
            status="pending",
            logs=[f"[{time.strftime('%H:%M:%S')}] [SYSTEM] Run initialized. Ready for LangGraph execution."],
        )
        with self._lock:
            self._runs[run_id] = record
            self._evict_if_needed()
        return record

    def _evict_if_needed(self) -> None:
        while len(self._runs) > self._max_runs:
            evicted_id, evicted_run = self._runs.popitem(last=False)
            if evicted_run.bundle_url:
                bundle_path = evicted_run.bundle_url.lstrip("/")
                if os.path.exists(bundle_path):
                    try:
                        os.remove(bundle_path)
                    except OSError:
                        pass

    def get_run(self, run_id: str, token_id: str) -> RunRecord | None:
        with self._lock:
            record = self._runs.get(run_id)
            if record and record.token_id == token_id:
                return record
            return None

    def list_runs(self, token_id: str) -> list[dict[str, Any]]:
        with self._lock:
            matching = [r.to_public_dict() for r in self._runs.values() if r.token_id == token_id]
        matching.reverse()
        return matching

    def update_run(self, run_id: str, **updates: Any) -> None:
        with self._lock:
            record = self._runs.get(run_id)
            if not record:
                return
            for key, value in updates.items():
                if hasattr(record, key):
                    setattr(record, key, value)

    def append_logs(self, run_id: str, new_logs: list[str]) -> None:
        if not new_logs:
            return
        with self._lock:
            record = self._runs.get(run_id)
            if record:
                record.logs.extend(new_logs)


run_store = InMemoryRunStore(max_runs=50)
