import os
import zipfile
from unittest.mock import AsyncMock, MagicMock, patch
from fastapi.testclient import TestClient
import pytest

from backend.executor import LocalSubprocessExecutor
from backend.graph.workflow import build_automl_graph
from backend.main import app


SAMPLE_CSV = """age,income,purchased
22,30000,0
25,35000,0
47,85000,1
52,92000,1
28,40000,0
45,78000,1
33,52000,0
55,99000,1
29,42000,0
50,88000,1
"""


def test_subprocess_strips_sensitive_env_vars(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-super-secret-do-not-leak")
    monkeypatch.setenv("DATABASE_URL", "postgresql://secret:pass@host/db")

    executor = LocalSubprocessExecutor()
    script = """
import os
print("OPENAI:", os.environ.get("OPENAI_API_KEY", "MISSING"))
print("DB:", os.environ.get("DATABASE_URL", "MISSING"))
print("MPL:", os.environ.get("MPLBACKEND", "MISSING"))
"""
    res = executor.execute(
        run_id="env-test",
        script_content=script,
        csv_content=SAMPLE_CSV,
        bundles_dir=str(tmp_path),
        timeout=30,
    )
    assert res.exit_code == 0
    assert "OPENAI: MISSING" in res.stdout
    assert "DB: MISSING" in res.stdout
    assert "MPL: Agg" in res.stdout


def test_executor_trains_and_zips_bundle(tmp_path):
    executor = LocalSubprocessExecutor()
    profile = executor.profile(SAMPLE_CSV)
    assert profile["num_rows"] == 10
    assert profile["num_cols"] == 3

    script = """
import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression

df = pd.read_csv("dataset.csv")
X = df[["age", "income"]]
y = df["purchased"]
model = LogisticRegression().fit(X, y)
acc = model.score(X, y)
joblib.dump(model, "model.pkl")
with open("inference.py", "w") as f:
    f.write("def predict(df): return []\\n")
print(f"[METRIC] Accuracy = {acc:.4f}")
"""
    res = executor.execute(
        run_id="train-test",
        script_content=script,
        csv_content=SAMPLE_CSV,
        bundles_dir=str(tmp_path),
        timeout=30,
    )
    assert res.exit_code == 0
    assert "[METRIC] Accuracy =" in res.stdout
    assert res.bundle_path and os.path.exists(res.bundle_path)
    with zipfile.ZipFile(res.bundle_path, "r") as zf:
        names = zf.namelist()
        assert "model.pkl" in names
        assert "inference.py" in names
        assert "dataset.csv" not in names


@pytest.mark.anyio
async def test_langgraph_self_healing_loop_and_inmemory_checkpoint():
    """Verifies profile -> plan -> code (crash) -> execute -> debug (fixed) -> execute -> package."""
    broken_script = "raise ValueError('simulated bug on attempt 1')"
    fixed_script = """
import pandas as pd
df = pd.read_csv("dataset.csv")
with open("model.pkl", "wb") as f:
    f.write(b"fake-model")
print("[METRIC] Accuracy = 0.9600")
"""

    responses = [
        MagicMock(content="1. Impute\n2. Scale\n3. Train"),  # planner
        MagicMock(content=broken_script),                     # coder (attempt 1 crashes)
        MagicMock(content=fixed_script),                      # debugger (attempt 2 passes)
    ]

    class FakeLLM:
        async def ainvoke(self, *_args, **_kwargs):
            return responses.pop(0)

    graph = build_automl_graph(executor=LocalSubprocessExecutor())
    config = {"configurable": {"thread_id": "userA:run-graph-1"}}

    with patch("backend.graph.nodes._get_llm", return_value=FakeLLM()):
        # Patch Runnable | operator to use our FakeLLM cleanly
        with patch("backend.graph.nodes.PLANNER_PROMPT") as p_plan, \
             patch("backend.graph.nodes.CODER_PROMPT") as p_code, \
             patch("backend.graph.nodes.DEBUGGER_PROMPT") as p_dbg:
            p_plan.__or__.return_value.ainvoke = AsyncMock(return_value=MagicMock(content="1. Plan"))
            p_code.__or__.return_value.ainvoke = AsyncMock(return_value=MagicMock(content=broken_script))
            p_dbg.__or__.return_value.ainvoke = AsyncMock(return_value=MagicMock(content=fixed_script))

            final_state = await graph.ainvoke(
                {
                    "run_id": "run-graph-1",
                    "token_id": "userA",
                    "dataset_name": "sample.csv",
                    "csv_content": SAMPLE_CSV,
                    "target_variable": "purchased",
                    "task_type": "classification",
                    "selected_model": "Logistic Regression",
                    "min_threshold": 0.90,
                    "attempts": 0,
                    "max_attempts": 5,
                    "logs": [],
                },
                config=config,
            )

    assert final_state["status"] == "complete"
    assert final_state["attempts"] == 2
    assert final_state["metrics"]["accuracy"] == 0.96
    assert final_state["bundle_url"] == "/static/bundles/run-graph-1.zip"

    # Verify InMemorySaver checkpoint is persisted under thread_id
    snapshot = graph.get_state(config)
    assert snapshot.values["token_id"] == "userA"
    assert snapshot.values["status"] == "complete"


def test_multi_user_token_isolation():
    client = TestClient(app)

    res_a = client.post(
        "/api/upload",
        headers={"X-Token-Id": "user-alpha"},
        files={"file": ("alpha.csv", SAMPLE_CSV.encode("utf-8"), "text/csv")},
        data={"target_variable": "purchased", "task_type": "classification"},
    )
    assert res_a.status_code == 200
    run_a = res_a.json()["run_id"]

    res_b = client.post(
        "/api/upload",
        headers={"X-Token-Id": "user-beta"},
        files={"file": ("beta.csv", SAMPLE_CSV.encode("utf-8"), "text/csv")},
        data={"target_variable": "purchased", "task_type": "classification"},
    )
    assert res_b.status_code == 200
    run_b = res_b.json()["run_id"]

    # User Alpha can see run_a, cannot see run_b
    assert client.get(f"/api/runs/{run_a}/status", headers={"X-Token-Id": "user-alpha"}).status_code == 200
    assert client.get(f"/api/runs/{run_b}/status", headers={"X-Token-Id": "user-alpha"}).status_code == 404

    # User Beta's list only contains beta.csv
    beta_runs = client.get("/api/runs", headers={"X-Token-Id": "user-beta"}).json()
    assert all(r["token_id"] == "user-beta" for r in beta_runs)
    assert any(r["run_id"] == run_b for r in beta_runs)
    assert not any(r["run_id"] == run_a for r in beta_runs)
