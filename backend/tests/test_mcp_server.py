import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch
import pytest

from backend.mcp_server import get_automl_status, profile_dataset, start_automl_run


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


def test_mcp_profile_dataset(tmp_path: Path):
    csv_file = tmp_path / "sample.csv"
    csv_file.write_text(SAMPLE_CSV, encoding="utf-8")

    result = profile_dataset.fn(str(csv_file)) if hasattr(profile_dataset, "fn") else profile_dataset(str(csv_file))
    assert result["num_rows"] == 10
    assert result["num_cols"] == 3
    assert result["unique_counts"]["purchased"] == 2

    missing = profile_dataset.fn(str(tmp_path / "nope.csv")) if hasattr(profile_dataset, "fn") else profile_dataset(str(tmp_path / "nope.csv"))
    assert "error" in missing


@pytest.mark.anyio
async def test_mcp_start_and_poll_run(tmp_path: Path):
    csv_file = tmp_path / "train_data.csv"
    csv_file.write_text(SAMPLE_CSV, encoding="utf-8")
    out_dir = tmp_path / "exports"

    valid_script = """
import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression

df = pd.read_csv("dataset.csv")
model = LogisticRegression().fit(df[["age", "income"]], df["purchased"])
joblib.dump(model, "model.pkl")
with open("inference.py", "w") as f:
    f.write("def predict(df): return []\\n")
print("[METRIC] Accuracy = 0.9500")
"""

    start_fn = start_automl_run.fn if hasattr(start_automl_run, "fn") else start_automl_run
    status_fn = get_automl_status.fn if hasattr(get_automl_status, "fn") else get_automl_status

    with patch("backend.graph.nodes._get_llm", return_value=MagicMock()), \
         patch("backend.graph.nodes.PLANNER_PROMPT") as p_plan, \
         patch("backend.graph.nodes.CODER_PROMPT") as p_code:
        p_plan.__or__.return_value.ainvoke = AsyncMock(return_value=MagicMock(content="1. Plan"))
        p_code.__or__.return_value.ainvoke = AsyncMock(return_value=MagicMock(content=valid_script))

        started = await start_fn(
            file_path=str(csv_file),
            target_variable="purchased",
            task_type="classification",
            selected_model="Logistic Regression",
            min_threshold=0.90,
            output_dir=str(out_dir),
        )
        assert "run_id" in started
        run_id = started["run_id"]

        # Poll until completion
        final = {}
        for _ in range(40):
            final = status_fn(run_id)
            if final.get("status") in ("complete", "failed"):
                break
            await asyncio.sleep(0.25)

    assert final["status"] == "complete"
    assert final["metrics"]["accuracy"] == 0.95
    assert final["bundle_url"] and Path(final["bundle_url"]).exists()
    assert Path(final["bundle_url"]).parent == out_dir.resolve()
