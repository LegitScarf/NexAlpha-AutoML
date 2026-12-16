<div align="center">

# NexAlpha-AutoML

**Plug an autonomous AutoML engineer into Claude Desktop—profile CSVs, train & self-debug ML models, and export production `.zip` bundles.**

[![CI](https://github.com/LegitScarf/NexAlpha-AutoML/actions/workflows/ci.yml/badge.svg)](https://github.com/LegitScarf/NexAlpha-AutoML/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-111827?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/orchestration-LangGraph-111827?style=flat-square)](https://github.com/langchain-ai/langgraph)
[![MCP](https://img.shields.io/badge/protocol-FastMCP-111827?style=flat-square)](https://modelcontextprotocol.io/)
[![License: MIT](https://img.shields.io/badge/license-MIT-111827?style=flat-square)](LICENSE)

[Quickstart](#quickstart-claude-desktop) · [MCP Tools](#mcp-tools) · [Architecture](#architecture) · [Web Dashboard](#web-dashboard-mode) · [Guardrails](#statistical--security-guardrails)

</div>

---

<div align="center">
  <img src="./assets/nexalpha-automl-demo.gif" alt="NexAlpha-AutoML connected to Claude Desktop via MCP" width="900" />
  <br />
  <sub>End-to-end Claude Desktop MCP flow: <code>profile_dataset</code> → <code>start_automl_run</code> (LangGraph self-healing loop) → production <code>.zip</code> bundle. <a href="./assets/nexalpha-automl-demo.mp4">Download HD MP4</a>.</sub>
</div>

---

## Quickstart: Claude Desktop

No `git clone`, no manual virtual environment, and no `pip install` required. Install [`uv`](https://docs.astral.sh/uv/getting-started/installation/) once, then add `nexalpha-automl` to your `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "nexalpha-automl": {
      "command": "uvx",
      "args": [
        "--from",
        "git+https://github.com/LegitScarf/NexAlpha-AutoML",
        "nexalpha-automl-mcp"
      ],
      "env": {
        "OPENAI_API_KEY": "sk-your-openai-api-key"
      }
    }
  }
}
```

**Claude Code CLI:**
```bash
claude mcp add nexalpha-automl -e OPENAI_API_KEY=sk-your-openai-api-key -- \
  uvx --from git+https://github.com/LegitScarf/NexAlpha-AutoML nexalpha-automl-mcp
```

> **Note:** The very first `uvx` launch downloads `scikit-learn`, `xgboost`, and `lightgbm` into `uv`'s cache (~20s). Every subsequent launch starts in under a second.

---

## Try These Prompts in Claude

Once connected, point Claude at any local CSV or Excel file:

- **Classification:**
  > *"Profile `C:/data/churn.csv`, check for leakage or ID columns, and train a Random Forest to predict `exited` with at least 88% accuracy."*
- **Regression:**
  > *"Analyze `C:/data/housing.csv` and train an XGBoost regressor targeting `median_house_value` with an R2 threshold of 0.85."*
- **Dataset Inspection Only (Zero LLM Cost):**
  > *"Profile `C:/data/sales.xlsx` and tell me which columns have missing values or high cardinality."*

---

## MCP Tools

`NexAlpha-AutoML` exposes a minimal, focused 3-tool MCP surface over `stdio`:

| Tool | Parameters | Description |
| :--- | :--- | :--- |
| `profile_dataset` | `file_path` | Inspects local `.csv` / `.xlsx` files via Pandas. Returns row/column counts, data types, missing value counts, and per-column unique counts. |
| `start_automl_run` | `file_path`, `target_variable`, `task_type` (`classification` \| `regression`), `selected_model`, `min_threshold`, `output_dir` | Launches the LangGraph `StateGraph` (`Planner → Coder → Execute ↔ Debugger → Package`) asynchronously and returns a `run_id` immediately to avoid MCP tool timeouts. |
| `get_automl_status` | `run_id` | Returns live pipeline status, recent execution logs, the 8-stage statistical plan, validation metrics, and the absolute path to the exported `.zip` bundle. |

---

## What Gets Exported

Every completed run exports `nexalpha_bundle_<run_id>.zip` directly next to your dataset (or into your specified `output_dir`):

```text
nexalpha_bundle_<run_id>.zip
├── model.pkl                  # Trained scikit-learn / XGBoost / LightGBM estimator
├── preprocessor.pkl           # Fitted ColumnTransformer (zero data leakage)
├── inference.py               # Standalone production predict(df) module
├── confusion_matrix.png       # Classification heatmap (or residuals.png for regression)
├── feature_importances.png    # Top predictive features (or coefficients.png)
├── requirements.txt           # Exact imported Python dependencies
└── README.md                  # Model card, dropped columns, metrics & usage guide
```

```python
import pandas as pd
from inference import predict

predictions = predict(pd.read_csv("new_records.csv"))
```

---

## Architecture

One declarative **LangGraph `StateGraph`** powers both **Claude Desktop (MCP `stdio`)** and the **Web Dashboard (FastAPI + Next.js 14)**:

```mermaid
flowchart LR
    subgraph Clients ["Interfaces"]
        Claude["Claude Desktop / Cursor<br/>(MCP over stdio)"]
        Web["Next.js 14 Dashboard<br/>(X-Token-Id Multi-User)"]
    end

    subgraph Engine ["LangGraph Engine (backend/graph/)"]
        Profile["profile"] --> Plan["plan<br/>(8-Stage Architect)"]
        Plan --> Code["code<br/>(Pipeline Synthesizer)"]
        Code --> Exec["execute<br/>(SandboxExecutor)"]
        Exec --> Router{"Exit == 0 AND<br/>Score >= Threshold?"}
        Router -->|"No & attempts < 5"| Debug["debug<br/>(Repair / Tune)"]
        Debug --> Exec
        Router -->|"Yes or max attempts"| Pack["package<br/>(Export .zip)"]
    end

    Claude -->|backend/mcp_server.py| Profile
    Web -->|backend/main.py| Profile
```

- **State & Checkpointing:** Typed `AutoMLState` with an append-only `operator.add` log reducer and `InMemorySaver()` keyed by `thread_id = f"{token_id}:{run_id}"`.
- **Swappable Execution Layer:** `backend/executor.py` defines a `SandboxExecutor` protocol (`LocalSubprocessExecutor` in v1; ready to swap to remote microVMs like Modal/E2B in v2 with zero graph changes).

---

## Web Dashboard Mode

If you prefer the interactive web UI instead of (or alongside) Claude Desktop:

```bash
git clone https://github.com/LegitScarf/NexAlpha-AutoML.git
cd NexAlpha-AutoML
cp .env.example .env   # Add your OPENAI_API_KEY
```

**1. Start Backend (FastAPI + LangGraph):**
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  |  macOS/Linux: source .venv/bin/activate
pip install -r backend/requirements.txt
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```

**2. Start Frontend (Next.js 14):**
```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:3000`. Multi-user testing is enabled out of the box via `X-Token-Id` (configurable in the top-right Settings drawer).

---

## Statistical & Security Guardrails

- **Zero Data Leakage:** All imputers, scalers, and `OneHotEncoder(handle_unknown="ignore")` pipelines fit strictly on `X_train` after an 80/20 split.
- **Automatic Leakage & Cardinality Pruning:** Profiling reports `unique_counts` per column so the Planner decisively drops target-leakage columns, IDs, and high-cardinality free-text fields before modeling.
- **Anti-Reward-Hacking Debugger:** The Debugger is explicitly forbidden from re-introducing dropped leakage columns to game a metric threshold; it optimizes strictly via `RandomizedSearchCV`, regularization, or target transforms.
- **Numeric-Only Multicollinearity (VIF > 5.0):** Linear models prune multicollinear numeric predictors dynamically without requiring `statsmodels`.
- **Secret Isolation in Subprocess Execution:** `LocalSubprocessExecutor` runs generated scripts in an ephemeral `TemporaryDirectory` with a stripped `os.environ` (`OPENAI_API_KEY` and host credentials are never visible to child processes), `MPLBACKEND=Agg`, `n_jobs=1`, and a hard 60-second timeout.

---

## Configuration

| Variable | Required | Default | Description |
| :--- | :--- | :--- | :--- |
| `OPENAI_API_KEY` | Yes | — | OpenAI API key used by Planner, Coder, and Debugger nodes. |
| `OPENAI_MODEL` | No | `gpt-4o` | Model name passed to `ChatOpenAI`. |
| `SANDBOX_TIMEOUT_SECONDS` | No | `60` | Per-attempt subprocess execution timeout in seconds. |
| `MAX_CONCURRENT_RUNS` | No | `1` | Semaphore limit for concurrent web API training runs. |
| `MAX_UPLOAD_MB` | No | `5` | Max dataset upload size for the FastAPI endpoint. |
| `NEXT_PUBLIC_API_URL` | No | `http://localhost:8000` | Backend URL used by the Next.js frontend. |

---

## Testing

```bash
pytest backend/tests/ -v
```

---

## License

MIT License — see [LICENSE](LICENSE).
