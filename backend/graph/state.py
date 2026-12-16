import operator
from typing import Annotated, Any, Literal, TypedDict


class AutoMLState(TypedDict, total=False):
    # Identity & inputs
    run_id: str
    token_id: str
    dataset_name: str
    csv_content: str
    target_variable: str
    task_type: Literal["classification", "regression"]
    selected_model: str
    min_threshold: float

    # Intermediate & output artifacts
    status: str
    profile: dict[str, Any]
    numeric_cols: list[str]
    categorical_cols: list[str]
    plan: str
    code: str
    stdout: str
    stderr: str
    exit_code: int
    metrics: dict[str, float]
    attempts: int
    max_attempts: int
    bundle_path: str | None
    bundle_url: str | None

    # Append-only telemetry log stream (automatically merged across nodes)
    logs: Annotated[list[str], operator.add]
