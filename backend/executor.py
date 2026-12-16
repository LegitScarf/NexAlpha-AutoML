from dataclasses import dataclass
import io
import os
import subprocess
import sys
import tempfile
from typing import Protocol
import zipfile
import pandas as pd


@dataclass
class ExecutionResult:
    exit_code: int
    stdout: str
    stderr: str
    bundle_path: str | None = None


class SandboxExecutor(Protocol):
    """
    Execution boundary abstraction.
    v1 uses LocalSubprocessExecutor; v2 swaps in RemoteMCPExecutor with zero graph changes.
    """

    def profile(self, csv_content: str) -> dict: ...

    def execute(
        self,
        *,
        run_id: str,
        script_content: str,
        csv_content: str,
        bundles_dir: str = "static/bundles",
        timeout: int = 60,
    ) -> ExecutionResult: ...


class LocalSubprocessExecutor:
    """
    Iteration 1 executor: runs generated Python scripts inside an isolated
    TemporaryDirectory with stripped environment variables (no host API keys).
    """

    def profile(self, csv_content: str) -> dict:
        if not csv_content or not csv_content.strip():
            raise ValueError("Uploaded dataset is empty.")

        df = pd.read_csv(io.StringIO(csv_content))
        return {
            "num_rows": int(df.shape[0]),
            "num_cols": int(df.shape[1]),
            "dtypes": {str(col): str(dtype) for col, dtype in df.dtypes.items()},
            "missing_counts": {str(col): int(val) for col, val in df.isnull().sum().to_dict().items()},
            "unique_counts": {str(col): int(df[col].nunique(dropna=True)) for col in df.columns},
            "numeric_columns": [str(c) for c in df.select_dtypes(include="number").columns],
            "categorical_columns": [str(c) for c in df.select_dtypes(exclude="number").columns],
        }

    def _build_clean_env(self) -> dict[str, str]:
        """
        Explicitly strip sensitive parent env vars (OPENAI_API_KEY, DATABASE_URL, etc.).
        Keep only minimal OS variables needed for Python & headless Matplotlib.
        """
        allowed_keys = ("PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "HOME", "USERPROFILE")
        clean = {k: os.environ[k] for k in allowed_keys if k in os.environ}
        clean["MPLBACKEND"] = "Agg"
        clean["PYTHONIOENCODING"] = "utf-8"
        clean["OMP_NUM_THREADS"] = "1"
        clean["OPENBLAS_NUM_THREADS"] = "1"
        return clean

    def execute(
        self,
        *,
        run_id: str,
        script_content: str,
        csv_content: str,
        bundles_dir: str = "static/bundles",
        timeout: int = 60,
    ) -> ExecutionResult:
        with tempfile.TemporaryDirectory(prefix=f"automl_{run_id[:8]}_") as tmpdir:
            csv_path = os.path.join(tmpdir, "dataset.csv")
            script_path = os.path.join(tmpdir, "train.py")

            with open(csv_path, "w", encoding="utf-8") as f:
                f.write(csv_content)
            with open(script_path, "w", encoding="utf-8") as f:
                f.write(script_content)

            try:
                proc = subprocess.run(
                    [sys.executable, "train.py"],
                    cwd=tmpdir,
                    env=self._build_clean_env(),
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                )
            except subprocess.TimeoutExpired:
                return ExecutionResult(
                    exit_code=-1,
                    stdout="",
                    stderr=f"Execution timed out after {timeout} seconds.",
                    bundle_path=None,
                )
            except Exception as exc:
                return ExecutionResult(
                    exit_code=-2,
                    stdout="",
                    stderr=f"Subprocess launch error: {exc}",
                    bundle_path=None,
                )

            bundle_path = None
            if proc.returncode == 0:
                os.makedirs(bundles_dir, exist_ok=True)
                bundle_path = os.path.join(bundles_dir, f"{run_id}.zip")
                with zipfile.ZipFile(bundle_path, "w", zipfile.ZIP_DEFLATED) as zf:
                    for root, _, files in os.walk(tmpdir):
                        for fname in files:
                            if fname == "dataset.csv":
                                continue
                            full_path = os.path.join(root, fname)
                            arcname = os.path.relpath(full_path, tmpdir)
                            zf.write(full_path, arcname)

            return ExecutionResult(
                exit_code=proc.returncode,
                stdout=proc.stdout,
                stderr=proc.stderr,
                bundle_path=bundle_path,
            )


def get_executor() -> SandboxExecutor:
    """Factory hook for swapping LocalSubprocessExecutor -> RemoteMCPExecutor in v2."""
    return LocalSubprocessExecutor()
