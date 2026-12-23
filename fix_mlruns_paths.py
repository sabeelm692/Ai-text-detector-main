"""Normalize MLflow SQLite artifact locations after downloading runs from Kaggle."""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent


def normalize_mlflow_paths(project_dir: Path | None = None) -> dict[str, int]:
    """Rewrite remote Kaggle mlruns/mlartifacts paths inside mlflow.db to local paths."""
    root = (project_dir or PROJECT_DIR).resolve()
    db_path = root / "mlflow.db"
    if not db_path.exists():
        raise FileNotFoundError(f"mlflow.db not found at {db_path}")

    local_mlruns = str((root / "mlruns").resolve())
    local_mlartifacts = str((root / "mlartifacts").resolve())

    # Match any remote or previous machine path ending in /mlruns or /mlartifacts
    mlruns_pat = re.compile(r"(?:file://)?[^\s'\"]+/mlruns")
    mlart_pat = re.compile(r"(?:file://)?[^\s'\"]+/mlartifacts")

    con = sqlite3.connect(db_path)
    cur = con.cursor()
    counts = {"experiments": 0, "runs": 0, "logged_models": 0}

    targets = [
        ("experiments", "experiment_id", "artifact_location"),
        ("runs", "run_uuid", "artifact_uri"),
        ("logged_models", "model_id", "artifact_location"),
    ]
    for table, pk_col, uri_col in targets:
        try:
            rows = cur.execute(f"SELECT {pk_col}, {uri_col} FROM {table}").fetchall()
        except sqlite3.OperationalError:
            continue
        for pk, val in rows:
            if not val:
                continue
            new_val = mlruns_pat.sub(local_mlruns, val)
            new_val = mlart_pat.sub(local_mlartifacts, new_val)
            if new_val != val:
                cur.execute(f"UPDATE {table} SET {uri_col} = ? WHERE {pk_col} = ?", (new_val, pk))
                counts[table] += 1

    con.commit()
    con.close()
    return counts


if __name__ == "__main__":
    updated = normalize_mlflow_paths()
    print("Normalized MLflow SQLite paths:", updated)
