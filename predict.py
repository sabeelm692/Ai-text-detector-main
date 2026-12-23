"""Live CLI inference loading the trained PyTorch model directly from MLflow."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow
import mlflow.pytorch
import torch

from src.dataset import encode_texts, load_vocab
from src.stylometry import (
    FEATURE_NAMES,
    extract_stylometry_batch,
    load_scaler,
    transform_style,
)

PROJECT_DIR = Path(__file__).resolve().parent


def resolve_run_id(run_id: str | None) -> str:
    """Return explicit run_id or read the best Optuna/training run_id."""
    if run_id:
        return run_id.strip()
    best_file = PROJECT_DIR / "artifacts" / "best_run_id.txt"
    if best_file.exists():
        return best_file.read_text(encoding="utf-8").strip()
    raise FileNotFoundError(
        "No --run-id given and artifacts/best_run_id.txt not found. Train first."
    )


def load_mlflow_bundle(run_id: str | None = None):
    """Load PyTorch model from MLflow along with vocab and stylometry scaler."""
    os.chdir(PROJECT_DIR)
    mlflow.set_tracking_uri("sqlite:///mlflow.db")

    rid = resolve_run_id(run_id)
    model = mlflow.pytorch.load_model(f"runs:/{rid}/model", map_location="cpu")
    model.eval()

    preproc_dir = Path(
        mlflow.artifacts.download_artifacts(run_id=rid, artifact_path="preproc")
    )
    word2idx = load_vocab(preproc_dir / "vocab.json")
    scaler = load_scaler(preproc_dir / "style_scaler.json")
    return model, word2idx, scaler, rid


def predict_text(
    text: str,
    model: torch.nn.Module,
    word2idx: dict[str, int],
    scaler: dict[str, object],
    max_len: int = 256,
) -> dict[str, object]:
    """Score one document using eval() and torch.no_grad()."""
    token_ids = torch.as_tensor(
        encode_texts([text], word2idx, max_len=max_len), dtype=torch.long
    )
    raw_style = extract_stylometry_batch([text])
    scaled_style = torch.as_tensor(
        transform_style(raw_style, scaler), dtype=torch.float32
    )

    model.eval()
    with torch.no_grad():
        logit = model(token_ids, scaled_style)
        prob_ai = float(torch.sigmoid(logit).item())

    return {
        "prob_ai": prob_ai,
        "prob_human": 1.0 - prob_ai,
        "label": "AI-Generated" if prob_ai >= 0.5 else "Human-Written",
        "stylometry": dict(zip(FEATURE_NAMES, raw_style[0].tolist())),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Score text with MLflow PyTorch model.")
    parser.add_argument("--text", type=str, default=None, help="Text snippet to classify.")
    parser.add_argument("--file", type=str, default=None, help="Path to a UTF-8 text file.")
    parser.add_argument("--run-id", type=str, default=None, help="MLflow run ID.")
    args = parser.parse_args()

    if args.file:
        text = Path(args.file).read_text(encoding="utf-8")
    elif args.text:
        text = args.text
    elif not sys.stdin.isatty():
        text = sys.stdin.read()
    else:
        parser.error("Provide --text, --file, or pipe text via stdin.")

    model, word2idx, scaler, rid = load_mlflow_bundle(args.run_id)
    result = predict_text(text, model, word2idx, scaler)

    print(f"MLflow Run ID : {rid}")
    print(f"Prediction    : {result['label']}")
    print(f"AI Probability: {result['prob_ai']:.4f}")
    print(f"Human Prob    : {result['prob_human']:.4f}")
    print("Stylometry    :")
    for name, val in result["stylometry"].items():
        print(f"  {name:18s}: {val:.4f}")


if __name__ == "__main__":
    main()
