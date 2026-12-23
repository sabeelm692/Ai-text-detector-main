"""Train and evaluate SimpleHybridTextCNN with explicit PyTorch loop and MLflow logging."""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.pytorch
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.dataset import (
    AITextDataset,
    build_vocab,
    encode_texts,
    make_dataloaders,
    save_vocab,
)
from src.model import SimpleHybridTextCNN
from src.stylometry import (
    extract_stylometry_batch,
    fit_style_scaler,
    save_scaler,
    transform_style,
)

PROJECT_DIR = Path(__file__).resolve().parent


def set_seed(seed: int = 42) -> None:
    """Fix random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _stratified_subsample(df: pd.DataFrame, max_rows: int | None, seed: int) -> pd.DataFrame:
    if max_rows is None or len(df) <= max_rows:
        return df.reset_index(drop=True)
    frac = max_rows / len(df)
    parts = [
        grp.sample(n=max(1, int(round(len(grp) * frac))), random_state=seed)
        for _, grp in df.groupby("label", sort=True)
    ]
    out = pd.concat(parts, ignore_index=True)
    if len(out) > max_rows:
        out = out.sample(n=max_rows, random_state=seed).reset_index(drop=True)
    return out


def prepare_data_bundle(
    data_dir: Path,
    max_vocab: int = 20000,
    max_len: int = 256,
    max_train_rows: int | None = None,
    max_eval_rows: int | None = None,
    seed: int = 42,
) -> dict[str, object]:
    """Load clean parquet splits, fit vocab/scaler on train only, build Datasets."""
    train_df = _stratified_subsample(
        pd.read_parquet(data_dir / "train.parquet"), max_train_rows, seed
    )
    val_df = _stratified_subsample(
        pd.read_parquet(data_dir / "val.parquet"), max_eval_rows, seed
    )
    test_df = _stratified_subsample(
        pd.read_parquet(data_dir / "test.parquet"), max_eval_rows, seed
    )
    unseen_path = data_dir / "test_unseen_llm.parquet"
    unseen_df = (
        _stratified_subsample(pd.read_parquet(unseen_path), max_eval_rows, seed)
        if unseen_path.exists()
        else None
    )

    word2idx = build_vocab(train_df["text"].tolist(), max_vocab=max_vocab, min_freq=2)

    raw_train_style = extract_stylometry_batch(train_df["text"].tolist())
    scaler = fit_style_scaler(raw_train_style)

    def _to_dataset(df: pd.DataFrame, precomputed_raw_style: np.ndarray | None = None) -> AITextDataset:
        tokens = encode_texts(df["text"].tolist(), word2idx, max_len=max_len)
        raw_s = (
            precomputed_raw_style
            if precomputed_raw_style is not None
            else extract_stylometry_batch(df["text"].tolist())
        )
        scaled_s = transform_style(raw_s, scaler)
        labels = df["label"].to_numpy(dtype=np.float32)
        return AITextDataset(tokens, scaled_s, labels)

    train_ds = _to_dataset(train_df, raw_train_style)
    val_ds = _to_dataset(val_df)
    test_ds = _to_dataset(test_df)
    unseen_ds = _to_dataset(unseen_df) if unseen_df is not None and len(unseen_df) > 0 else None

    return {
        "word2idx": word2idx,
        "scaler": scaler,
        "train_ds": train_ds,
        "val_ds": val_ds,
        "test_ds": test_ds,
        "unseen_ds": unseen_ds,
        "train_df": train_df,
        "val_df": val_df,
        "test_df": test_df,
        "unseen_df": unseen_df,
    }


def train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    """Standard PyTorch training loop for a single epoch."""
    model.train()
    total_loss = 0.0
    total_items = 0

    for token_ids, style_feats, labels in loader:
        token_ids = token_ids.to(device)
        style_feats = style_feats.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        logits = model(token_ids, style_feats)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        batch_n = labels.size(0)
        total_loss += float(loss.item()) * batch_n
        total_items += batch_n

    return total_loss / max(total_items, 1)


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> dict[str, object]:
    """Evaluate model using model.eval() and torch.no_grad()."""
    model.eval()
    total_loss = 0.0
    total_items = 0
    all_probs: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []

    for token_ids, style_feats, labels in loader:
        token_ids = token_ids.to(device)
        style_feats = style_feats.to(device)
        labels = labels.to(device)

        logits = model(token_ids, style_feats)
        loss = criterion(logits, labels)

        probs = torch.sigmoid(logits).cpu().numpy()
        all_probs.append(probs)
        all_labels.append(labels.cpu().numpy())

        batch_n = labels.size(0)
        total_loss += float(loss.item()) * batch_n
        total_items += batch_n

    y_true = np.concatenate(all_labels).astype(int)
    y_prob = np.concatenate(all_probs)
    y_pred = (y_prob >= 0.5).astype(int)

    has_both = len(np.unique(y_true)) == 2
    return {
        "loss": total_loss / max(total_items, 1),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if has_both else 0.0,
        "pr_auc": float(average_precision_score(y_true, y_prob)) if has_both else 0.0,
        "y_true": y_true,
        "y_prob": y_prob,
        "y_pred": y_pred,
    }


def _save_loss_curve(
    history: dict[str, list[float]], best_epoch: int, out_path: Path
) -> None:
    epochs = list(range(1, len(history["train_loss"]) + 1))
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(epochs, history["train_loss"], marker="o", label="Train Loss")
    ax.plot(epochs, history["val_loss"], marker="s", label="Val Loss")
    ax.axvline(
        best_epoch,
        color="green",
        linestyle="--",
        label=f"Best Checkpoint (Epoch {best_epoch})",
    )
    if best_epoch < len(epochs):
        ax.axvspan(
            best_epoch,
            len(epochs),
            color="orange",
            alpha=0.12,
            label="Overfitting Region (Val Loss Rises)",
        )
    ax.set_xlabel("Epoch")
    ax.set_ylabel("BCEWithLogits Loss")
    ax.set_title("Training vs Validation Loss Curve")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _save_confusion_matrix(
    y_true: np.ndarray, y_pred: np.ndarray, title: str, out_path: Path
) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Human (0)", "AI (1)"],
        yticklabels=["Human (0)", "AI (1)"],
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _save_per_generator_chart(
    test_df: pd.DataFrame,
    y_prob: np.ndarray,
    unseen_df: pd.DataFrame | None,
    unseen_prob: np.ndarray | None,
    out_path: Path,
) -> dict[str, dict[str, float]]:
    """Evaluate accuracy/F1 across major LLM families & human sources."""
    frames = [test_df[["label", "generator", "source"]].assign(prob=y_prob, split="test")]
    if unseen_df is not None and unseen_prob is not None and len(unseen_df) > 0:
        frames.append(
            unseen_df[["label", "generator", "source"]].assign(
                prob=unseen_prob, split="unseen_llm"
            )
        )
    combined = pd.concat(frames, ignore_index=True)
    combined["pred"] = (combined["prob"] >= 0.5).astype(int)
    combined["correct"] = (combined["pred"] == combined["label"].astype(int)).astype(float)

    summary: dict[str, dict[str, float]] = {}
    rows_for_plot = []
    for gen, grp in combined.groupby("generator"):
        if len(grp) < 10:
            continue
        acc = float(grp["correct"].mean())
        summary[str(gen)] = {"count": int(len(grp)), "accuracy": round(acc, 4)}
        rows_for_plot.append((f"{gen} (n={len(grp)})", acc))

    rows_for_plot.sort(key=lambda x: x[1], reverse=True)
    if rows_for_plot:
        labels, accs = zip(*rows_for_plot[:16])
        fig, ax = plt.subplots(figsize=(8, max(4, 0.35 * len(labels))))
        ax.barh(list(reversed(labels)), list(reversed(accs)), color="#2b6cb0")
        ax.set_xlim(0.0, 1.05)
        ax.set_xlabel("Detection Accuracy (@ 0.50 threshold)")
        ax.set_title("Detection Accuracy by Source / Generator Family")
        ax.grid(axis="x", alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
    return summary


def train_and_log_run(
    config: dict[str, object],
    bundle: dict[str, object],
    tracking_dir: Path,
    experiment_name: str,
    run_name: str,
    out_dir: Path,
    log_artifacts: bool = True,
    save_best_pointer: bool = False,
) -> dict[str, object]:
    """Train one SimpleHybridTextCNN configuration and log everything to MLflow."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tracking_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, val_loader, test_loader = make_dataloaders(
        bundle["train_ds"],
        bundle["val_ds"],
        bundle["test_ds"],
        batch_size=int(config["batch_size"]),
    )

    vocab_size = len(bundle["word2idx"])
    model = SimpleHybridTextCNN(
        vocab_size=vocab_size,
        embed_dim=int(config["embed_dim"]),
        num_filters=int(config["num_filters"]),
        kernel_size=int(config["kernel_size"]),
        style_dim=8,
        dropout=float(config["dropout"]),
    ).to(device)

    # Numerically stable binary cross-entropy over raw logits: -(y*log(sig(z)) + (1-y)*log(1-sig(z)))
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(config["lr"]),
        weight_decay=float(config.get("weight_decay", 1e-4)),
    )

    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    prev_cwd = Path.cwd()
    os.chdir(tracking_dir)
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(experiment_name)

    epochs = int(config["epochs"])
    patience = int(config.get("patience", 3))
    best_val_loss = float("inf")
    best_epoch = 1
    best_state: dict[str, torch.Tensor] | None = None
    no_improve_count = 0

    history: dict[str, list[float]] = {
        "train_loss": [],
        "val_loss": [],
        "val_f1": [],
        "val_roc_auc": [],
    }

    try:
        with mlflow.start_run(run_name=run_name) as run:
            run_id = run.info.run_id
            mlflow.log_params(
                {
                    "embed_dim": int(config["embed_dim"]),
                    "num_filters": int(config["num_filters"]),
                    "kernel_size": int(config["kernel_size"]),
                    "dropout": float(config["dropout"]),
                    "lr": float(config["lr"]),
                    "batch_size": int(config["batch_size"]),
                    "weight_decay": float(config.get("weight_decay", 1e-4)),
                    "epochs": epochs,
                    "vocab_size": vocab_size,
                    "max_len": int(config.get("max_len", 256)),
                    "train_rows": len(bundle["train_ds"]),
                    "val_rows": len(bundle["val_ds"]),
                    "test_rows": len(bundle["test_ds"]),
                    "device": device.type,
                }
            )

            for epoch in range(1, epochs + 1):
                tr_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
                val_metrics = evaluate_loader(model, val_loader, criterion, device)

                history["train_loss"].append(tr_loss)
                history["val_loss"].append(float(val_metrics["loss"]))
                history["val_f1"].append(float(val_metrics["f1"]))
                history["val_roc_auc"].append(float(val_metrics["roc_auc"]))

                mlflow.log_metrics(
                    {
                        "train_loss": tr_loss,
                        "val_loss": float(val_metrics["loss"]),
                        "val_accuracy": float(val_metrics["accuracy"]),
                        "val_f1": float(val_metrics["f1"]),
                        "val_roc_auc": float(val_metrics["roc_auc"]),
                    },
                    step=epoch,
                )

                print(
                    f"  [{run_name}] epoch {epoch:02d}/{epochs:02d} | "
                    f"train_loss={tr_loss:.4f} | val_loss={val_metrics['loss']:.4f} | "
                    f"val_f1={val_metrics['f1']:.4f} | val_auc={val_metrics['roc_auc']:.4f}",
                    flush=True,
                )

                if float(val_metrics["loss"]) < best_val_loss - 1e-4:
                    best_val_loss = float(val_metrics["loss"])
                    best_epoch = epoch
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    no_improve_count = 0
                else:
                    no_improve_count += 1
                    if no_improve_count >= patience and epoch >= int(config.get("min_epochs", 4)):
                        break

            if best_state is not None:
                model.load_state_dict(best_state)
            model.to("cpu")

            val_best = evaluate_loader(model, val_loader, criterion, torch.device("cpu"))
            test_res = evaluate_loader(model, test_loader, criterion, torch.device("cpu"))

            final_metrics = {
                "best_epoch": float(best_epoch),
                "best_val_loss": float(best_val_loss),
                "best_val_f1": float(val_best["f1"]),
                "best_val_roc_auc": float(val_best["roc_auc"]),
                "test_loss": float(test_res["loss"]),
                "test_accuracy": float(test_res["accuracy"]),
                "test_precision": float(test_res["precision"]),
                "test_recall": float(test_res["recall"]),
                "test_f1": float(test_res["f1"]),
                "test_roc_auc": float(test_res["roc_auc"]),
                "test_pr_auc": float(test_res["pr_auc"]),
            }

            unseen_res = None
            if bundle["unseen_ds"] is not None:
                unseen_loader = torch.utils.data.DataLoader(
                    bundle["unseen_ds"], batch_size=int(config["batch_size"]), shuffle=False
                )
                unseen_res = evaluate_loader(model, unseen_loader, criterion, torch.device("cpu"))
                final_metrics.update(
                    {
                        "unseen_accuracy": float(unseen_res["accuracy"]),
                        "unseen_f1": float(unseen_res["f1"]),
                        "unseen_roc_auc": float(unseen_res["roc_auc"]),
                    }
                )

            mlflow.log_metrics(final_metrics)

            if log_artifacts:
                preproc_dir = out_dir / "preproc"
                preproc_dir.mkdir(parents=True, exist_ok=True)
                save_vocab(bundle["word2idx"], preproc_dir / "vocab.json")
                save_scaler(bundle["scaler"], preproc_dir / "style_scaler.json")

                loss_img = out_dir / "loss_curve.png"
                cm_img = out_dir / "confusion_matrix.png"
                gen_img = out_dir / "generator_accuracy.png"

                _save_loss_curve(history, best_epoch, loss_img)
                _save_confusion_matrix(
                    test_res["y_true"],
                    test_res["y_pred"],
                    f"Test Confusion Matrix (F1={test_res['f1']:.3f})",
                    cm_img,
                )
                gen_summary = _save_per_generator_chart(
                    bundle["test_df"],
                    test_res["y_prob"],
                    bundle["unseen_df"],
                    unseen_res["y_prob"] if unseen_res is not None else None,
                    gen_img,
                )
                summary_json = out_dir / "eval_summary.json"
                summary_json.write_text(
                    json.dumps(
                        {
                            "run_id": run_id,
                            "config": config,
                            "metrics": final_metrics,
                            "generator_accuracy": gen_summary,
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )

                mlflow.log_artifacts(str(preproc_dir), artifact_path="preproc")
                mlflow.log_artifact(str(loss_img))
                mlflow.log_artifact(str(cm_img))
                if gen_img.exists():
                    mlflow.log_artifact(str(gen_img))
                mlflow.log_artifact(str(summary_json))
                mlflow.pytorch.log_model(
                    model,
                    name="model",
                    serialization_format="pickle",
                    code_paths=[str(PROJECT_DIR / "src")],
                )

                if save_best_pointer:
                    (out_dir / "best_run_id.txt").write_text(run_id, encoding="utf-8")
    finally:
        os.chdir(prev_cwd)

    return {
        "run_id": run_id,
        "best_epoch": best_epoch,
        "metrics": final_metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SimpleHybridTextCNN + log to MLflow.")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_DIR / "data" / "clean")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_DIR / "artifacts")
    parser.add_argument("--tracking-dir", type=Path, default=PROJECT_DIR)
    parser.add_argument("--experiment-name", type=str, default="AIGuard-PyTorch")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--embed-dim", type=int, default=64)
    parser.add_argument("--num-filters", type=int, default=64)
    parser.add_argument("--kernel-size", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.35)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-vocab", type=int, default=20000)
    parser.add_argument("--max-len", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Fast CPU laptop demo mode (4,000 train rows, 5 epochs).",
    )
    args = parser.parse_args()

    set_seed(args.seed)
    os.chdir(PROJECT_DIR)

    max_train = 4000 if args.quick else None
    max_eval = 1000 if args.quick else None
    epochs = 5 if args.quick else args.epochs

    bundle = prepare_data_bundle(
        args.data_dir,
        max_vocab=args.max_vocab,
        max_len=args.max_len,
        max_train_rows=max_train,
        max_eval_rows=max_eval,
        seed=args.seed,
    )
    config = {
        "embed_dim": args.embed_dim,
        "num_filters": args.num_filters,
        "kernel_size": args.kernel_size,
        "dropout": args.dropout,
        "lr": args.lr,
        "batch_size": args.batch_size,
        "weight_decay": 1e-4,
        "epochs": epochs,
        "patience": args.patience,
        "min_epochs": min(4, epochs),
        "max_len": args.max_len,
    }
    res = train_and_log_run(
        config=config,
        bundle=bundle,
        tracking_dir=args.tracking_dir,
        experiment_name=args.experiment_name,
        run_name="quick_demo" if args.quick else "baseline_cnn",
        out_dir=args.out_dir,
        log_artifacts=True,
        save_best_pointer=True,
    )
    print("\nFinished training:")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
