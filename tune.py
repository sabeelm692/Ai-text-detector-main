"""Optuna hyperparameter tuning for SimpleHybridTextCNN with MLflow tracking."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import optuna

from train import PROJECT_DIR, prepare_data_bundle, set_seed, train_and_log_run


def main() -> None:
    parser = argparse.ArgumentParser(description="Optuna + MLflow hyperparameter tuning.")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_DIR / "data" / "clean")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_DIR / "artifacts")
    parser.add_argument("--tracking-dir", type=Path, default=PROJECT_DIR)
    parser.add_argument("--experiment-name", type=str, default="AIGuard-PyTorch")
    parser.add_argument("--n-trials", type=int, default=12)
    parser.add_argument("--trial-epochs", type=int, default=8)
    parser.add_argument("--final-epochs", type=int, default=14)
    parser.add_argument("--max-vocab", type=int, default=20000)
    parser.add_argument("--max-len", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Fast CPU demo (3 trials x 4 epochs on 4,000 rows).",
    )
    args = parser.parse_args()

    set_seed(args.seed)
    os.chdir(PROJECT_DIR)

    n_trials = 3 if args.quick else args.n_trials
    trial_epochs = 4 if args.quick else args.trial_epochs
    final_epochs = 6 if args.quick else args.final_epochs
    max_train = 4000 if args.quick else None
    max_eval = 1000 if args.quick else None

    bundle = prepare_data_bundle(
        args.data_dir,
        max_vocab=args.max_vocab,
        max_len=args.max_len,
        max_train_rows=max_train,
        max_eval_rows=max_eval,
        seed=args.seed,
    )

    def objective(trial: optuna.Trial) -> float:
        config = {
            "embed_dim": trial.suggest_categorical("embed_dim", [32, 64, 128]),
            "num_filters": trial.suggest_categorical("num_filters", [32, 64, 128]),
            "kernel_size": trial.suggest_categorical("kernel_size", [3, 5]),
            "dropout": trial.suggest_float("dropout", 0.2, 0.55, step=0.05),
            "lr": trial.suggest_float("lr", 5e-4, 3e-3, log=True),
            "batch_size": trial.suggest_categorical("batch_size", [64, 128]),
            "weight_decay": trial.suggest_categorical("weight_decay", [1e-5, 1e-4, 5e-4]),
            "epochs": trial_epochs,
            "patience": 2,
            "min_epochs": min(3, trial_epochs),
            "max_len": args.max_len,
        }
        res = train_and_log_run(
            config=config,
            bundle=bundle,
            tracking_dir=args.tracking_dir,
            experiment_name=args.experiment_name,
            run_name=f"optuna_trial_{trial.number:02d}",
            out_dir=args.out_dir,
            log_artifacts=False,
            save_best_pointer=False,
        )
        return float(res["metrics"]["best_val_f1"])

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=args.seed),
    )
    study.optimize(objective, n_trials=n_trials)

    print(f"\nBest Optuna Trial #{study.best_trial.number}: val_f1={study.best_value:.4f}")
    print("Best params:", study.best_params)

    best_config = {
        **study.best_params,
        "epochs": final_epochs,
        "patience": 4,
        "min_epochs": min(6, final_epochs),
        "max_len": args.max_len,
    }
    final_res = train_and_log_run(
        config=best_config,
        bundle=bundle,
        tracking_dir=args.tracking_dir,
        experiment_name=args.experiment_name,
        run_name="optuna_best_final",
        out_dir=args.out_dir,
        log_artifacts=True,
        save_best_pointer=True,
    )

    study_report = {
        "best_trial_number": study.best_trial.number,
        "best_val_f1_during_tuning": float(study.best_value),
        "best_params": study.best_params,
        "final_run": final_res,
        "trials": [
            {
                "number": t.number,
                "value": t.value,
                "params": t.params,
            }
            for t in study.trials
        ],
    }
    (args.out_dir / "optuna_study.json").write_text(
        json.dumps(study_report, indent=2), encoding="utf-8"
    )
    print("\nFinal best run logged to MLflow:")
    print(json.dumps(final_res, indent=2))


if __name__ == "__main__":
    main()
