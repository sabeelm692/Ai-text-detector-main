"""Build Kaggle GPU notebook (aiguard-v1-trainer.ipynb) and kernel-metadata.json."""

from __future__ import annotations

import json
from pathlib import Path

NOTEBOOK_DIR = Path(__file__).resolve().parent


def make_code_cell(src: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in src.strip("\n").splitlines()],
    }


def make_md_cell(src: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in src.strip("\n").splitlines()],
    }


def main() -> None:
    cells = [
        make_md_cell(
            "# AIGuard (Project 3): PyTorch + Optuna + MLflow Training on Kaggle GPU\n"
            "Trains `SimpleHybridTextCNN` (Word CNN + 8 Stylometric/Burstiness Features) "
            "on fresh 2025-2026 Frontier LLM vs Human datasets."
        ),
        make_code_cell(
            "!pip install -q mlflow optuna\n"
            "import shutil, subprocess, torch\n"
            "from pathlib import Path\n\n"
            "print('CUDA available:', torch.cuda.is_available())\n"
            "if torch.cuda.is_available():\n"
            "    print('GPU:', torch.cuda.get_device_name(0))\n\n"
            "candidates = [\n"
            "    Path('/kaggle/input/aiguard-v1-clean-data'),\n"
            "    Path('/kaggle/input/datasets/ambcnd/aiguard-v1-clean-data'),\n"
            "]\n"
            "DATA_ROOT = next((p for p in candidates if p.exists()), None)\n"
            "assert DATA_ROOT is not None, f'Dataset not found in {candidates}'\n"
            "print('Using DATA_ROOT:', DATA_ROOT)\n\n"
            "WORK = Path('/kaggle/working/aiguard_work')\n"
            "if WORK.exists():\n"
            "    shutil.rmtree(WORK)\n"
            "WORK.mkdir(parents=True)\n"
            "DATA_DIR = next((p for p in [DATA_ROOT / 'clean', DATA_ROOT] if (p / 'train.parquet').exists()), None)\n"
            "CODE_DIR = next((p for p in [DATA_ROOT / 'code', DATA_ROOT] if (p / 'train.py').exists()), None)\n"
            "SRC_DIR = next((p for p in [CODE_DIR / 'src', DATA_ROOT / 'src', CODE_DIR] if p is not None and (p / 'model.py').exists()), None)\n"
            "assert DATA_DIR is not None and CODE_DIR is not None and SRC_DIR is not None, list(DATA_ROOT.rglob('*'))[:25]\n"
            "shutil.copytree(SRC_DIR, WORK / 'src')\n"
            "for fname in ['train.py', 'tune.py']:\n"
            "    shutil.copy2(CODE_DIR / fname, WORK / fname)\n"
            "print('Copied code to', WORK, '| DATA_DIR=', DATA_DIR)"
        ),
        make_code_cell(
            "import os, sys, json\n"
            "os.chdir('/kaggle/working/aiguard_work')\n"
            "TRACK_DIR = Path('/kaggle/working')\n"
            "ART_DIR = Path('/kaggle/working/artifacts')\n\n"
            "cmd = [\n"
            "    sys.executable, 'tune.py',\n"
            "    '--data-dir', str(DATA_DIR),\n"
            "    '--out-dir', str(ART_DIR),\n"
            "    '--tracking-dir', str(TRACK_DIR),\n"
            "    '--experiment-name', 'AIGuard-PyTorch',\n"
            "    '--n-trials', '15',\n"
            "    '--trial-epochs', '8',\n"
            "    '--final-epochs', '16',\n"
            "]\n"
            "print('Running:', ' '.join(cmd))\n"
            "res = subprocess.run(cmd, check=True)"
        ),
        make_code_cell(
            "import zipfile\n"
            "from pathlib import Path\n\n"
            "print('Best run ID:', Path('/kaggle/working/artifacts/best_run_id.txt').read_text())\n"
            "print(Path('/kaggle/working/artifacts/eval_summary.json').read_text())\n\n"
            "zip_path = Path('/kaggle/working/aiguard_kaggle_bundle.zip')\n"
            "with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED) as zf:\n"
            "    db = Path('/kaggle/working/mlflow.db')\n"
            "    if db.exists():\n"
            "        zf.write(db, 'mlflow.db')\n"
            "    for folder in [\n"
            "        Path('/kaggle/working/mlruns'),\n"
            "        Path('/kaggle/working/mlartifacts'),\n"
            "        Path('/kaggle/working/artifacts'),\n"
            "    ]:\n"
            "        if folder.exists():\n"
            "            for file_path in folder.rglob('*'):\n"
            "                if file_path.is_file():\n"
            "                    zf.write(file_path, file_path.relative_to('/kaggle/working'))\n"
            "print('Bundle saved:', zip_path, f'({zip_path.stat().st_size / 1e6:.2f} MB)')"
        ),
    ]

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.11.0"},
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }
    nb_path = NOTEBOOK_DIR / "aiguard-v1-trainer.ipynb"
    nb_path.write_text(json.dumps(nb, indent=2), encoding="utf-8")

    meta = {
        "id": "ambcnd/aiguard-v1-trainer-pytorch-optuna-mlflow",
        "title": "AIGuard v1 Trainer (PyTorch + Optuna + MLflow)",
        "code_file": "aiguard-v1-trainer.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": "true",
        "enable_gpu": "true",
        "enable_tpu": "false",
        "enable_internet": "true",
        "dataset_sources": ["ambcnd/aiguard-v1-clean-data"],
        "competition_sources": [],
        "kernel_sources": [],
    }
    (NOTEBOOK_DIR / "kernel-metadata.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    print("Wrote", nb_path, "and kernel-metadata.json")


if __name__ == "__main__":
    main()
