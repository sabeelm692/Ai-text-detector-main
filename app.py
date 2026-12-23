"""Streamlit demo UI for Project 3: AIGuard (PyTorch + MLflow + Optuna)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from predict import load_mlflow_bundle, predict_text

PROJECT_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = PROJECT_DIR / "artifacts"

SAMPLES = {
    "Select a sample...": "",
    "Sample A — Structured Frontier-AI Style": (
        "Artificial intelligence has fundamentally reshaped modern software engineering "
        "by accelerating routine implementation while elevating the importance of system "
        "architecture and verification. Across contemporary organizations, automated tools "
        "assist developers with drafting boilerplate, summarizing technical specifications, "
        "and identifying subtle defects early in the lifecycle. Nevertheless, careful human "
        "oversight remains essential. Engineers must evaluate edge cases, maintain clear "
        "security boundaries, and verify that generated components integrate coherently "
        "within larger distributed systems."
    ),
    "Sample B — Natural Human Technical Note": (
        "Tried moving the PyTorch checkpoint from Kaggle back to my laptop today and hit an "
        "annoying path mismatch in MLflow meta.yaml—every artifact_uri was still pointing at "
        "/kaggle/working instead of the local folder. Once we normalized those URIs back to "
        "the local mlruns path, mlflow.pytorch.load_model worked right away. Still need to test "
        "whether Optuna picked dropout 0.3 or 0.4 on the unseen reviews split."
    ),
}

st.set_page_config(page_title="AIGuard — PyTorch + MLflow AI Text Detector", layout="wide")
st.title("AIGuard — AI vs. Human Text Detector")
st.caption("PyTorch Hybrid TextCNN + Stylometry | Tuned with Optuna | Logged & Loaded via MLflow")


@st.cache_resource
def get_bundle():
    return load_mlflow_bundle(None)


try:
    model, word2idx, scaler, run_id = get_bundle()
except Exception as exc:
    st.error(f"Could not load MLflow PyTorch model: {exc}")
    st.info("Run `python train.py --quick` or copy Kaggle `mlruns/` + `artifacts/` first.")
    st.stop()

tab_detect, tab_eval, tab_viva = st.tabs(
    ["Live Text Detector", "Evaluation & Overfitting Curve", "Optuna & Architecture"]
)

with tab_detect:
    choice = st.selectbox("Optional sample text", list(SAMPLES.keys()))
    default_txt = SAMPLES[choice] if choice != "Select a sample..." else ""
    user_text = st.text_area(
        "Paste English prose to analyze (essays, articles, reviews, posts):",
        value=default_txt,
        height=210,
        placeholder="Paste at least 2-3 sentences (20+ words) for reliable stylometry + CNN scoring...",
    )

    if st.button("Analyze Text", type="primary"):
        if len(user_text.strip()) < 30:
            st.warning("Please enter at least 30 characters of text.")
        else:
            res = predict_text(user_text, model, word2idx, scaler)
            prob_ai = float(res["prob_ai"])
            col1, col2, col3 = st.columns(3)
            col1.metric("Prediction", str(res["label"]))
            col2.metric("AI Probability", f"{prob_ai * 100:.1f}%")
            col3.metric("Human Probability", f"{(1.0 - prob_ai) * 100:.1f}%")
            st.progress(min(max(prob_ai, 0.0), 1.0))

            st.subheader("Stylometric & Burstiness Signals")
            style_df = pd.DataFrame(
                [{"Feature": k, "Value": round(float(v), 4)} for k, v in res["stylometry"].items()]
            )
            st.dataframe(style_df, use_container_width=True, hide_index=True)

with tab_eval:
    st.markdown(f"**Loaded MLflow Run ID:** `{run_id}`")
    summary_path = ARTIFACTS_DIR / "eval_summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        m = summary.get("metrics", {})
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Test Accuracy", f"{m.get('test_accuracy', 0):.3f}")
        c2.metric("Test F1", f"{m.get('test_f1', 0):.3f}")
        c3.metric("Test ROC-AUC", f"{m.get('test_roc_auc', 0):.3f}")
        c4.metric("Best Epoch", f"{int(m.get('best_epoch', 0))}")
        c5.metric(
            "Unseen LLM Acc",
            f"{m.get('unseen_accuracy', 0):.3f}" if "unseen_accuracy" in m else "N/A",
        )

    img_col1, img_col2 = st.columns(2)
    loss_img = ARTIFACTS_DIR / "loss_curve.png"
    cm_img = ARTIFACTS_DIR / "confusion_matrix.png"
    gen_img = ARTIFACTS_DIR / "generator_accuracy.png"

    if loss_img.exists():
        img_col1.image(str(loss_img), caption="Train vs Val Loss (Overfitting Check)")
    if cm_img.exists():
        img_col2.image(str(cm_img), caption="Held-out Test Confusion Matrix")
    if gen_img.exists():
        st.image(str(gen_img), caption="Accuracy by Generator / Dataset Family")

with tab_viva:
    st.subheader("SimpleHybridTextCNN Tensor Shapes")
    st.code(
        """token_ids   : (B, 256)    -> Embedding(V, E, pad=0) -> (B, 256, E)
permute     : (B, E, 256) -> Conv1d(E, F, k=3|5) + ReLU -> (B, F, 256)
amax(dim=2) : (B, F)      [Global Max Pooling across sequence]
style_feats : (B, 8)      -> Linear(8, 16) + ReLU     -> (B, 16)
concat      : (B, F+16)   -> Dropout(p) -> Linear(F+16, 1) -> (B,) logits
Loss        : nn.BCEWithLogitsLoss() (sigmoid + binary cross-entropy)""",
        language="text",
    )

    optuna_path = ARTIFACTS_DIR / "optuna_study.json"
    if optuna_path.exists():
        study = json.loads(optuna_path.read_text(encoding="utf-8"))
        st.subheader(
            f"Optuna Best Trial #{study.get('best_trial_number')} "
            f"(Val F1 = {study.get('best_val_f1_during_tuning', 0):.4f})"
        )
        st.json(study.get("best_params", {}))
        trials = study.get("trials", [])
        if trials:
            rows = [{"trial": t["number"], "val_f1": t["value"], **t["params"]} for t in trials]
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
