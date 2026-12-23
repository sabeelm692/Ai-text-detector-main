# Project 3 — AIGuard: PyTorch + MLflow + Optuna AI Text Detector

Detects AI-generated vs. Human-written prose across recent 2025–2026 frontier models (**Gemini 3 Pro, Gemini 2.5 Flash, Claude Opus 5, Claude Opus 4.5, Claude Sonnet 4.6, Claude 3 Opus, GPT-4o, GPT-4 Turbo, DeepSeek, Kimi K2.5, GLM, Llama 3 70B**) and diverse human writing (Wikipedia pre-2022, public-domain literature, PMC articles, essays, reviews, QA, and tweets).

## Architecture (`SimpleHybridTextCNN`)
- **Word branch:** `token_ids (B, 256)` → `Embedding(V, E)` → `permute(0,2,1)` → `Conv1d(E, F, kernel_size=3|5)` + `ReLU` → `GlobalMaxPool` `(B, F)`
- **Stylometry branch:** 8 z-scored features (fit on train only, including sentence burstiness `sent_len_std`, TTR, word length, punctuation rate) → `Linear(8, 16)` + `ReLU` → `(B, 16)`
- **Head:** `cat([text, style])` → `Dropout(p)` → `Linear(F+16, 1)` → raw logits for `nn.BCEWithLogitsLoss()`

## Project Commands (Local CPU Demo & Inspection)
```bash
# Activate project venv
source .venv/bin/activate

# 1. Fast CPU demo (~30s) proving PyTorch trains locally
python train.py --quick

# 2. Live prediction loaded directly from MLflow
python predict.py --text "Paste any paragraph here..."

# 3. Inspect all Optuna trials, curves, and artifacts in MLflow UI
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

# 4. Launch Streamlit app
streamlit run app.py
```
