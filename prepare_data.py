"""Clean, normalize, deduplicate, and split fresh 2025-2026 Human vs AI datasets."""

from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

PROJECT_DIR = Path(__file__).resolve().parent
RAW_DIR = PROJECT_DIR / "data" / "raw"
CLEAN_DIR = PROJECT_DIR / "data" / "clean"

MIN_CHARS = 80
MAX_CHARS = 4000
MIN_WORDS = 15
SEED = 42

_CODE_OR_LATEX_RE = re.compile(r"```|\\begin\{|\\frac\{|def\s+\w+\(|import\s+\w+|#include\s+<")
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
_MD_HEADING_RE = re.compile(r"(?m)^\s{0,3}#{1,6}\s+")
_MD_BOLD_RE = re.compile(r"\*\*(.+?)\*\*")
_MULTI_NL_RE = re.compile(r"\n{3,}")
_MULTI_SP_RE = re.compile(r"[ \t]{2,}")
_WORD_RE = re.compile(r"[A-Za-z0-9']+")


def clean_prose(text: object) -> str | None:
    """Normalize text and reject code dumps, LaTeX math, or raw scratchpads."""
    if not isinstance(text, str):
        return None
    s = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not s:
        return None

    # Strip explicit <think>...</think> blocks; drop unclosed thinking traces.
    if "</think>" in s.lower():
        idx = s.lower().rfind("</think>")
        s = s[idx + len("</think>") :].strip()
    elif s.lower().lstrip().startswith("<think>"):
        return None

    if s.startswith("The user wants ") or "Key elements to consider:" in s[:250]:
        return None
    if _CODE_OR_LATEX_RE.search(s):
        return None

    # Lightly normalize simple markdown markers to reduce formatting shortcuts.
    s = _MD_HEADING_RE.sub("", s)
    s = _MD_BOLD_RE.sub(r"\1", s)
    s = _MULTI_NL_RE.sub("\n\n", s)
    s = _MULTI_SP_RE.sub(" ", s).strip()

    if len(s) < MIN_CHARS:
        return None
    if len(s) > MAX_CHARS:
        # Trim cleanly at paragraph/sentence boundary before MAX_CHARS
        cut = s[:MAX_CHARS]
        last_nl = cut.rfind("\n\n")
        last_dot = cut.rfind(". ")
        stop = max(last_nl, last_dot + 1 if last_dot > 200 else -1)
        s = (cut[:stop] if stop >= 200 else cut).strip()

    words = _WORD_RE.findall(s)
    if len(words) < MIN_WORDS:
        return None
    return s


def chunk_long_prose(text: str, max_chunks: int = 2, target_len: int = 1600) -> list[str]:
    """Split very long chapters cleanly into paragraph chunks for creative writing."""
    paras = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    chunks: list[str] = []
    buf: list[str] = []
    buf_len = 0
    for p in paras:
        if buf and buf_len + len(p) > target_len:
            chunks.append("\n\n".join(buf))
            if len(chunks) >= max_chunks:
                break
            buf = [p]
            buf_len = len(p)
        else:
            buf.append(p)
            buf_len += len(p) + 2
    if buf and len(chunks) < max_chunks:
        chunks.append("\n\n".join(buf))
    return chunks


def norm_hash(text: str) -> str:
    normed = re.sub(r"\s+", " ", text.lower()).strip()
    return hashlib.sha256(normed.encode("utf-8")).hexdigest()


def _record(
    text: str,
    label: int,
    generator: str,
    source: str,
    group_id: str,
    preset_split: str,
) -> dict[str, object]:
    return {
        "text": text,
        "label": int(label),
        "generator": str(generator),
        "source": str(source),
        "group_id": str(group_id),
        "preset_split": preset_split,
    }


def load_all_sources() -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Parse all downloaded datasets into main pool + unseen frontier test rows."""
    rng = random.Random(SEED)
    main_rows: list[dict[str, object]] = []
    unseen_rows: list[dict[str, object]] = []

    # 1. textsightai_2026 -> UNSEEN TEST ONLY (Claude Opus 5 + Human PMC/Wiki/Lit)
    ts_dir = RAW_DIR / "textsightai_2026"
    for fname, gen, lbl in [
        ("ai_generated_2026-09-29.jsonl", "claude-opus-5", 1),
        ("human_pmc_ccby_nonanglophone.jsonl", "human-pmc-esl", 0),
        ("human_wikipedia_pre2022.jsonl", "human-wiki-pre2022", 0),
        ("human_literature_publicdomain.jsonl", "human-literature", 0),
    ]:
        p = ts_dir / fname
        if not p.exists():
            continue
        lines = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        if lbl == 0 and len(lines) > 60:
            lines = rng.sample(lines, 60)
        for idx, d in enumerate(lines):
            c = clean_prose(d.get("text"))
            if c:
                unseen_rows.append(
                    _record(c, lbl, gen, "textsightai_2026", f"ts:{fname}:{idx}", "unseen")
                )

    # 2. flowerly_reviews_glm test split -> UNSEEN TEST ONLY (GLM reviews vs Human)
    glm_test = RAW_DIR / "flowerly_reviews_glm" / "test-00000-of-00001.parquet"
    if glm_test.exists():
        df = pd.read_parquet(glm_test)
        for lbl_str, lbl_int, gen in [("CG", 1, "glm-reviews"), ("OR", 0, "human-reviews-glm")]:
            sub = df[df["label"] == lbl_str].sample(
                n=min(400, (df["label"] == lbl_str).sum()), random_state=SEED
            )
            for idx, r in sub.iterrows():
                c = clean_prose(r["text_"])
                if c:
                    unseen_rows.append(
                        _record(c, lbl_int, gen, "flowerly_reviews_glm", f"glm:{idx}", "unseen")
                    )

    # 3. teichai_claude_sonnet46 (AI: Claude Sonnet 4.6)
    s46_path = RAW_DIR / "teichai_claude_sonnet46" / "train-00000-of-00001.parquet"
    if s46_path.exists():
        df = pd.read_parquet(s46_path)
        for idx, row in df.iterrows():
            msgs = row["messages"]
            asst = [m.get("content", "") for m in msgs if isinstance(m, dict) and m.get("role") == "assistant"]
            if asst:
                c = clean_prose(asst[-1])
                if c:
                    main_rows.append(
                        _record(c, 1, "claude-sonnet-4.6", "teichai_sonnet46", f"s46:{idx}", "pool")
                    )

    # 4. teichai_gemini25_flash (AI: Gemini 2.5 Flash)
    g25_path = RAW_DIR / "teichai_gemini25_flash" / "gemini-2.5-flash-11000x.jsonl"
    if g25_path.exists():
        for idx, line in enumerate(g25_path.read_text(encoding="utf-8", errors="ignore").splitlines()):
            if not line.strip():
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            asst = [m.get("content", "") for m in d.get("messages", []) if m.get("role") == "assistant"]
            if asst:
                c = clean_prose(asst[-1])
                if c:
                    main_rows.append(
                        _record(c, 1, "gemini-2.5-flash", "teichai_gemini25", f"g25:{idx}", "pool")
                    )

    # 5. crownelius_gemini3_opus45_kimi (AI: Gemini 3 Pro / Opus 4.5 / Kimi K2.5 mix, reasoning prose only)
    cr_path = RAW_DIR / "crownelius_gemini3_opus45_kimi" / "train.parquet"
    if cr_path.exists():
        df = pd.read_parquet(cr_path)
        for idx, row in df.iterrows():
            meta = row["metadata"]
            if not (isinstance(meta, dict) and meta.get("domain") == "reasoning"):
                continue
            msgs = row["messages"]
            asst = [m.get("content", "") for m in msgs if isinstance(m, dict) and m.get("role") == "assistant"]
            if asst:
                c = clean_prose(asst[-1])
                if c:
                    main_rows.append(
                        _record(c, 1, "gemini3-opus45-kimi", "crownelius_mix", f"cr:{idx}", "pool")
                    )

    # 6. crownelius_kimi25_creative (AI: Kimi K2.5 fiction chunks)
    k25_path = RAW_DIR / "crownelius_kimi25_creative" / "train.jsonl"
    if k25_path.exists():
        for idx, line in enumerate(k25_path.read_text(encoding="utf-8", errors="ignore").splitlines()):
            if not line.strip():
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            asst = [m.get("content", "") for m in d.get("messages", []) if m.get("role") == "assistant"]
            if not asst:
                continue
            for chunk in chunk_long_prose(asst[-1], max_chunks=2):
                c = clean_prose(chunk)
                if c:
                    main_rows.append(
                        _record(c, 1, "kimi-k2.5", "crownelius_kimi25", f"k25:{idx}", "pool")
                    )

    # 7. artnitolog_llm_essays (Human + GPT-4o + GPT-4 Turbo + Claude 3 Opus + Llama 3 70B + others)
    art_path = RAW_DIR / "artnitolog_llm_essays" / "train-00000-of-00001.parquet"
    if art_path.exists():
        df = pd.read_parquet(art_path)
        ai_cols = [
            "GPT4 Turbo 2024-04-09",
            "GPT4 Omni",
            "Claude 3 Opus",
            "Llama3 70B",
            "Command R+",
            "YandexGPT 3 Pro",
            "GigaChat Pro",
        ]
        df_sub = df.sample(n=min(1800, len(df)), random_state=SEED)
        for idx, row in df_sub.iterrows():
            gid = f"art:{row['id']}"
            hc = clean_prose(row.get("human"))
            if hc:
                main_rows.append(_record(hc, 0, "human-essays", "artnitolog", gid, "pool"))
            chosen_col = ai_cols[int(idx) % len(ai_cols)]
            ac = clean_prose(row.get(chosen_col))
            if ac:
                main_rows.append(_record(ac, 1, chosen_col, "artnitolog", gid, "pool"))

    # 8. hc3 (Human QA vs ChatGPT across finance, open_qa, medicine, wiki_csai)
    hc3_dir = RAW_DIR / "hc3"
    for fname in ["finance.jsonl", "open_qa.jsonl", "medicine.jsonl", "wiki_csai.jsonl"]:
        p = hc3_dir / fname
        if not p.exists():
            continue
        lines = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        if len(lines) > 1200:
            lines = rng.sample(lines, 1200)
        for idx, d in enumerate(lines):
            gid = f"hc3:{fname}:{idx}"
            if d.get("human_answers"):
                hc = clean_prose(d["human_answers"][0])
                if hc:
                    main_rows.append(_record(hc, 0, "human-hc3", "hc3", gid, "pool"))
            if d.get("chatgpt_answers"):
                ac = clean_prose(d["chatgpt_answers"][0])
                if ac:
                    main_rows.append(_record(ac, 1, "chatgpt-hc3", "hc3", gid, "pool"))

    # 9. poseljacob_tweets_v5 (NOTE: raw label 1 == human, source != 'human' == AI)
    tw_dir = RAW_DIR / "poseljacob_tweets_v5"
    for fname, sp in [("human_vs_ai_train_v5.jsonl", "train"), ("human_vs_ai_eval_v5.jsonl", "test")]:
        p = tw_dir / fname
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            src = str(d.get("source", ""))
            lbl = 0 if src == "human" else 1
            gen = "human-tweets" if lbl == 0 else src
            c = clean_prose(d.get("text"))
            if c:
                main_rows.append(
                    _record(c, lbl, gen, "poseljacob_tweets", f"tw:{d.get('group_id')}", sp)
                )

    # 10. flowerly_reviews (DeepSeek CG=1 vs Human OR=0)
    fl_dir = RAW_DIR / "flowerly_reviews"
    for fname, sp, cap in [
        ("train-00000-of-00001.parquet", "train", 4000),
        ("validation-00000-of-00001.parquet", "val", 700),
        ("test-00000-of-00001.parquet", "test", 700),
    ]:
        p = fl_dir / fname
        if not p.exists():
            continue
        df = pd.read_parquet(p)
        per_class = cap // 2
        for lbl_str, lbl_int, gen in [("CG", 1, "deepseek-reviews"), ("OR", 0, "human-reviews")]:
            sub = df[df["label"] == lbl_str]
            sub = sub.sample(n=min(per_class, len(sub)), random_state=SEED)
            for idx, r in sub.iterrows():
                c = clean_prose(r["text_"])
                if c:
                    main_rows.append(
                        _record(c, lbl_int, gen, "flowerly_reviews", f"fl:{sp}:{idx}", sp)
                    )

    # 11. rasbt_50k (deepseek-v4-flash, qwen3.6, gemini-3.6-flash, kimi-k3, luna-medium, sol-medium vs Human)
    rs_dir = RAW_DIR / "rasbt_50k"
    for fname, sp, cap in [
        ("train-00000-of-00001.parquet", "train", 16000),
        ("validation-00000-of-00001.parquet", "val", 3000),
        ("test-00000-of-00001.parquet", "test", 3000),
    ]:
        p = rs_dir / fname
        if not p.exists():
            continue
        df = pd.read_parquet(p)
        per_class = cap // 2
        for lbl_int in [0, 1]:
            sub = df[df["label"] == lbl_int]
            sub = sub.sample(n=min(per_class, len(sub)), random_state=SEED)
            for idx, r in sub.iterrows():
                c = clean_prose(r["text"])
                if c:
                    gen = "human-rasbt" if lbl_int == 0 else str(r.get("generator_model") or "ai-rasbt")
                    gid = f"rasbt:{r.get('group_id', idx)}"
                    main_rows.append(_record(c, lbl_int, gen, "rasbt_50k", gid, sp))

    return main_rows, unseen_rows


def _balance_binary(df: pd.DataFrame, max_per_class: int | None = None) -> pd.DataFrame:
    """Downsample majority class so Human and AI counts match cleanly."""
    n0 = int((df["label"] == 0).sum())
    n1 = int((df["label"] == 1).sum())
    target = min(n0, n1)
    if max_per_class is not None:
        target = min(target, max_per_class)
    p0 = df[df["label"] == 0].sample(n=target, random_state=SEED)
    p1 = df[df["label"] == 1].sample(n=target, random_state=SEED)
    return pd.concat([p0, p1], ignore_index=True).sample(frac=1.0, random_state=SEED).reset_index(drop=True)


def main() -> None:
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    main_rows, unseen_rows = load_all_sources()
    main_df = pd.DataFrame(main_rows)
    unseen_df = pd.DataFrame(unseen_rows)

    raw_counts = {
        "main_before_dedup": int(len(main_df)),
        "unseen_before_dedup": int(len(unseen_df)),
    }

    # Global dedup on unseen first
    unseen_df["text_hash"] = unseen_df["text"].map(norm_hash)
    unseen_df = unseen_df.drop_duplicates(subset=["text_hash"]).reset_index(drop=True)
    unseen_hashes = set(unseen_df["text_hash"])

    # Global dedup on main_df + drop label conflicts + drop anything present in unseen_df
    main_df["text_hash"] = main_df["text"].map(norm_hash)
    label_nunique = main_df.groupby("text_hash")["label"].nunique()
    conflicted = set(label_nunique[label_nunique > 1].index)
    main_df = main_df[
        ~main_df["text_hash"].isin(conflicted | unseen_hashes)
    ].drop_duplicates(subset=["text_hash"]).reset_index(drop=True)

    # Group check: ensure any group_id with a preset_split doesn't leak across splits
    fixed_df = main_df[main_df["preset_split"].isin(["train", "val", "test"])].copy()
    pool_df = main_df[main_df["preset_split"] == "pool"].copy()

    # Split pool_df 70 / 15 / 15 grouped by group_id
    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=SEED)
    tr_idx, temp_idx = next(gss1.split(pool_df, pool_df["label"], pool_df["group_id"]))
    pool_train = pool_df.iloc[tr_idx].assign(split="train")
    pool_temp = pool_df.iloc[temp_idx]

    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=SEED)
    va_idx, te_idx = next(gss2.split(pool_temp, pool_temp["label"], pool_temp["group_id"]))
    pool_val = pool_temp.iloc[va_idx].assign(split="val")
    pool_test = pool_temp.iloc[te_idx].assign(split="test")

    fixed_df["split"] = fixed_df["preset_split"]
    all_df = pd.concat([fixed_df, pool_train, pool_val, pool_test], ignore_index=True)

    # Remove any cross-split group collision (defensive)
    train_groups = set(all_df.loc[all_df["split"] == "train", "group_id"])
    val_df = all_df[(all_df["split"] == "val") & (~all_df["group_id"].isin(train_groups))]
    val_groups = set(val_df["group_id"])
    test_df = all_df[(all_df["split"] == "test") & (~all_df["group_id"].isin(train_groups | val_groups))]
    train_df = all_df[all_df["split"] == "train"]

    # Balance each split 50/50 Human vs AI
    train_bal = _balance_binary(train_df, max_per_class=14000)
    val_bal = _balance_binary(val_df, max_per_class=3000)
    test_bal = _balance_binary(test_df, max_per_class=3000)
    unseen_bal = unseen_df.copy()

    cols = ["text", "label", "generator", "source", "group_id", "text_hash"]
    train_bal[cols].to_parquet(CLEAN_DIR / "train.parquet", index=False)
    val_bal[cols].to_parquet(CLEAN_DIR / "val.parquet", index=False)
    test_bal[cols].to_parquet(CLEAN_DIR / "test.parquet", index=False)
    unseen_bal[cols].to_parquet(CLEAN_DIR / "test_unseen_llm.parquet", index=False)

    summary = {
        **raw_counts,
        "conflicted_hashes_dropped": len(conflicted),
        "splits": {
            "train": {"rows": int(len(train_bal)), "ai": int((train_bal["label"] == 1).sum()), "human": int((train_bal["label"] == 0).sum())},
            "val": {"rows": int(len(val_bal)), "ai": int((val_bal["label"] == 1).sum()), "human": int((val_bal["label"] == 0).sum())},
            "test": {"rows": int(len(test_bal)), "ai": int((test_bal["label"] == 1).sum()), "human": int((test_bal["label"] == 0).sum())},
            "test_unseen_llm": {"rows": int(len(unseen_bal)), "ai": int((unseen_bal["label"] == 1).sum()), "human": int((unseen_bal["label"] == 0).sum())},
        },
        "train_generators": train_bal["generator"].value_counts().to_dict(),
        "unseen_generators": unseen_bal["generator"].value_counts().to_dict(),
    }
    (CLEAN_DIR / "cleaning_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
