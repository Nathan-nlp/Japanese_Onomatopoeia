#!/usr/bin/env python3
"""Run text-only and text+phonology probes on Model A's exact held-out splits.

The character model is a small control. The Japanese BERT option extracts frozen
word representations; only the Ridge prediction heads are trained on ratings.
All outputs remain provisional until ideophone families are confirmed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
LABELS = [
    "visual_mean", "auditory_mean", "haptic_mean", "olfactory_mean",
    "gustatory_mean", "interoceptive_mean",
]
PHONOLOGY = [
    "feature_mora_count", "feature_full_reduplication",
    "feature_sokuon_count", "feature_moraic_n_count",
    "feature_long_mark_count", "feature_voiced_obstruent_mora_count",
    "feature_p_series_mora_count", "feature_vowel_a_mora_count",
    "feature_vowel_i_mora_count", "feature_vowel_u_mora_count",
    "feature_vowel_e_mora_count", "feature_vowel_o_mora_count",
]
ALPHAS = np.logspace(-4, 4, 9)
MODEL_ID = "tohoku-nlp/bert-base-japanese-char-v2"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--encoder", choices=["char", "bert"], required=True)
    p.add_argument("--text-column", choices=["reading_kana", "word_japanese"],
                   default="reading_kana")
    p.add_argument("--model-id", default=MODEL_ID)
    p.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"],
                   default="auto")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--quick", action="store_true",
                   help="Check only two support seeds; output is never a research result")
    return p.parse_args()


def load_splits(quick: bool) -> tuple[pd.DataFrame, list[dict]]:
    data = pd.read_csv(ROOT / "data/processed/japanese_sensory_modeling.csv")
    data = data.loc[data.use_in_primary_analysis.eq(1)].copy()
    if len(data) != 504 or data.word_id.nunique() != 504:
        raise ValueError("Expected 504 unique words in primary analysis")
    if data[LABELS + PHONOLOGY + ["reading_kana", "word_japanese"]].isna().any().any():
        raise ValueError("Missing model input or sensory rating")
    if data.is_ideophone.eq(0).sum() != 396 or data.is_ideophone.eq(1).sum() != 108:
        raise ValueError("Expected 396 ordinary words and 108 ideophones")

    targets = data.loc[data.is_ideophone.eq(1)]
    confirmed = (
        targets.family_id.notna().all()
        and targets.family_review_status.eq("confirmed").all()
        and "outer_fold_final" in targets
        and targets.outer_fold_final.notna().all()
    )
    family = "family_id" if confirmed else "family_candidate_key"
    fold = "outer_fold_final" if confirmed else "outer_fold_provisional"
    status = "final_confirmed_families" if confirmed else "provisional_candidate_families"
    if set(targets[fold].astype(int)) != {1, 2, 3}:
        raise ValueError("Expected three held-out folds")
    if targets.groupby(family)[fold].nunique().max() != 1:
        raise ValueError("A family appears in multiple test folds")

    supports = pd.read_csv(ROOT / "results/model_a_support_samples.csv")
    if supports.analysis_status.nunique() != 1 or supports.analysis_status.iloc[0] != status:
        raise ValueError("Model A support file has a different family-review status; rerun A")
    specs = []
    ordinary = data.loc[data.is_ideophone.eq(0)]
    all_ids = set(data.word_id)
    for test_fold in [1, 2, 3]:
        test = targets.loc[targets[fold].astype(int).eq(test_fold)]
        train_pool = targets.loc[~targets[fold].astype(int).eq(test_fold)]
        for size in [0, 16, 32]:
            rows = supports.loc[
                supports.test_fold.eq(test_fold) & supports.support_size.eq(size)
            ]
            seeds = [0] if size == 0 else sorted(rows.seed.unique())
            if size and len(seeds) != 20:
                raise ValueError("Expected 20 Model A support seeds")
            if quick and size:
                seeds = seeds[:2]
            for seed in seeds:
                split_id = f"fold{test_fold}_n{size}_seed{seed}"
                support_ids = rows.loc[rows.seed.eq(seed)].sort_values(
                    "support_rank"
                ).word_id.tolist()
                if len(support_ids) != size or len(set(support_ids)) != size:
                    raise ValueError(f"Invalid support list in {split_id}")
                if not set(support_ids) <= set(train_pool.word_id):
                    raise ValueError(f"Support/test overlap in {split_id}")
                support = data.loc[data.word_id.isin(support_ids)]
                if support[family].nunique() != size:
                    raise ValueError(f"Support families overlap in {split_id}")
                if not set(support[family]).isdisjoint(set(test[family])):
                    raise ValueError(f"Family leakage in {split_id}")
                train = pd.concat([ordinary, support], ignore_index=True)
                if not set(train.word_id) <= all_ids or set(train.word_id) & set(test.word_id):
                    raise ValueError(f"Word leakage in {split_id}")
                specs.append(dict(
                    split_id=split_id, test_fold=test_fold, support_size=size,
                    seed=seed, train=train, test=test, family=family, status=status,
                ))
    return data, specs


def bert_features(data: pd.DataFrame, column: str, model_id: str,
                  device_name: str, batch_size: int) -> pd.DataFrame:
    try:
        import torch
        from transformers import AutoModel, AutoTokenizer
    except ImportError as exc:
        raise SystemExit(
            "Install the optional BERT dependencies: "
            "pip install -r requirements-bert.txt"
        ) from exc
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else (
            "mps" if torch.backends.mps.is_available() else "cpu"
        )
    texts = data[column].astype(str).tolist()
    digest = hashlib.sha256(json.dumps(
        [model_id, column, texts], ensure_ascii=False
    ).encode()).hexdigest()[:16]
    cache_dir = ROOT / "data/derived"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = cache_dir / f"bert_{digest}.npz"
    if cache.exists():
        z = np.load(cache)
        if z["word_ids"].tolist() != data.word_id.tolist():
            raise ValueError("Embedding cache word order does not match data")
        matrix = z["embeddings"]
    else:
        print(f"Encoding {len(texts)} words with {model_id} on {device_name}")
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModel.from_pretrained(model_id).to(device_name).eval()
        batches = []
        for start in range(0, len(texts), batch_size):
            enc = tokenizer(
                texts[start:start + batch_size], return_tensors="pt",
                padding=True, truncation=True, max_length=64,
                return_special_tokens_mask=True,
            )
            special = enc.pop("special_tokens_mask").to(device_name)
            enc = {key: value.to(device_name) for key, value in enc.items()}
            with torch.inference_mode():
                hidden = model(**enc).last_hidden_state
                mask = enc["attention_mask"] * (1 - special)
                if (mask.sum(dim=1) == 0).any():
                    raise ValueError("A word produced no non-special tokens")
                pooled = (hidden * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(
                    dim=1, keepdim=True
                )
                batches.append(pooled.cpu().numpy())
        matrix = np.vstack(batches)
        np.savez_compressed(cache, word_ids=data.word_id.to_numpy(),
                            embeddings=matrix)
    if not np.isfinite(matrix).all():
        raise ValueError("Non-finite BERT embedding")
    return pd.DataFrame(matrix, index=data.word_id,
                        columns=[f"bert_{i:03d}" for i in range(matrix.shape[1])])


def fit_predict(spec: dict, model_name: str, text_column: str,
                bert: pd.DataFrame | None, quick: bool) -> tuple[np.ndarray, list]:
    train, test = spec["train"], spec["test"]
    groups = train[spec["family"]].fillna(train.word_id).astype(str)
    cv = GroupKFold(n_splits=3)
    alphas = ALPHAS[[0, 4, 8]] if quick else ALPHAS
    if bert is None:
        x_train, x_test = train[text_column].astype(str), test[text_column].astype(str)
        def pipeline():
            return Pipeline([
                ("tfidf", TfidfVectorizer(analyzer="char", ngram_range=(1, 3))),
                ("ridge", Ridge(solver="lsqr")),
            ])
    else:
        x_train = bert.loc[train.word_id].to_numpy()
        x_test = bert.loc[test.word_id].to_numpy()
        if model_name.endswith("_plus_phonology"):
            x_train = np.hstack([x_train, train[PHONOLOGY].to_numpy(float)])
            x_test = np.hstack([x_test, test[PHONOLOGY].to_numpy(float)])
        def pipeline():
            return Pipeline([
                ("scale", StandardScaler()),
                ("ridge", Ridge(solver="lsqr")),
            ])
    predictions = np.empty((len(test), len(LABELS)))
    tuning = []
    for j, label in enumerate(LABELS):
        search = GridSearchCV(
            pipeline(), {"ridge__alpha": alphas}, scoring="neg_mean_absolute_error",
            cv=cv, n_jobs=1,
        )
        search.fit(x_train, train[label], groups=groups)
        predictions[:, j] = search.predict(x_test)
        tuning.append(dict(
            dimension=label.removesuffix("_mean"),
            best_alpha=float(search.best_params_["ridge__alpha"]),
            inner_cv_mae=float(-search.best_score_),
        ))
    return predictions, tuning


def main() -> None:
    args = parse_args()
    if args.batch_size < 1:
        raise ValueError("batch size must be positive")
    data, specs = load_splits(args.quick)
    bert = None
    names = ["char_tfidf_ridge"] if args.encoder == "char" else [
        "bert_ridge", "bert_ridge_plus_phonology"
    ]
    if args.encoder == "bert":
        bert = bert_features(data, args.text_column, args.model_id,
                             args.device, args.batch_size)
    prediction_rows, metric_rows = [], []
    for n, spec in enumerate(specs, start=1):
        test = spec["test"]
        y_true = test[LABELS].to_numpy(float)
        for name in names:
            y_pred, tuning = fit_predict(spec, name, args.text_column, bert, args.quick)
            for j, label in enumerate(LABELS):
                dimension = label.removesuffix("_mean")
                corr = spearmanr(y_true[:, j], y_pred[:, j]).statistic
                metric_rows.append(dict(
                    analysis_status=spec["status"], split_id=spec["split_id"],
                    test_fold=spec["test_fold"], support_size=spec["support_size"],
                    seed=spec["seed"], model=name, dimension=dimension,
                    mae=float(mean_absolute_error(y_true[:, j], y_pred[:, j])),
                    spearman=float(corr) if np.isfinite(corr) else np.nan,
                    best_alpha=tuning[j]["best_alpha"],
                    inner_cv_mae=tuning[j]["inner_cv_mae"],
                ))
                for k, (_, item) in enumerate(test.iterrows()):
                    prediction_rows.append(dict(
                        analysis_status=spec["status"], split_id=spec["split_id"],
                        test_fold=spec["test_fold"], support_size=spec["support_size"],
                        seed=spec["seed"], model=name, word_id=item.word_id,
                        word_japanese=item.word_japanese,
                        evaluation_family=item[spec["family"]],
                        dimension=dimension, y_true=float(y_true[k, j]),
                        y_pred=float(y_pred[k, j]),
                        absolute_error=float(abs(y_true[k, j] - y_pred[k, j])),
                    ))
        print(f"{n}/{len(specs)} {spec['split_id']}", flush=True)
    output = ROOT / "results"
    suffix = f"{args.encoder}_{args.text_column}" + ("_QUICK" if args.quick else "")
    pd.DataFrame(prediction_rows).to_csv(output / f"model_bc_{suffix}_predictions.csv",
                                         index=False)
    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(output / f"model_bc_{suffix}_run_metrics.csv", index=False)
    print(metrics.groupby(["model", "support_size"]).mae.mean().round(4))
    print(f"Saved {len(prediction_rows)} predictions; status: {specs[0]['status']}")


if __name__ == "__main__":
    main()
