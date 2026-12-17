#!/usr/bin/env python3
"""Compare text probes with Model A using paired candidate-family errors."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
REFERENCE_MODELS = ["mean_baseline", "ridge_phonology_full"]


def family_errors(frame: pd.DataFrame) -> pd.DataFrame:
    # A word appears in 20 support selections. Average it before family inference.
    item = frame.groupby(
        ["model", "support_size", "word_id", "evaluation_family", "dimension"],
        as_index=False,
    ).absolute_error.mean()
    family_dim = item.groupby(
        ["model", "support_size", "evaluation_family", "dimension"],
        as_index=False,
    ).absolute_error.mean()
    return family_dim.groupby(
        ["model", "support_size", "evaluation_family"],
        as_index=False,
    ).absolute_error.mean()


def sign_flip_p(differences: np.ndarray, seed: int, n: int = 10000) -> float:
    rng = np.random.default_rng(seed)
    observed = abs(differences.mean())
    count = 0
    for start in range(0, n, 1000):
        draws = min(1000, n - start)
        signs = rng.choice([-1, 1], size=(draws, len(differences)))
        count += int((abs((signs * differences).mean(axis=1)) >= observed).sum())
    return (count + 1) / (n + 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--predictions", default="results/model_bc_char_reading_kana_predictions.csv",
        help="Prediction CSV produced by run_text_models.py",
    )
    args = parser.parse_args()
    prediction_path = Path(args.predictions)
    if not prediction_path.is_absolute():
        prediction_path = ROOT / prediction_path
    if "_QUICK" in prediction_path.name:
        raise ValueError("Quick-check outputs are not comparable research results")
    a = pd.read_csv(RESULTS / "model_a_predictions.csv")
    b = pd.read_csv(prediction_path)
    a = a[a.model.isin(REFERENCE_MODELS)]
    new_models = sorted(b.model.unique())
    if set(a.analysis_status) != set(b.analysis_status):
        raise ValueError("Family status differs between Model A and character baseline")
    char_path = RESULTS / "model_bc_char_reading_kana_predictions.csv"
    if "char_tfidf_ridge" not in new_models and char_path.exists():
        char = pd.read_csv(char_path)
        if set(char.analysis_status) != set(b.analysis_status):
            raise ValueError("Character baseline has a different family-review status")
        a = pd.concat([a, char], ignore_index=True)
    keys = ["split_id", "word_id", "dimension"]
    ref = a[a.model.eq("mean_baseline")][keys]
    for model in sorted(set(a.model) | set(new_models)):
        if model == "mean_baseline":
            continue
        source = b if model in new_models else a
        new = source[source.model.eq(model)][keys]
        if not ref.sort_values(keys).reset_index(drop=True).equals(
            new.sort_values(keys).reset_index(drop=True)
        ):
            raise ValueError(f"Model A and {model} used different test cases")
    errors = family_errors(pd.concat([a, b], ignore_index=True))
    models = REFERENCE_MODELS + sorted(set(a.model) - set(REFERENCE_MODELS)) + new_models
    output = []
    for size in [0, 16, 32]:
        table = errors[errors.support_size.eq(size)].pivot(
            index="evaluation_family", columns="model", values="absolute_error"
        ).dropna()
        for model in models:
            values = table[model].to_numpy()
            rng = np.random.default_rng(20261217 + size + models.index(model))
            draws = rng.choice(values, size=(2000, len(values)), replace=True).mean(axis=1)
            output.append(dict(
                analysis_status=b.analysis_status.iloc[0], support_size=size,
                model=model, comparison="model_mae", n_families=len(table),
                mae_or_delta=float(values.mean()),
                ci95_low=float(np.quantile(draws, .025)),
                ci95_high=float(np.quantile(draws, .975)),
                p_value=np.nan,
            ))
        for model in new_models:
            for other in models:
                if model == other:
                    continue
                diff = (table[model] - table[other]).to_numpy()
                rng = np.random.default_rng(
                    20261317 + size + models.index(model) * 10 + models.index(other)
                )
                draws = rng.choice(diff, size=(2000, len(diff)), replace=True).mean(axis=1)
                output.append(dict(
                    analysis_status=b.analysis_status.iloc[0], support_size=size,
                    model=model, comparison=f"{model}_minus_{other}",
                    n_families=len(table), mae_or_delta=float(diff.mean()),
                    ci95_low=float(np.quantile(draws, .025)),
                    ci95_high=float(np.quantile(draws, .975)),
                    p_value=sign_flip_p(
                        diff, 20261417 + size + models.index(model) * 10
                        + models.index(other)
                    ),
                ))
    result = pd.DataFrame(output)
    output_path = RESULTS / (
        prediction_path.stem.removesuffix("_predictions") + "_comparison.csv"
    )
    result.to_csv(output_path, index=False)
    print(f"Saved {output_path}")
    print(result.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
