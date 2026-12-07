"""Sizintisiz SMOTE karsilastirma deneyi (imblearn.pipeline.Pipeline icinde CV)."""

import json
from pathlib import Path
import time
from typing import Any

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from src.config import (
    ARTIFACTS_DIR,
    CV_FOLDS,
    METRICS_PATH,
    PRIMARY_METRIC,
    RANDOM_STATE,
    RAW_DATA_PATH,
)
from src.data_prep import (
    build_preprocessor,
    create_train_test_split,
    load_raw_data,
    split_features_target,
)
from src.evaluate import evaluate_model_on_test, select_champion
from src.models import ModelSpec, get_model_specs
from src.trainer import TrainedModelResult, build_cv_splitter

SMOTE_COMPARISON_PATH = ARTIFACTS_DIR / "smote_comparison.json"
SMOTE_STRATEGIES = [0.25, 1.0]


def build_smote_pipeline(
    spec: ModelSpec,
    sampling_strategy: float = 0.25,
    random_state: int = RANDOM_STATE,
) -> ImbPipeline:
    """SMOTE adimini yalniz egitim katmanlarina uygulayan sizintisiz Pipeline kurar."""
    return ImbPipeline(
        steps=[
            ("preprocessor", build_preprocessor(scale_numeric=spec.scale_numeric)),
            (
                "smote",
                SMOTE(
                    sampling_strategy=sampling_strategy,
                    random_state=random_state,
                ),
            ),
            ("classifier", clone(spec.estimator)),
        ]
    )


def build_smote_param_grid(spec: ModelSpec) -> dict[str, list[Any]]:
    """SMOTE aktifken class_weight cift agirliklandirmasini kaldirip oran aramasi ekler."""
    grid: dict[str, list[Any]] = {"smote__sampling_strategy": list(SMOTE_STRATEGIES)}
    for key, values in spec.param_grid.items():
        if key.endswith("class_weight"):
            grid[key] = [None]
        elif spec.key == "mlp_classifier" and key == "classifier__alpha":
            grid[key] = [0.001, 0.01]
        elif spec.key == "mlp_classifier" and key == "classifier__learning_rate_init":
            grid[key] = [0.005]
        else:
            grid[key] = list(values)
    return grid


def train_and_tune_with_smote(
    spec: ModelSpec,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: StratifiedKFold | None = None,
    scoring: str = PRIMARY_METRIC,
) -> TrainedModelResult:
    """Ortak 5-katli CV icinde yalniz egitim katmanina SMOTE uygulayarak model ayarlar."""
    cv_splitter = cv or build_cv_splitter()
    pipeline = build_smote_pipeline(spec)
    param_grid = build_smote_param_grid(spec)

    start = time.perf_counter()
    search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        cv=cv_splitter,
        scoring=scoring,
        refit=True,
        return_train_score=True,
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    elapsed = time.perf_counter() - start

    best_idx = int(search.best_index_)
    cv_results = search.cv_results_
    return TrainedModelResult(
        spec=spec,
        best_estimator=search.best_estimator_,
        best_params=dict(search.best_params_),
        cv_f1_mean=float(cv_results["mean_test_score"][best_idx]),
        cv_f1_std=float(cv_results["std_test_score"][best_idx]),
        cv_train_f1_mean=float(cv_results["mean_train_score"][best_idx]),
        fit_seconds=round(elapsed, 3),
    )


def _save_smote_comparison_plot(
    comparisons: list[dict[str, Any]],
    output_path: Path,
) -> None:
    """SMOTE'suz ve SMOTE'lu Test F1, Recall ve Precision farklarini gorsellestirir."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    names = [item["display_name"] for item in comparisons]
    x = np.arange(len(names))
    width = 0.34

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.2), sharey=True)
    panels = [
        ("f1", "Test F1-Score"),
        ("recall", "Test Recall (Duyarlılık)"),
        ("precision", "Test Precision (Kesinlik)"),
    ]

    for ax, (metric_key, title) in zip(axes, panels):
        base_vals = [item["without_smote"][metric_key] for item in comparisons]
        smote_vals = [item["with_smote"][metric_key] for item in comparisons]

        bars_base = ax.bar(
            x - width / 2,
            base_vals,
            width=width,
            label="SMOTE'suz (v1.0)",
            color="#0284c7",
        )
        bars_smote = ax.bar(
            x + width / 2,
            smote_vals,
            width=width,
            label="SMOTE'lu (CV İçi)",
            color="#d97706",
            hatch="//",
            edgecolor="#78350f",
            linewidth=0.6,
        )

        for bar, val in [*zip(bars_base, base_vals), *zip(bars_smote, smote_vals)]:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.015,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=18, ha="right", fontsize=8)
        ax.set_ylim(0, 1.12)
        ax.grid(axis="y", linestyle="--", alpha=0.35)

    axes[0].set_ylabel("Skor (0 - 1)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=2, frameon=False)
    fig.suptitle(
        "SMOTE'suz vs. Sızıntısız SMOTE Karşılaştırması (Kilitli %20 Test Kümesi)",
        fontsize=11.5,
        fontweight="bold",
        y=1.08,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_smote_experiment(
    data_path: Path = RAW_DATA_PATH,
    baseline_metrics_path: Path = METRICS_PATH,
    artifacts_dir: Path = ARTIFACTS_DIR,
) -> dict[str, Any]:
    """4 denetimli modeli sızıntısız SMOTE ile egitip mevcut v1.0 sonuclariyla kiyaslar."""
    raw_df = load_raw_data(data_path)
    X, y = split_features_target(raw_df)
    X_train, X_test, y_train, y_test = create_train_test_split(X, y)
    cv = build_cv_splitter(cv_folds=CV_FOLDS, random_state=RANDOM_STATE)

    baseline_by_key: dict[str, dict[str, Any]] = {}
    if baseline_metrics_path.exists():
        baseline_payload = json.loads(baseline_metrics_path.read_text(encoding="utf-8"))
        baseline_by_key = {
            m["key"]: m for m in baseline_payload["models"] if m["key"] != "dummy_baseline"
        }

    smote_evals: list[dict[str, Any]] = []
    comparisons: list[dict[str, Any]] = []

    for spec in get_model_specs():
        trained = train_and_tune_with_smote(spec, X_train, y_train, cv=cv, scoring=PRIMARY_METRIC)
        evaluation = evaluate_model_on_test(trained, X_test, y_test)
        clean_eval = {k: v for k, v in evaluation.items() if k != "_curves"}
        smote_evals.append(clean_eval)

        base_entry = baseline_by_key.get(spec.key)
        base_tm = base_entry["test_metrics"] if base_entry else {}
        base_cv = float(base_entry["cv_f1_mean"]) if base_entry else 0.0
        smote_tm = clean_eval["test_metrics"]

        comparisons.append(
            {
                "key": spec.key,
                "display_name": spec.display_name,
                "owner": spec.owner,
                "best_params_with_smote": clean_eval["best_params"],
                "cv_f1_without_smote": round(base_cv, 4),
                "cv_f1_with_smote": clean_eval["cv_f1_mean"],
                "delta_cv_f1": round(clean_eval["cv_f1_mean"] - base_cv, 4),
                "without_smote": {
                    "f1": float(base_tm.get("f1", 0.0)),
                    "recall": float(base_tm.get("recall", 0.0)),
                    "precision": float(base_tm.get("precision", 0.0)),
                    "roc_auc": float(base_tm.get("roc_auc", 0.0)),
                    "pr_auc": float(base_tm.get("pr_auc", 0.0)),
                },
                "with_smote": {
                    "f1": float(smote_tm["f1"]),
                    "recall": float(smote_tm["recall"]),
                    "precision": float(smote_tm["precision"]),
                    "roc_auc": float(smote_tm["roc_auc"]),
                    "pr_auc": float(smote_tm["pr_auc"]),
                },
                "delta_test_f1": round(float(smote_tm["f1"]) - float(base_tm.get("f1", 0.0)), 4),
                "confusion_matrix_with_smote": clean_eval["confusion_matrix"],
                "fit_seconds": clean_eval["fit_seconds"],
            }
        )

    smote_champion_key = select_champion(smote_evals)
    best_smote_cv = next(m["cv_f1_mean"] for m in smote_evals if m["key"] == smote_champion_key)
    best_base_cv = max((c["cv_f1_without_smote"] for c in comparisons), default=0.0)

    payload = {
        "methodology": (
            "SMOTE yalniz imblearn.pipeline.Pipeline icinde egitim katmanlarina uygulanir; "
            "dogrulama ve kilitli %20 test kumesine sentetik ornek eklenmez."
        ),
        "smote_sampling_strategies_tested": SMOTE_STRATEGIES,
        "smote_champion_key": smote_champion_key,
        "best_cv_f1_without_smote": round(best_base_cv, 4),
        "best_cv_f1_with_smote": round(best_smote_cv, 4),
        "smote_improved_overall_champion_cv_f1": best_smote_cv > best_base_cv,
        "comparisons": comparisons,
    }

    out_json = artifacts_dir / "smote_comparison.json"
    out_plot = artifacts_dir / "plots" / "smote_comparison.png"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    _save_smote_comparison_plot(comparisons, out_plot)
    return payload


def _print_comparison(payload: dict[str, Any]) -> None:
    """SMOTE'suz ve SMOTE'lu sonuclari terminale karsilastirmali tablo olarak basar."""
    print(f"\nSMOTE Sampiyonu (CV F1): {payload['smote_champion_key']}")
    print("-" * 104)
    print(
        f"{'Model':<24} {'CV F1(Baz)':>10} {'CV F1(SMOTE)':>12} {'Δ CV':>8} "
        f"{'Test F1(Baz)':>12} {'Test F1(SM)':>11} {'Recall(SM)':>10} {'Prec(SM)':>9}"
    )
    print("-" * 104)
    for c in payload["comparisons"]:
        print(
            f"{c['display_name']:<24} {c['cv_f1_without_smote']:>10.4f} {c['cv_f1_with_smote']:>12.4f} "
            f"{c['delta_cv_f1']:>+8.4f} {c['without_smote']['f1']:>12.4f} "
            f"{c['with_smote']['f1']:>11.4f} {c['with_smote']['recall']:>10.4f} "
            f"{c['with_smote']['precision']:>9.4f}"
        )


if __name__ == "__main__":
    result = run_smote_experiment()
    _print_comparison(result)
