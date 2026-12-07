"""Sizintisiz SMOTE karsilastirma deneyi birim ve entegrasyon testleri."""

import json
from pathlib import Path

from imblearn.pipeline import Pipeline as ImbPipeline

from src.data_prep import create_train_test_split, load_raw_data, split_features_target
from src.models import get_model_specs
from src.smote_experiment import (
    build_smote_param_grid,
    build_smote_pipeline,
    run_smote_experiment,
)


def test_smote_pipeline_is_leakage_free_and_preserves_test_size() -> None:
    df = load_raw_data()
    X, y = split_features_target(df)
    X_train, X_test, y_train, _ = create_train_test_split(X, y)

    lr_spec = next(s for s in get_model_specs() if s.key == "logistic_regression")
    pipe = build_smote_pipeline(lr_spec, sampling_strategy=0.25)
    assert isinstance(pipe, ImbPipeline)
    assert [name for name, _ in pipe.steps] == ["preprocessor", "smote", "classifier"]

    grid = build_smote_param_grid(lr_spec)
    assert "smote__sampling_strategy" in grid
    assert grid["classifier__class_weight"] == [None]

    pipe.fit(X_train, y_train)
    # Test seti boyutu degismemeli; predict_proba yalniz transform + classifier calistirir
    probs = pipe.predict_proba(X_test)
    assert probs.shape == (len(X_test), 2)
    assert (probs >= 0.0).all() and (probs <= 1.0).all()


def test_run_smote_experiment_generates_comparison_artifacts(tmp_path: Path) -> None:
    payload = run_smote_experiment(artifacts_dir=tmp_path)
    assert len(payload["comparisons"]) == 4
    assert payload["smote_champion_key"] in {c["key"] for c in payload["comparisons"]}

    json_path = tmp_path / "smote_comparison.json"
    plot_path = tmp_path / "plots" / "smote_comparison.png"
    assert json_path.exists()
    assert plot_path.exists()

    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert loaded["smote_champion_key"] == payload["smote_champion_key"]
    for item in loaded["comparisons"]:
        assert 0.0 <= item["with_smote"]["f1"] <= 1.0
        assert 0.0 <= item["with_smote"]["roc_auc"] <= 1.0
