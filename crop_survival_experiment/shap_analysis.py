"""선택 확정 전 검증 자료에서 LightGBM의 클래스별 SHAP을 확인하는 선택 실습.

SHAP은 모델 예측에 대한 설명이며 농약의 인과효과나 적정 투여량이 아니다.
설치: python -m pip install shap
실행: python shap_analysis.py --data-dir data --class-id 1
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from experiment import (
    ExperimentConfig, read_data, split_indices, make_preprocessor,
    make_tree_models, THREECLASS_NAMES,
)


def run(data_dir="data", output_dir="shap_results", class_id=1, n_samples=300):
    config = ExperimentConfig(data_dir=data_dir, models=("lgbm",))
    X, y, _, _ = read_data(data_dir)
    train_idx, val_idx, _ = split_indices(y, config.seed)
    preprocessor = make_preprocessor()
    X_train = preprocessor.fit_transform(X.iloc[train_idx])
    X_val = preprocessor.transform(X.iloc[val_idx])
    model = make_tree_models(config, 3)["LightGBM"]
    model.fit(X_train, y.iloc[train_idx])

    # 설명에 holdout을 쓰지 않는다. 검증 표본 중 고정 난수로 표본을 선택한다.
    rng = np.random.default_rng(config.seed)
    sampled = rng.choice(len(val_idx), min(n_samples, len(val_idx)), replace=False)
    X_explain = X_val[sampled]
    names = preprocessor.get_feature_names_out()
    explainer = shap.TreeExplainer(model)
    values = explainer.shap_values(X_explain)
    position = int(np.flatnonzero(model.classes_ == class_id)[0])
    if isinstance(values, list):
        class_values = values[position]
    else:
        values = np.asarray(values)
        if values.shape != (len(X_explain), X_explain.shape[1], 3):
            raise ValueError(f"Unexpected SHAP output shape: {values.shape}")
        class_values = values[:, :, position]

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(class_values, columns=names).to_csv(out / "class_shap_values.csv", index=False)
    importance = pd.Series(np.abs(class_values).mean(axis=0), index=names).sort_values(ascending=False)
    importance.rename("mean_absolute_shap").to_csv(out / "encoded_feature_importance.csv")
    pd.DataFrame({"train_csv_row_index": val_idx[sampled]}).to_csv(out / "explained_rows.csv", index=False)
    shap.summary_plot(class_values, X_explain, feature_names=names, show=False, max_display=14)
    plt.title(f"LightGBM: {THREECLASS_NAMES[class_id]}")
    plt.tight_layout()
    plt.savefig(out / f"shap_class_{class_id}.png", dpi=160, bbox_inches="tight")
    plt.close()
    (out / "interpretation.txt").write_text(
        f"Explained class: {class_id} = {THREECLASS_NAMES[class_id]}\n"
        "Positive SHAP increases this class's model raw score relative to the baseline.\n"
        "This is not a causal effect or a change in survival probability in percentage points.\n"
        "One-hot features are shown individually; this is not the paper's original plot.\n"
        "Only validation observations were explained; final holdout was not used.\n",
        encoding="utf-8",
    )
    print(importance)
    return importance


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="shap_results")
    parser.add_argument("--class-id", type=int, choices=[0, 1, 2], default=1)
    parser.add_argument("--n-samples", type=int, default=300)
    arguments = parser.parse_args()
    if arguments.n_samples < 1:
        parser.error("--n-samples must be positive")
    run(arguments.data_dir, arguments.output_dir, arguments.class_id, arguments.n_samples)
