"""작물 손상 분류 실험: 논문의 공개 설정을 바탕으로 한 재구현.

이 코드는 원저자 코드의 정확한 복제가 아니다. 원문에 없는 분할 방법,
결측값 처리, class 2 처리, 신경망 은닉 크기 등은 아래에 명시한 가정이다.
공개 test.csv에는 정답이 없으므로, 평가는 train.csv 내부 holdout으로 한다.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import importlib.metadata
import json
import os
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    classification_report, confusion_matrix, ConfusionMatrixDisplay,
    f1_score, precision_score, recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


TARGET = "Crop_Damage"
NUMERIC_COLUMNS = [
    "Estimated_Insects_Count", "Number_Doses_Week",
    "Number_Weeks_Used", "Number_Weeks_Quit",
]
CATEGORICAL_COLUMNS = [
    "Crop_Type", "Soil_Type", "Pesticide_Use_Category", "Season",
]
FEATURE_COLUMNS = NUMERIC_COLUMNS + CATEGORICAL_COLUMNS
THREECLASS_NAMES = ["Alive", "Damage: other causes", "Damage: pesticides"]
BINARY_NAMES = ["Alive", "Any damage"]


@dataclass
class ExperimentConfig:
    data_dir: str = "data"
    output_dir: str = "results"
    target_mode: str = "threeclass"
    seed: int = 42
    models: tuple[str, ...] = ("rf", "xgb", "lgbm")
    include_rnn: bool = False
    epochs: int = 50
    batch_size: int = 64
    rnn_units: int = 32
    threads: int = 2


def read_data(data_dir: str | Path, target_mode: str = "threeclass"):
    """읽기 전용으로 CSV를 검사하고 입력 X, 목표 y, 원자료, 감사표를 돌려준다."""
    if target_mode not in {"threeclass", "binary"}:
        raise ValueError("target_mode must be 'threeclass' or 'binary'.")
    data_dir = Path(data_dir)
    train = pd.read_csv(data_dir / "train.csv")
    required = {"ID", TARGET, *FEATURE_COLUMNS}
    missing = required - set(train.columns)
    if missing:
        raise ValueError(f"train.csv is missing columns: {sorted(missing)}")
    if train["ID"].isna().any() or train["ID"].duplicated().any():
        raise ValueError("train.csv ID must be present and unique.")
    if train[TARGET].isna().any() or set(train[TARGET].unique()) != {0, 1, 2}:
        raise ValueError("Original Crop_Damage must contain exactly 0, 1, 2.")
    if not all(pd.api.types.is_numeric_dtype(train[c]) for c in FEATURE_COLUMNS):
        raise ValueError("The eight expected input columns must be numeric-coded.")
    if np.isinf(train[FEATURE_COLUMNS].to_numpy(dtype=float)).any():
        raise ValueError("Input features contain infinity.")
    allowed = {
        "Crop_Type": {0, 1}, "Soil_Type": {0, 1},
        "Pesticide_Use_Category": {1, 2, 3}, "Season": {1, 2, 3},
    }
    for column, values in allowed.items():
        if not set(train[column].dropna().unique()).issubset(values):
            raise ValueError(f"Unexpected category in {column}.")
    y = train[TARGET].astype(int)
    if target_mode == "binary":
        # 별도의 파생 과제: 1과 2를 합쳐 '손상 있음'으로 만든다.
        y = (y != 0).astype(int)
    X = train[FEATURE_COLUMNS].copy()
    audit = {
        "train_shape": list(train.shape),
        "missing_values": {c: int(v) for c, v in train.isna().sum().items()},
        "original_target_counts": {
            str(c): int(v) for c, v in train[TARGET].value_counts().sort_index().items()
        },
        "analysis_target_counts": {
            str(c): int(v) for c, v in y.value_counts().sort_index().items()
        },
        "duplicate_rows_excluding_ID": int(train.drop(columns="ID").duplicated().sum()),
        "duplicate_feature_rows": int(X.duplicated().sum()),
        "feature_groups_with_conflicting_original_labels": int(
            (train.groupby(FEATURE_COLUMNS, dropna=False)[TARGET].nunique() > 1).sum()
        ),
        "duplicates_policy": (
            "Retained: equal measured features do not establish repeated subjects; "
            "no farm/time identifier is available for group validation."
        ),
    }
    test_path = data_dir / "test.csv"
    if test_path.exists():
        test = pd.read_csv(test_path)
        if {"ID", *FEATURE_COLUMNS} - set(test.columns):
            raise ValueError("test.csv is missing expected input columns.")
        if test["ID"].isna().any() or test["ID"].duplicated().any():
            raise ValueError("test.csv ID must be present and unique.")
        if set(train["ID"]) & set(test["ID"]):
            raise ValueError("train and test IDs overlap.")
        audit["public_test_shape"] = list(test.shape)
        audit["public_test_has_target"] = TARGET in test.columns
        audit["public_test_missing_values"] = {
            c: int(v) for c, v in test.isna().sum().items()
        }
    return X, y, train, audit


def split_indices(y: pd.Series, seed: int = 42):
    """층화 무작위 60/20/20 분할. 반환값은 train, validation, holdout 위치."""
    indices = np.arange(len(y))
    train_val, holdout = train_test_split(
        indices, test_size=0.20, stratify=y, random_state=seed,
    )
    train, validation = train_test_split(
        train_val, test_size=0.25, stratify=y.iloc[train_val], random_state=seed,
    )
    assert not (set(train) & set(validation) or set(train) & set(holdout)
                or set(validation) & set(holdout))
    assert len(train) + len(validation) + len(holdout) == len(y)
    return train, validation, holdout


def make_preprocessor():
    """결측값 대체와 스케일링의 통계는 학습 구간에만 fit해야 한다."""
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("numeric", numeric, NUMERIC_COLUMNS),
        ("categorical", categorical, CATEGORICAL_COLUMNS),
    ], remainder="drop")


def make_tree_models(config: ExperimentConfig, n_classes: int):
    """논문 표 2의 트리 설정을 사용한다. 명시되지 않은 값은 라이브러리 기본값."""
    unknown = set(config.models) - {"rf", "xgb", "lgbm"}
    if unknown:
        raise ValueError(f"Unknown tree models: {sorted(unknown)}")
    models = {"Dummy": DummyClassifier(strategy="most_frequent")}
    if "rf" in config.models:
        models["RandomForest"] = RandomForestClassifier(
            n_estimators=100, max_depth=10, n_jobs=config.threads,
            random_state=config.seed,
        )
    if "xgb" in config.models:
        from xgboost import XGBClassifier
        arguments = dict(
            n_estimators=100, max_depth=6, learning_rate=0.1,
            n_jobs=config.threads, random_state=config.seed,
            tree_method="hist", eval_metric="mlogloss" if n_classes > 2 else "logloss",
            objective="multi:softprob" if n_classes > 2 else "binary:logistic",
        )
        if n_classes > 2:
            arguments["num_class"] = n_classes
        models["XGBoost"] = XGBClassifier(**arguments)
    if "lgbm" in config.models:
        from lightgbm import LGBMClassifier
        arguments = dict(
            n_estimators=100, max_depth=6, learning_rate=0.1, num_leaves=31,
            n_jobs=config.threads, random_state=config.seed, verbosity=-1,
            objective="multiclass" if n_classes > 2 else "binary",
            deterministic=True, force_col_wise=True,
        )
        if n_classes > 2:
            arguments["num_class"] = n_classes
        models["LightGBM"] = LGBMClassifier(**arguments)
    return models


def _tensorflow(config: ExperimentConfig):
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    os.environ.setdefault("TF_NUM_INTRAOP_THREADS", str(config.threads))
    os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
    import tensorflow as tf
    try:
        tf.config.threading.set_intra_op_parallelism_threads(config.threads)
        tf.config.threading.set_inter_op_parallelism_threads(1)
    except RuntimeError:
        # 노트북에서 TensorFlow가 이미 초기화된 경우 환경 변경은 할 수 없다.
        pass
    tf.keras.utils.set_random_seed(config.seed)
    tf.config.experimental.enable_op_determinism()
    return tf


def _rnn_dataset(tf, X, y=None, batch_size=64, shuffle=False, seed=42):
    # 한 행은 한 관측치이다. 행 사이를 인위적으로 연결하지 않는다.
    sequence = np.asarray(X, dtype="float32")[:, np.newaxis, :]
    data = sequence if y is None else (sequence, np.asarray(y, dtype="int32"))
    dataset = tf.data.Dataset.from_tensor_slices(data)
    if shuffle:
        dataset = dataset.shuffle(min(len(sequence), 4096), seed=seed)
    dataset = dataset.batch(batch_size)
    options = tf.data.Options()
    options.threading.private_threadpool_size = 1
    options.threading.max_intra_op_parallelism = 1
    options.deterministic = True
    return dataset.with_options(options).prefetch(1)


def train_rnn(kind, X_train, y_train, X_validation, y_validation,
              n_classes: int, config: ExperimentConfig):
    """비시계열 표 데이터를 (관측치, 1 timestep, 특성)으로 넣는 명시적 가정.

이 데이터에 시간순 관측열이 없으므로 장기 시간 의존성의 검증 실험은 아니다.
은닉 유닛 32와 단일 순환층은 논문에 없는 구현 선택이다. 50 epochs의 마지막
모델을 사용하며 early stopping이나 holdout을 통한 epoch 선택을 하지 않는다.
"""
    tf = _tensorflow(config)
    recurrent_layer = {"LSTM": tf.keras.layers.LSTM, "GRU": tf.keras.layers.GRU}[kind]
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(1, X_train.shape[1])),
        recurrent_layer(config.rnn_units, dropout=0.3),
        tf.keras.layers.Dense(n_classes, activation="softmax"),
    ], name=kind.lower())
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy", metrics=["accuracy"],
    )
    training = _rnn_dataset(
        tf, X_train, y_train, config.batch_size, shuffle=True, seed=config.seed,
    )
    validation = _rnn_dataset(tf, X_validation, y_validation, config.batch_size)
    history = model.fit(
        training, validation_data=validation, epochs=config.epochs, verbose=2,
    )
    return model, history.history


def predict_probabilities(model, X, classes, is_rnn=False, config=None):
    if is_rnn:
        tf = _tensorflow(config)
        dataset = _rnn_dataset(tf, X, batch_size=256)
        probabilities = model.predict(dataset, verbose=0)
    else:
        if not np.array_equal(model.classes_, classes):
            raise ValueError("Probability columns do not match target class order.")
        probabilities = model.predict_proba(X)
    probabilities = np.asarray(probabilities)
    if probabilities.shape != (len(X), len(classes)):
        raise ValueError("Unexpected probability matrix shape.")
    if not np.isfinite(probabilities).all() or (probabilities < 0).any():
        raise ValueError("Invalid class probabilities.")
    if not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5):
        raise ValueError("Class probabilities must sum to one.")
    return probabilities


def score_predictions(y_true, probabilities, classes):
    """정수 예측은 분류 지표에, 클래스별 확률은 AUC/AP에 사용한다."""
    predicted = classes[np.argmax(probabilities, axis=1)]
    scores = {
        "accuracy": accuracy_score(y_true, predicted),
        "balanced_accuracy": balanced_accuracy_score(y_true, predicted),
        "precision_weighted": precision_score(y_true, predicted, average="weighted", zero_division=0),
        "recall_weighted": recall_score(y_true, predicted, average="weighted", zero_division=0),
        "f1_weighted": f1_score(y_true, predicted, average="weighted", zero_division=0),
        "f1_macro": f1_score(y_true, predicted, average="macro", zero_division=0),
    }
    if len(classes) == 2:
        scores["auc_binary_damage_positive"] = roc_auc_score(y_true, probabilities[:, 1])
    else:
        scores["auc_ovr_macro"] = roc_auc_score(
            y_true, probabilities, labels=classes, multi_class="ovr", average="macro",
        )
        scores["auc_ovo_macro"] = roc_auc_score(
            y_true, probabilities, labels=classes, multi_class="ovo", average="macro",
        )
    for position, class_id in enumerate(classes):
        binary_truth = np.asarray(y_true) == class_id
        scores[f"recall_class_{class_id}"] = recall_score(binary_truth, predicted == class_id, zero_division=0)
        scores[f"average_precision_class_{class_id}"] = average_precision_score(
            binary_truth, probabilities[:, position],
        )
    return {name: float(value) for name, value in scores.items()}


def save_evaluation(y_true, probabilities, classes, class_names, directory: Path):
    """클래스별 결과, 혼동행렬, OvR ROC 그림을 저장한다."""
    directory.mkdir(parents=True, exist_ok=True)
    predicted = classes[np.argmax(probabilities, axis=1)]
    report = classification_report(
        y_true, predicted, labels=classes, target_names=class_names,
        output_dict=True, zero_division=0,
    )
    pd.DataFrame(report).T.to_csv(directory / "classification_report.csv", index_label="class")
    matrix = confusion_matrix(y_true, predicted, labels=classes)
    pd.DataFrame(matrix, index=class_names, columns=class_names).to_csv(
        directory / "confusion_matrix.csv", index_label="true_class",
    )
    figure, axis = plt.subplots(figsize=(7, 5))
    ConfusionMatrixDisplay(matrix, display_labels=class_names).plot(
        ax=axis, colorbar=False, values_format="d", xticks_rotation=20,
    )
    figure.tight_layout()
    figure.savefig(directory / "confusion_matrix.png", dpi=160)
    plt.close(figure)
    figure, axis = plt.subplots(figsize=(6, 5))
    for position, class_id in enumerate(classes):
        truth = np.asarray(y_true) == class_id
        fpr, tpr, _ = roc_curve(truth, probabilities[:, position])
        auc = roc_auc_score(truth, probabilities[:, position])
        axis.plot(fpr, tpr, label=f"{class_names[position]} (AUC={auc:.3f})")
    axis.plot([0, 1], [0, 1], "--", color="grey")
    axis.set(xlabel="False positive rate", ylabel="True positive rate", title="One-vs-rest ROC")
    axis.legend(loc="lower right", fontsize=8)
    figure.tight_layout()
    figure.savefig(directory / "roc_ovr.png", dpi=160)
    plt.close(figure)


def _versions():
    versions = {}
    for package in ["numpy", "pandas", "scikit-learn", "matplotlib", "xgboost", "lightgbm", "tensorflow-cpu", "tensorflow"]:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    return versions


def run_experiment(config: ExperimentConfig):
    """학습 -> 검증에 의한 모델 선택 -> 고정된 holdout 평가를 한 번 수행한다."""
    if config.epochs < 1 or config.batch_size < 1 or config.rnn_units < 1 or config.threads < 1:
        raise ValueError("epochs, batch_size, rnn_units and threads must be positive.")
    out = Path(config.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    X, y, original, audit = read_data(config.data_dir, config.target_mode)
    classes = np.unique(y)
    class_names = THREECLASS_NAMES if config.target_mode == "threeclass" else BINARY_NAMES
    train_idx, val_idx, holdout_idx = split_indices(y, config.seed)
    split_table = pd.DataFrame({
        "row_index": np.arange(len(y)), "ID": original["ID"],
        "original_Crop_Damage": original[TARGET], "analysis_target": y,
        "split": "holdout",
    })
    split_table.loc[train_idx, "split"] = "train"
    split_table.loc[val_idx, "split"] = "validation"
    split_table.to_csv(out / "split_indices.csv", index=False)
    audit["split_counts"] = split_table.groupby("split")["analysis_target"].value_counts().unstack(fill_value=0).to_dict("index")
    preprocessor = make_preprocessor()
    X_train = preprocessor.fit_transform(X.iloc[train_idx]).astype("float32")
    X_validation = preprocessor.transform(X.iloc[val_idx]).astype("float32")
    y_train, y_validation = y.iloc[train_idx], y.iloc[val_idx]
    pd.Series(preprocessor.get_feature_names_out(), name="feature").to_csv(out / "encoded_features.csv", index=False)
    models = make_tree_models(config, len(classes))
    trained = {}
    validation_rows = []
    for name, model in models.items():
        print(f"Training {name}", flush=True)
        start = time.perf_counter()
        model.fit(X_train, y_train)
        elapsed = time.perf_counter() - start
        probability = predict_probabilities(model, X_validation, classes)
        scores = score_predictions(y_validation, probability, classes)
        print(f"Validation {name}: accuracy={scores['accuracy']:.4f}, "
              f"macro-F1={scores['f1_macro']:.4f}", flush=True)
        validation_rows.append({"model": name, **scores, "train_seconds": elapsed})
        trained[name] = (model, False)
        save_evaluation(y_validation, probability, classes, class_names, out / "validation" / name)
    if config.include_rnn:
        for name in ["LSTM", "GRU"]:
            print(f"Training {name}: {config.epochs} epochs", flush=True)
            start = time.perf_counter()
            model, history = train_rnn(
                name, X_train, y_train, X_validation, y_validation, len(classes), config,
            )
            elapsed = time.perf_counter() - start
            pd.DataFrame(history).assign(epoch=lambda frame: np.arange(1, len(frame) + 1)).to_csv(
                out / f"{name}_history.csv", index=False,
            )
            probability = predict_probabilities(model, X_validation, classes, True, config)
            scores = score_predictions(y_validation, probability, classes)
            print(f"Validation {name}: accuracy={scores['accuracy']:.4f}, "
                  f"macro-F1={scores['f1_macro']:.4f}", flush=True)
            validation_rows.append({"model": name, **scores, "train_seconds": elapsed})
            trained[name] = (model, True)
            save_evaluation(y_validation, probability, classes, class_names, out / "validation" / name)
    validation_metrics = pd.DataFrame(validation_rows)
    candidates = validation_metrics[validation_metrics["model"] != "Dummy"]
    if candidates.empty:
        raise ValueError("Select at least one non-dummy model.")
    selected_model = candidates.sort_values("f1_macro", ascending=False, kind="stable").iloc[0]["model"]
    print(f"Selected on validation macro-F1: {selected_model}", flush=True)
    validation_metrics.to_csv(out / "validation_metrics.csv", index=False)
    # 여기까지 holdout의 입력값과 정답은 학습/전처리 fit/선택에 사용하지 않았다.
    X_holdout = preprocessor.transform(X.iloc[holdout_idx]).astype("float32")
    y_holdout = y.iloc[holdout_idx]
    holdout_rows = []
    for name, (model, is_rnn) in trained.items():
        probability = predict_probabilities(model, X_holdout, classes, is_rnn, config)
        scores = score_predictions(y_holdout, probability, classes)
        holdout_rows.append({"model": name, **scores, "selected_on_validation": name == selected_model})
        target_dir = out / "holdout" / name
        save_evaluation(y_holdout, probability, classes, class_names, target_dir)
        predictions = pd.DataFrame({
            "row_index": holdout_idx, "ID": original.iloc[holdout_idx]["ID"].to_numpy(),
            "y_true": y_holdout.to_numpy(), "y_pred": classes[np.argmax(probability, axis=1)],
        })
        for position, class_id in enumerate(classes):
            predictions[f"probability_class_{class_id}"] = probability[:, position]
        predictions.to_csv(target_dir / "predictions.csv", index=False)
    holdout_metrics = pd.DataFrame(holdout_rows)
    holdout_metrics.to_csv(out / "holdout_metrics.csv", index=False)
    metadata = {
        "config": asdict(config), "versions": _versions(), "audit": audit,
        "class_names": dict(zip(map(str, classes), class_names)),
        "selection_metric": "validation macro-F1", "selected_model": selected_model,
        "preprocessing": "train-only median -> StandardScaler; mode -> dense one-hot; ID excluded",
        "feature_names": list(preprocessor.get_feature_names_out()),
        "tree_parameters": {
            name: model.get_params() for name, model in models.items()
        },
        "rnn_parameters": {
            "layers": 1, "units": config.rnn_units, "timesteps": 1,
            "dropout": 0.3, "optimizer": "Adam", "learning_rate": 0.001,
            "epochs": config.epochs, "batch_size": config.batch_size,
            "selection": "fixed final epoch; no early stopping",
        } if config.include_rnn else None,
        "assumptions_and_limits": [
            "Not an exact replication: original split, missing-value policy, handling of class 2 and RNN architecture are underreported.",
            "60/20/20 stratified random split with fixed seed is an implementation choice.",
            "Three original outcome classes are retained by default; binary mode explicitly merges 1 and 2.",
            "32 recurrent units and a single recurrent layer are implementation choices.",
            "One timestep does not test temporal dependence; rows are not connected as a time series.",
            "No oversampling, class weights, hyperparameter search or holdout-based tuning.",
            "The best model is chosen by validation macro-F1 before holdout comparison.",
            "Public test.csv has no known labels and is not used for evaluation or fitting.",
            "Random row splitting does not establish generalization to unseen farms, regions or future seasons.",
            "Identical feature rows can occur naturally; subject duplication cannot be assessed without farm/time IDs.",
        ],
    }
    (out / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(holdout_metrics.to_string(index=False), flush=True)
    return {
        "validation_metrics": validation_metrics, "holdout_metrics": holdout_metrics,
        "selected_model": selected_model, "metadata": metadata,
        # 노트북의 후속 해석에 재사용한다. 파일로 모델을 자동 저장하지는 않는다.
        "models": trained, "preprocessor": preprocessor,
        "X": X, "y": y, "classes": classes,
        "splits": {"train": train_idx, "validation": val_idx, "holdout": holdout_idx},
        "transformed_splits": {
            "train": X_train, "validation": X_validation, "holdout": X_holdout,
        },
    }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--target-mode", choices=["threeclass", "binary"], default="threeclass")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--models", default="rf,xgb,lgbm", help="Comma-separated rf,xgb,lgbm")
    parser.add_argument("--include-rnn", action="store_true")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--rnn-units", type=int, default=32)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    args.models = tuple(name.strip() for name in args.models.split(",") if name.strip())
    return ExperimentConfig(**vars(args))


if __name__ == "__main__":
    run_experiment(parse_args())
