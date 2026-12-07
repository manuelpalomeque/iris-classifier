"""Entrenamiento reproducible del modelo final (LDA).

Uso:
    python -m iris_classifier.train

Genera:
    models/model.joblib   -> pipeline completo (escalado + LDA)
    models/metrics.json   -> métricas, hiperparámetros y rangos de las features
"""

import json
import logging

import joblib
import sklearn
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from iris_classifier.config import (
    CV_SEED,
    METRICS_PATH,
    MODEL_PATH,
    MODELS_DIR,
    N_SPLITS,
    SPLIT_SEED,
    TEST_SIZE,
)
from iris_classifier.data import load_data

logger = logging.getLogger(__name__)

SCORING = {
    "accuracy": "accuracy",
    "precision_macro": "precision_macro",
    "recall_macro": "recall_macro",
    "f1_macro": "f1_macro",
}


def build_search() -> GridSearchCV:
    """Pipeline (escalado + LDA) envuelto en un GridSearchCV, como en la notebook."""
    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("classifier", LinearDiscriminantAnalysis()),
        ]
    )
    param_grid = [
        {"classifier__solver": ["svd"]},
        {
            "classifier__solver": ["lsqr", "eigen"],
            "classifier__shrinkage": [None, "auto", 0.1, 0.5, 0.9],
        },
    ]
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=CV_SEED)
    return GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring=SCORING,
        refit="f1_macro",
        cv=cv,
        n_jobs=-1,
    )


def train() -> tuple[Pipeline, dict]:
    """Entrena, evalúa en test y devuelve (modelo, métricas)."""
    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SPLIT_SEED, stratify=y
    )

    search = build_search()
    search.fit(X_train, y_train)
    model = search.best_estimator_
    idx = search.best_index_

    y_pred = model.predict(X_test)
    classes = [str(c) for c in model.classes_]

    metrics = {
        "model": "LinearDiscriminantAnalysis (con StandardScaler)",
        "classes": classes,
        "best_params": search.best_params_,
        "cv": {
            "n_splits": N_SPLITS,
            "f1_macro_mean": search.cv_results_["mean_test_f1_macro"][idx],
            "accuracy_mean": search.cv_results_["mean_test_accuracy"][idx],
        },
        "test": {
            "n_samples": len(X_test),
            "accuracy": accuracy_score(y_test, y_pred),
            "f1_macro": f1_score(y_test, y_pred, average="macro"),
            "confusion_matrix": confusion_matrix(y_test, y_pred, labels=classes).tolist(),
            "per_class": classification_report(y_test, y_pred, output_dict=True),
        },
        "n_train": len(X_train),
        "seeds": {"split": SPLIT_SEED, "cv": CV_SEED},
        "feature_ranges": {
            col: {
                "min": X_train[col].min(),
                "max": X_train[col].max(),
                "mean": X_train[col].mean(),
            }
            for col in X_train.columns
        },
        "sklearn_version": sklearn.__version__,
    }
    return model, metrics


def _to_builtin(obj):
    """Convierte tipos de numpy a tipos nativos para poder escribir JSON."""
    if hasattr(obj, "item"):
        return obj.item()
    raise TypeError(f"No serializable: {type(obj)}")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    model, metrics = train()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    METRICS_PATH.write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False, default=_to_builtin) + "\n",
        encoding="utf-8",
    )

    logger.info("Mejores hiperparámetros: %s", metrics["best_params"])
    logger.info("CV  F1 macro: %.2f%%", metrics["cv"]["f1_macro_mean"] * 100)
    logger.info("Test accuracy: %.2f%%", metrics["test"]["accuracy"] * 100)
    logger.info("Test F1 macro: %.2f%%", metrics["test"]["f1_macro"] * 100)
    logger.info("Guardado: %s y %s", MODEL_PATH.name, METRICS_PATH.name)


if __name__ == "__main__":
    main()
