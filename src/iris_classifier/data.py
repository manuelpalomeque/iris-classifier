"""Carga del dataset IRIS."""

import pandas as pd
from sklearn.datasets import load_iris

from iris_classifier.config import FEATURES, TARGET


def load_data() -> tuple[pd.DataFrame, pd.Series]:
    """Devuelve (X, y) con columnas en español y etiquetas en texto.

    Se usa el dataset incluido en scikit-learn: no depende de internet ni de
    que una URL siga viva, así que el entrenamiento siempre es reproducible.
    """
    raw = load_iris(as_frame=True)

    X = raw.data.copy()
    X.columns = FEATURES

    nombres = dict(enumerate(raw.target_names))
    y = raw.target.map(nombres).rename(TARGET)

    return X, y
