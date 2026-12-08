# Importaciones y configuración ---------------------

from pathlib import Path
import joblib
import numpy as np
import pandas as pd

# Directorio raíz del proyecto
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Directorio donde están los artefactos
MODELS_DIR = PROJECT_ROOT / "models"

# Rutas de los artefactos
MODEL_PATH = MODELS_DIR / "iris_lda_pipeline.joblib"
ENCODER_PATH = MODELS_DIR / "iris_label_encoder.joblib"

# Variables predictoras esperadas
FEATURE_NAMES = [
    "longitud_sepalo",
    "ancho_sepalo",
    "longitud_petalo",
    "ancho_petalo"
]

#Función para cargar los artefactos -------------
def cargar_artefactos():
    """
    Carga el pipeline entrenado y el LabelEncoder.

    Returns:
        tuple: pipeline y encoder.
    """

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"No se encontró el modelo: {MODEL_PATH}"
        )

    if not ENCODER_PATH.exists():
        raise FileNotFoundError(
            f"No se encontró el encoder: {ENCODER_PATH}"
        )

    pipeline = joblib.load(MODEL_PATH)
    encoder = joblib.load(ENCODER_PATH)

    return pipeline, encoder

# Función para validar los datos ------------------
def validar_inputs(input_data):
    """
    Valida que los datos recibidos contengan las cuatro features
    esperadas y que sus valores sean numéricos, finitos y positivos.

    Args:
        input_data (dict): datos de entrada.

    Returns:
        dict: datos validados.
    """

    if not isinstance(input_data, dict):
        raise TypeError("Los datos de entrada deben ser un diccionario.")

    # Validar columnas faltantes
    missing_features = set(FEATURE_NAMES) - set(input_data.keys())

    if missing_features:
        raise ValueError(
            f"Faltan las siguientes variables: {sorted(missing_features)}"
        )

    # Validar columnas adicionales
    extra_features = set(input_data.keys()) - set(FEATURE_NAMES)

    if extra_features:
        raise ValueError(
            f"Se recibieron variables no esperadas: {sorted(extra_features)}"
        )

    validated_data = {}

    for feature in FEATURE_NAMES:

        value = input_data[feature]

        # Evitar valores booleanos
        if isinstance(value, bool):
            raise ValueError(f"{feature} debe ser numérico.")

        try:
            value = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"{feature} debe ser numérico.")

        if not np.isfinite(value):
            raise ValueError(f"{feature} debe ser un número finito.")

        if value <= 0:
            raise ValueError(f"{feature} debe ser mayor que cero.")

        validated_data[feature] = value

    return validated_data


# Función principal de predicción -----------------------------------------

def predecir_especies(input_data, pipeline, encoder):
    """
    Realiza una predicción de especie Iris y devuelve
    la clase predicha junto con sus probabilidades.

    Args:
        input_data (dict): medidas de la flor.
        pipeline: pipeline entrenado.
        encoder: LabelEncoder entrenado.

    Returns:
        dict: predicción y probabilidades por especie.
    """

    # 1. Validar los datos
    validated_data = validar_inputs(input_data)

    # 2. Convertir los datos a DataFrame
    input_df = pd.DataFrame(
        [validated_data],
        columns=FEATURE_NAMES
    )

    # 3. Obtener la predicción numérica
    predicted_class_id = int(pipeline.predict(input_df)[0])

    # 4. Convertir el ID numérico al nombre de la especie
    predicted_species = encoder.inverse_transform(
        [predicted_class_id]
    )[0]

    # 5. Obtener probabilidades
    probabilities = pipeline.predict_proba(input_df)[0]

    # 6. Asociar las probabilidades con sus respectivas especies
    classifier = pipeline.named_steps["classifier"]

    probabilities_by_species = {}

    for class_id, probability in zip(
        classifier.classes_,
        probabilities
    ):
        species = encoder.inverse_transform(
            [int(class_id)]
        )[0]

        probabilities_by_species[species] = round(
            float(probability * 100), 3
        )

    # 7. Validar que las probabilidades sumen 100%
    assert np.isclose(probabilities.sum(), 1.0)

    # 8. Devolver resultado
    return {
        "prediction": predicted_species,
        "class_id": predicted_class_id,
        "probabilities_pct": probabilities_by_species
    }