"""Configuración central: rutas, semillas y nombres de columnas.

Tener todo aquí evita "números mágicos" repartidos por el código y garantiza
que entrenamiento, predicción y demo usen exactamente los mismos nombres.
"""

from pathlib import Path

# Raíz del repo: config.py -> iris_classifier -> src -> raíz.
# Funciona con instalación editable (pip install -e .), que es nuestro caso.
ROOT_DIR = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT_DIR / "models"
MODEL_PATH = MODELS_DIR / "model.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"

# Semillas 
SPLIT_SEED = 42
CV_SEED = 7
TEST_SIZE = 0.20
N_SPLITS = 5

# Contrato de entrada del modelo: nombres y orden de las columnas
FEATURES = ["longitud_sepalo", "ancho_sepalo", "longitud_petalo", "ancho_petalo"]
TARGET = "clase"
