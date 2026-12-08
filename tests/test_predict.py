
import pytest
import numpy as np

from src.predict import (
    cargar_artefactos,
    predecir_especies,
    validar_inputs
)


# Cargar los artefactos para las pruebas
@pytest.fixture(scope="module")
def artifacts():
    pipeline, encoder = cargar_artefactos()
    return pipeline, encoder


# Datos válidos para utilizar en las pruebas
@pytest.fixture
def valid_input():
    return {
        "longitud_sepalo": 6.3,
        "ancho_sepalo": 3.3,
        "longitud_petalo": 6.0,
        "ancho_petalo": 2.5
    }


# TEST 1: comprobar que los artefactos se cargan
def test_cargar_artefactos(artifacts):
    pipeline, encoder = artifacts

    assert pipeline is not None
    assert encoder is not None


# TEST 2: comprobar que se obtiene una predicción válida
def test_predecir_especies(artifacts, valid_input):
    pipeline, encoder = artifacts

    result = predecir_especies(
        valid_input,
        pipeline,
        encoder
    )

    assert result["prediction"] in encoder.classes_


# TEST 3: comprobar que las probabilidades suman 100 %
def test_probabilities_sum_100(artifacts, valid_input):
    pipeline, encoder = artifacts

    result = predecir_especies(
        valid_input,
        pipeline,
        encoder
    )

    total = sum(result["probabilities_pct"].values())

    assert np.isclose(total, 100.0, atol=0.01)


# TEST 4: comprobar que se rechazan variables faltantes
def test_missing_features(valid_input):
    invalid_input = valid_input.copy()

    invalid_input.pop("ancho_petalo")

    with pytest.raises(ValueError):
        validar_inputs(invalid_input)


# TEST 5: comprobar que se rechazan variables adicionales
def test_extra_features(valid_input):
    invalid_input = valid_input.copy()

    invalid_input["color"] = "amarillo"

    with pytest.raises(ValueError):
        validar_inputs(invalid_input)


# TEST 6: comprobar que se rechazan valores negativos
def test_negative_values(valid_input):
    invalid_input = valid_input.copy()

    invalid_input["longitud_sepalo"] = -5.0

    with pytest.raises(ValueError):
        validar_inputs(invalid_input)


# TEST 7: comprobar que se rechazan valores no numéricos
def test_non_numeric_values(valid_input):
    invalid_input = valid_input.copy()

    invalid_input["longitud_sepalo"] = "hola"

    with pytest.raises(ValueError):
        validar_inputs(invalid_input)
