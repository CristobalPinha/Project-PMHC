"""Pruebas de los modelos base y de las utilidades de optimización (src.models, src.tuning)."""

import warnings

import numpy as np
import pandas as pd
import pytest

from src.models import construir_pipeline_lr
from src.tuning import BALANCEOS, _espacio_con_balanceo, _nombre_balanceo, umbral_por_f1


def test_pipeline_lr_sin_advertencias_de_obsolescencia():
    rng = np.random.default_rng(0)
    X = rng.random((200, 3))
    y = (X[:, 0] > 0.5).astype(int)
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        construir_pipeline_lr().fit(X, y)


def test_umbral_por_f1_separa_clases_perfectas():
    y = pd.Series([0, 0, 0, 1, 1])
    proba = np.array([0.1, 0.2, 0.3, 0.7, 0.9])
    assert 0.3 < umbral_por_f1(y, proba) <= 0.7


def test_espacio_cubre_las_tres_estrategias_de_balanceo():
    espacio = _espacio_con_balanceo({"clf__C": [1.0]})
    assert len(espacio) == len(BALANCEOS)
    nombres = {_nombre_balanceo({k: v[0] for k, v in e.items()}) for e in espacio}
    assert nombres == set(BALANCEOS)


@pytest.mark.parametrize("params, esperado", [
    ({"balanceo": "passthrough", "clf__class_weight": "balanced"}, "class_weight"),
    ({"balanceo": object(), "clf__class_weight": None}, "smote"),
    ({"balanceo": object(), "clf__class_weight": "balanced"}, "smote+class_weight"),
])
def test_nombre_balanceo(params, esperado):
    assert _nombre_balanceo(params) == esperado
