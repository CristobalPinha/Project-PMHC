"""Explicabilidad del modelo mediante SHAP (Sección 6 de las Reglas de Negocio).

SHAP se calcula sobre una muestra aleatoria del conjunto de prueba
(:func:`muestra_shap`, 3000 filas con ``random_state`` 42) y no sobre el test
completo: con ~18 mil filas ``TreeExplainer`` tardaba ~26 minutos, y con 3000
filas el orden de importancia de las variables es el mismo. La misma muestra
alimenta las figuras de ``reports/figures`` y la sección "modelo" del dashboard.
"""

from typing import Tuple

import numpy as np
import pandas as pd
import shap

from src.config import N_MUESTRA_SHAP, RANDOM_STATE


def muestra_shap(X: pd.DataFrame, n: int = N_MUESTRA_SHAP, random_state: int = RANDOM_STATE) -> pd.DataFrame:
    """Muestra aleatoria de ``n`` filas de ``X`` (o todo ``X`` si tiene menos) para calcular SHAP."""
    if len(X) <= n:
        return X
    return X.sample(n=n, random_state=random_state)


def calcular_shap(modelo_rf, X_muestra: pd.DataFrame) -> Tuple[np.ndarray, shap.TreeExplainer]:
    """Calcula los SHAP values de la clase positiva para el Random Forest.

    ``TreeExplainer`` puede devolver un ndarray 3D de shape
    ``(n_muestras, n_features, n_clases)`` para clasificadores binarios; en
    ese caso se toma el slice ``[:, :, 1]`` correspondiente a la clase
    positiva (hacinamiento crítico = 1).
    """
    try:
        explainer = shap.TreeExplainer(modelo_rf)
        shap_values = explainer.shap_values(X_muestra)

        if isinstance(shap_values, list):
            shap_values = shap_values[1]
        elif isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
            shap_values = shap_values[:, :, 1]

        print(f"[OK] SHAP values calculados: {shap_values.shape}")

    except Exception as error:
        print(f"[ERROR] Falló el cálculo de SHAP values: {error}")
        raise

    return shap_values, explainer
