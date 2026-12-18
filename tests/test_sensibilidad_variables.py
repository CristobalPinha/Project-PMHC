"""Pruebas de la sensibilidad a las variables excluidas (src.sensibilidad_variables).

La homologación y la unión con la matriz de modelado se prueban con datos sintéticos; la prueba de
la salida real se salta si no existe reports/fase6/sensibilidad_variables.json.
"""

import json

import numpy as np
import pandas as pd
import pytest

from src import sensibilidad_variables as sv
from src.corrida_unificada import Datos

requiere_salida = pytest.mark.skipif(not sv.RUTA_JSON.exists(), reason="sin reports/fase6/sensibilidad_variables.json")


def _crudo(r3):
    n = len(r3)
    return pd.DataFrame({"sexo": [1, 2] * (n // 2), "area": [1] * n, "pco1": [1] * n,
                         "ecivil": [np.nan] + [1] * (n - 1), "activ": [np.nan] * n, "r3": r3})


@pytest.mark.parametrize("anio,no_pertenece", [(2017, 10), (2022, 11), (2024, 12)])
def test_r3_indica_pertenencia_con_el_codigo_de_cada_ronda(anio, no_pertenece):
    h = sv.homologar(_crudo([1, no_pertenece, 99, 4]), anio)
    assert h["r3"].tolist() == [1, 0, 0, 1]


def test_vacios_de_ecivil_y_activ_quedan_como_no_aplica():
    h = sv.homologar(_crudo([1, 1]), 2022)
    assert h["ecivil"].tolist() == [0, 1]
    assert h["activ"].tolist() == [0, 0]


def test_agregar_a_datos_rechaza_filas_desordenadas():
    X = pd.DataFrame({"a": [0.1, 0.2, 0.3]})
    datos = Datos(X, pd.Series([0, 1, 0]), pd.DataFrame(index=X.index), pd.Series(["2017-1", "2017-1", "2017-2"]),
                  np.array([1, 1, 2]), [])
    extra = pd.DataFrame({"grupo": ["2017-1", "2017-1", "2017-2"], **{v: [0, 1, 0] for v in sv.EXCLUIDAS}})
    assert list(sv.agregar_a_datos(datos, extra).X.columns) == ["a", *sv.EXCLUIDAS]
    with pytest.raises(ValueError):
        sv.agregar_a_datos(datos, extra.iloc[[2, 0, 1]].reset_index(drop=True))


@requiere_salida
def test_salida_real_reproduce_el_modelo_final_y_trae_todas_las_variantes():
    d = json.loads(sv.RUTA_JSON.read_text(encoding="utf-8"))
    rf = d["random_forest"]
    assert rf["final"]["auc_global"] == pytest.approx(0.8031, abs=5e-4)
    assert set(rf) == {"final", "todas", "todas_indicadoras", *(f"mas_{v}" for v in sv.EXCLUIDAS)}
    assert set(d["regresion_logistica_indicadoras"]) == {"final", "todas", *(f"mas_{v}" for v in sv.EXCLUIDAS)}
    assert rf["todas"]["n_variables"] == rf["final"]["n_variables"] + len(sv.EXCLUIDAS)
