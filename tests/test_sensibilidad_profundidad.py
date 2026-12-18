"""Pruebas de la sensibilidad a la profundidad (src.sensibilidad_profundidad).

Las piezas se prueban con datos sintéticos; la prueba de la salida real se salta si no existe
reports/fase6/sensibilidad_profundidad.json.
"""

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import StratifiedGroupKFold

from src import sensibilidad_profundidad as sp
from src.corrida_unificada import Datos

requiere_salida = pytest.mark.skipif(not sp.RUTA_JSON.exists(), reason="sin reports/fase6/sensibilidad_profundidad.json")


def _datos_sinteticos(n_hogares: int = 300, seed: int = 0) -> Datos:
    rng = np.random.default_rng(seed)
    tam = rng.integers(1, 5, n_hogares)
    hogar = np.repeat(np.arange(n_hogares), tam)
    x_hogar = rng.normal(size=n_hogares)
    X = pd.DataFrame({"a": x_hogar[hogar] + rng.normal(0, 0.1, len(hogar)), "b": rng.normal(size=len(hogar))})
    y = pd.Series((x_hogar[hogar] + rng.normal(0, 0.8, len(hogar)) > 1).astype(int))
    grupos = pd.Series(hogar.astype(str))
    folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42).split(X, y, groups=grupos))
    fold = np.zeros(len(y), dtype=int)
    for k, (_, te) in enumerate(folds, start=1):
        fold[te] = k
    meta = pd.DataFrame({"comuna": 1, "comuna_nombre": "x", "anio": 2017, "factor_expansion": 1.0}, index=X.index)
    return Datos(X, y, meta, grupos, fold, folds)


def test_folds_por_persona_cubren_a_todos_una_vez():
    datos = _datos_sinteticos()
    folds = sp.folds_por_persona(datos)
    prueba = np.concatenate([te for _, te in folds])
    assert len(folds) == 5 and sorted(prueba.tolist()) == list(range(len(datos.y)))


def test_folds_por_persona_mezclan_hogares_entre_entrenamiento_y_prueba():
    datos = _datos_sinteticos()
    tr, te = sp.folds_por_persona(datos)[0]
    assert set(datos.grupos.iloc[tr]) & set(datos.grupos.iloc[te])


def test_auc_por_persona_devuelve_global_y_desviacion():
    from sklearn.linear_model import LogisticRegression
    datos = _datos_sinteticos()
    r = sp.auc_por_persona(lambda: LogisticRegression(), datos, sp.folds_por_persona(datos))
    assert 0.5 < r["auc_global"] <= 1 and r["desv"] >= 0


def test_referencia_esta_entre_las_profundidades():
    assert sp.REFERENCIA in sp.PROFUNDIDADES and sp.nombre(6) == "d6"


@requiere_salida
def test_salida_real_reproduce_el_modelo_final_y_la_meseta():
    s = json.loads(sp.RUTA_JSON.read_text(encoding="utf-8"))
    r = s["resultados"]
    assert set(r) == {sp.nombre(d) for d in sp.PROFUNDIDADES}
    # La profundidad 6 reproduce el modelo final de la corrida unificada (Tabla 3.8).
    assert r["d6"]["auc_global"] == pytest.approx(0.803, abs=5e-4)
    assert r["d6"]["resumen"]["auc"]["media"] == pytest.approx(0.804, abs=5e-4)
    # Meseta: entre 6 y 10 el AUC-ROC por hogar varía menos que la desviación entre particiones.
    aucs = [r[sp.nombre(d)]["auc_global"] for d in range(6, 11)]
    assert max(aucs) - min(aucs) < r["d6"]["resumen"]["auc"]["desv"]
    # La memorización crece con la profundidad.
    brechas = [r[sp.nombre(d)]["brecha_memorizacion"] for d in sp.PROFUNDIDADES]
    assert all(b2 > b1 for b1, b2 in zip(brechas, brechas[1:]))
