"""Pruebas de las utilidades estadísticas de la corrida unificada (src.evaluacion_robusta)."""

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from src.evaluacion_robusta import (
    EvaluadorPonderado,
    bootstrap_por_hogar,
    captura_con_ic,
    delong,
    metricas_comunales,
    resumen_folds,
    tasa_comunal_fuera_de_fold,
    v_cramer,
)


@pytest.fixture
def datos():
    rng = np.random.default_rng(3)
    n = 3000
    y = (rng.random(n) < 0.12).astype(int)
    p1 = np.clip(rng.normal(0.3 + 0.25 * y, 0.2), 0, 1)
    p2 = np.round(np.clip(p1 + rng.normal(0, 0.1, n), 0, 1), 2)       # con empates
    hogar = np.repeat(np.arange(n // 3), 3)
    return y, p1, p2, hogar


def test_evaluador_coincide_con_sklearn_sin_pesos(datos):
    y, p1, p2, _ = datos
    for p in (p1, p2):
        e = EvaluadorPonderado(y, p)
        assert e.auc() == pytest.approx(roc_auc_score(y, p))
        assert e.precision_promedio() == pytest.approx(average_precision_score(y, p))


def test_evaluador_con_pesos_enteros_equivale_a_duplicar_filas(datos):
    y, _, p2, _ = datos
    w = np.random.default_rng(0).integers(0, 4, len(y)).astype(float)
    e = EvaluadorPonderado(y, p2)
    filas = np.repeat(np.arange(len(y)), w.astype(int))
    assert e.auc(w) == pytest.approx(roc_auc_score(y[filas], p2[filas]))
    assert e.precision_promedio(w) == pytest.approx(average_precision_score(y[filas], p2[filas]))


def test_captura_en_el_tope(datos):
    y, p1, _, _ = datos
    e = EvaluadorPonderado(y, p1)
    orden = np.argsort(-p1)
    esperado = y[orden][: int(0.2 * len(y))].sum() / y.sum()
    assert e.captura(0.2) == pytest.approx(esperado, abs=0.005)
    assert e.captura(1.0) == pytest.approx(1.0)


def test_bootstrap_por_hogar_ic_contiene_el_estimado_y_diferencia_pareada(datos):
    y, p1, p2, hogar = datos
    r = bootstrap_por_hogar(y, {"a": p1, "b": p2}, hogar, n_rep=200, pares=[("a", "b")])
    a = r["modelos"]["a"]["auc"]
    assert a["ic_inf"] < a["estimado"] < a["ic_sup"]
    assert a["estimado"] == pytest.approx(roc_auc_score(y, p1))
    d = r["diferencias"]["a - b"]["auc"]
    assert d["estimado"] == pytest.approx(roc_auc_score(y, p1) - roc_auc_score(y, p2))
    assert 0 <= d["p_bootstrap"] <= 1
    # Misma semilla, mismo resultado.
    assert bootstrap_por_hogar(y, {"a": p1}, hogar, n_rep=50)["modelos"]["a"]["auc"] == \
        bootstrap_por_hogar(y, {"a": p1}, hogar, n_rep=50)["modelos"]["a"]["auc"]


def test_captura_con_ic(datos):
    y, p1, _, hogar = datos
    r = captura_con_ic(y, p1, hogar, n_rep=100)
    c = r["10"]["captura"]
    assert c["ic_inf"] <= c["estimado"] <= c["ic_sup"]
    assert r["10"]["lift"]["estimado"] == pytest.approx(c["estimado"] / 0.1)


def test_delong_reproduce_el_auc_y_no_distingue_un_modelo_de_si_mismo(datos):
    y, p1, p2, _ = datos
    d = delong(y, p1, p2)
    assert d["auc_1"] == pytest.approx(roc_auc_score(y, p1)) and d["auc_2"] == pytest.approx(roc_auc_score(y, p2))
    assert 0 <= d["p"] <= 1
    mismo = delong(y, p1, p1)
    assert mismo["diferencia"] == 0 and mismo["p"] == pytest.approx(1.0)
    # Un modelo claramente mejor es detectado.
    peor = np.random.default_rng(1).random(len(y))
    assert delong(y, p1, peor)["p"] < 1e-6


def test_v_cramer_extremos_y_sesgo():
    rng = np.random.default_rng(0)
    a = rng.integers(0, 4, 5000)
    assert v_cramer(a, a) == pytest.approx(1.0, abs=1e-3)
    assert v_cramer(a, rng.integers(0, 6, 5000)) < 0.05          # independientes: la corrección lo deja cerca de 0
    b = np.where(rng.random(5000) < 0.7, a, rng.integers(0, 4, 5000))
    assert 0.4 < v_cramer(a, b) < 0.9
    assert v_cramer([1, 1, 1], [1, 2, 3]) == 0.0                 # una columna constante


def test_metricas_comunales_y_tasa_fuera_de_fold():
    meta = pd.DataFrame({"comuna": [1, 1, 2, 2, 3, 3] * 2, "anio": [2017] * 6 + [2022] * 6})
    y = np.array([1, 0, 0, 0, 1, 1] * 2)
    proba = np.array([0.5, 0.5, 0.0, 0.0, 1.0, 1.0] * 2)
    m = metricas_comunales(meta, y, proba)
    assert m[2017]["correlacion"] == pytest.approx(1.0) and m[2017]["error_medio_pts"] == pytest.approx(0.0)
    fold = np.tile([1, 2], 6)
    pred = tasa_comunal_fuera_de_fold(meta, y, fold)
    assert pred.shape == y.shape and np.all((pred >= 0) & (pred <= 1))


def test_resumen_folds_usa_desviacion_sin_corregir():
    r = resumen_folds([{"auc": 0.8}, {"auc": 0.6}], ["auc"])
    assert r["auc"]["media"] == pytest.approx(0.7) and r["auc"]["desv"] == pytest.approx(0.1)


def test_precision_promedio_con_pesos_cero_en_el_tope_no_da_nan(datos):
    y, p1, _, _ = datos
    w = np.ones(len(y))
    w[np.argsort(-p1)[:50]] = 0                      # los mejor puntuados no entran al remuestreo
    ap = EvaluadorPonderado(y, p1).precision_promedio(w)
    assert np.isfinite(ap) and 0 < ap < 1
    filas = w > 0
    assert ap == pytest.approx(average_precision_score(y[filas], p1[filas]))
