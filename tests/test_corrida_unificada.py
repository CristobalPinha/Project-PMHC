"""Pruebas de la corrida unificada (src.corrida_unificada) con datos sintéticos, y de la corrección de etiquetas del Censo."""

import numpy as np
import pandas as pd
import pytest

from src import corrida_unificada as cu
from src.censo_variables import RUTA_CENSO, verificar_materiales
from src.data_cleaning import CENSO2017_RENOMBRE, CENSO2017_SIGNIFICADO_REAL
from src.evaluacion_robusta import desviacion


def _cand(auc, desv, err17, err22, err24, cor=0.8):
    comunal = {a: {"error_medio_pts": e, "correlacion": cor} for a, e in ((2017, err17), (2022, err22), (2024, err24))}
    return {"familia": "rf", "auc_global": auc, "resumen": {"auc": {"media": auc, "desv": desv}}, "comunal": comunal}


def test_eleccion_ignora_2024_y_respeta_la_banda_de_auc():
    cands = {
        "mejor_auc": _cand(0.806, 0.010, 2.2, 2.1, 2.0),
        "equivalente": _cand(0.800, 0.010, 1.8, 2.0, 2.4),      # dentro de una desviación; menor error 2017 y 2022
        "fuera_de_banda": _cand(0.780, 0.010, 1.0, 1.0, 1.0),   # error mínimo, pero AUC muy bajo
    }
    r = cu.elegir_configuracion(cands)
    assert r["elegida"] == "equivalente"
    assert r["descartadas"] == ["fuera_de_banda"]
    # 2024 solo verifica: aquí el mejor error de 2024 es otro y la decisión no cambia.
    assert r["mejor_2024_por_error"] == "fuera_de_banda" and r["coincide_con_2024"] is False
    cands["equivalente"]["comunal"][2024]["error_medio_pts"] = 0.1
    assert cu.elegir_configuracion(cands)["elegida"] == "equivalente"


def test_eleccion_desempata_por_correlacion():
    cands = {"a": _cand(0.80, 0.01, 2.0, 2.0, 2.0, cor=0.70), "b": _cand(0.80, 0.01, 2.0, 2.0, 2.0, cor=0.85)}
    assert cu.elegir_configuracion(cands)["elegida"] == "b"


def test_tabla_deciles_cuadra():
    rng = np.random.default_rng(0)
    y = (rng.random(1000) < 0.1).astype(int)
    p = np.clip(rng.normal(0.2 + 0.4 * y, 0.2), 0, 1)
    t = cu.tabla_deciles(y, p)
    assert [d["personas"] for d in t] == [100] * 10
    assert sum(d["casos"] for d in t) == y.sum() and t[-1]["captura_acumulada"] == pytest.approx(1.0)
    assert t[0]["lift"] > 1 > t[-1]["lift"]


def test_calibracion_con_probabilidades_perfectas():
    rng = np.random.default_rng(1)
    n = 20000
    p = rng.random(n) * 0.5
    y = (rng.random(n) < p).astype(int)
    meta = pd.DataFrame({"anio": rng.choice([2017, 2022, 2024], n)})
    c = cu.calibracion(y, p, p, meta)
    assert c["ece_deciles_calibrada"] < 0.02
    assert c["brier_calibrada"] < c["brier_referencia"] and c["brier_skill"] > 0
    assert sum(d["personas"] for d in c["deciles"]) == n


def test_fabricas_aplican_el_balanceo_pedido():
    assert cu.fabrica_rf()().class_weight == "balanced"
    smote = cu.fabrica_rf(balanceo="smote")()
    assert smote.steps[-1][1].class_weight is None and smote.steps[0][0] == "balanceo"
    assert cu.fabrica_lr(0.5)().steps[-1][1].C == 0.5
    assert cu.fabrica_lr(balanceo="smote")().steps[-1][1].class_weight is None


def test_comparar_rankings_identicos_y_distintos():
    casen = ["a", "b", "c"]
    base = {"importancia": {"a": 3, "b": 2, "c": 1, "x1": 0.5, "x2": 0.1, "x3": 0.05}}
    r = cu.comparar_rankings(base, base, casen, top=3)
    assert r["spearman_variables"] == pytest.approx(1.0) and r["mismo_orden_top"] and r["coinciden_top"] == 3
    otro = {"importancia": {"a": 0.05, "b": 0.1, "c": 0.5, "x1": 1, "x2": 2, "x3": 3}}
    assert cu.comparar_rankings(base, otro, casen, top=3)["spearman_variables"] == pytest.approx(-1.0)


def test_a_json_convierte_numpy():
    r = cu.a_json({"a": np.float64(0.5), "b": [np.int64(3), np.nan], "c": np.array([1.0, 2.0])})
    assert r == {"a": 0.5, "b": [3, None], "c": [1.0, 2.0]}


def test_desviacion_es_la_poblacional():
    assert desviacion([1, 3]) == 1.0


def test_nombres_de_materiales_del_censo_documentan_la_inversion():
    assert CENSO2017_RENOMBRE["P03A"] == "MAT_TECHO" and CENSO2017_RENOMBRE["P03B"] == "MAT_PAREDES"
    assert "muros" in CENSO2017_SIGNIFICADO_REAL["MAT_TECHO"] and "techo" in CENSO2017_SIGNIFICADO_REAL["MAT_PAREDES"]


def test_p03a_sigue_a_los_muros_de_casen_y_p03b_no():
    if not RUTA_CENSO.exists():
        pytest.skip("sin los CSV procesados")
    t = verificar_materiales().set_index(["columna", "categoria"])["correlacion_con_v2"]
    for k in (1, 2, 3):
        assert t[("MAT_TECHO", k)] > 0.85               # P03A = muros: coincide con v2 de CASEN
        assert t[("MAT_PAREDES", k)] < 0.6              # P03B = techo: no coincide
