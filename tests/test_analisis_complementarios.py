"""Pruebas de los análisis complementarios de la revisión final (src.analisis_complementarios).

Las piezas se prueban con datos sintéticos; la prueba con datos reales se salta si no están los CSV procesados.
"""

import numpy as np
import pandas as pd
import pytest

from src import analisis_complementarios as ac
from src.features import RUTAS_CASEN, RUTA_CENSO2017

HAY_DATOS = all(pd.io.common.file_exists(r) for r in [*RUTAS_CASEN.values(), RUTA_CENSO2017])
requiere_datos = pytest.mark.skipif(not HAY_DATOS, reason="sin CSV procesados en data/processed/")


def test_efecto_diseno_con_hogares_iguales_es_el_tamano_medio():
    r = ac.efecto_diseno([3, 3, 3, 3])
    assert r["suma_m2_sobre_suma_m"] == pytest.approx(3.0) and r["raiz"] == pytest.approx(np.sqrt(3))


def test_efecto_diseno_crece_con_tamanos_desiguales():
    r = ac.efecto_diseno([1, 5])
    assert r["tamano_medio"] == 3 and r["suma_m2_sobre_suma_m"] == pytest.approx(26 / 6)
    assert r["suma_m2_sobre_suma_m"] > r["tamano_medio"]


def test_pipeline_indicadoras_crea_columnas_e_ignora_categorias_nuevas():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"ten_viv": rng.integers(1, 4, 400), "edad": rng.normal(40, 10, 400)})
    y = (X["ten_viv"] == 2).astype(int) | (rng.random(400) < 0.05)
    pipe = ac.construir_pipeline_lr_indicadoras(1.0, ["ten_viv"]).fit(X, y)
    assert pipe.named_steps["indicadoras"].transform(X).shape[1] == 3 + 1
    nuevo = pd.DataFrame({"ten_viv": [9], "edad": [40.0]})          # categoría no vista: no falla
    assert pipe.predict_proba(nuevo).shape == (1, 2)


def test_fabrica_indicadoras_sin_nominales_usa_el_pipeline_del_proyecto():
    pipe = ac.fabrica_lr_indicadoras(0.01, ["edad"])()
    assert "indicadoras" not in pipe.named_steps and pipe.steps[-1][1].C == 0.01


def test_captura_pareada_de_un_modelo_consigo_mismo_es_cero():
    rng = np.random.default_rng(1)
    y = (rng.random(600) < 0.1).astype(int)
    p = rng.random(600) + y
    g = np.repeat(np.arange(200), 3)
    r = ac.diferencia_captura_pareada(y, {"a": p, "b": p.copy()}, g, [("a", "b")], n_rep=50)
    for q in ("10", "20", "30"):
        d = r["diferencias"]["a - b"][q]
        assert d["estimado"] == 0 and d["ic_inf"] == 0 and d["ic_sup"] == 0


def test_tasa_comunal_codificada_no_usa_la_particion_de_prueba():
    comuna = np.array([1] * 6 + [2] * 6)
    y = np.array([1, 1, 1, 0, 0, 0] * 2)
    grupos = np.arange(12)
    tr, te = np.arange(0, 12, 2), np.arange(1, 12, 2)
    enc_tr, enc_te = ac.tasa_comunal_codificada(comuna, y, grupos, tr, te, n_interno=3)
    esperado = pd.Series(y[tr]).groupby(comuna[tr]).mean()
    assert np.allclose(enc_te, pd.Series(comuna[te]).map(esperado))
    assert len(enc_tr) == len(tr) and np.all((enc_tr >= 0) & (enc_tr <= 1))


def test_errores_robustos_con_un_hogar_por_persona_se_acercan_a_los_clasicos():
    rng = np.random.default_rng(2)
    n = 4000
    x = rng.normal(size=n)
    p_real = 1 / (1 + np.exp(-(-1 + 0.8 * x)))
    y = (rng.random(n) < p_real).astype(float)
    Z = np.c_[np.ones(n), x]
    V = ac.errores_estandar_conglomerados(Z, y, p_real, np.arange(n))
    clasica = np.linalg.inv((Z * (p_real * (1 - p_real))[:, None]).T @ Z)
    assert np.sqrt(V[1, 1]) == pytest.approx(np.sqrt(clasica[1, 1]), rel=0.15)


def test_formato_numerico_de_la_memoria():
    assert ac.num(1234.5678, 2) == "1.234,57" and ac.num(None) == "n. d."
    assert ac.fc(0.001) == "0,001" and ac.fc(10.0) == "10" and ac.fc(0.01) == "0,01"


def test_informe_md_con_resultados_parciales(tmp_path):
    r = {"F3": {"metodo": "x", "por_anio": {"2017": {"prevalencia_personas_pct": 10.82, "prevalencia_hogares_pct": 7.4}}}}
    ruta = tmp_path / "c.md"
    ac.escribir_md(r, ruta)
    texto = ruta.read_text(encoding="utf-8")
    assert "F3" in texto and "10,82 %" in texto and "D1" not in texto


@requiere_datos
def test_i3_con_los_datos_finales():
    r = ac.etapa_i3(ac.Contexto())
    assert r["global"]["personas"] == 121523 and r["global"]["hogares"] == 40832
    assert r["global"]["suma_m2_sobre_suma_m"] >= r["global"]["tamano_medio"]
