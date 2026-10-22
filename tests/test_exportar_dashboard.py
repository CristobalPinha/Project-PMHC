"""Pruebas del contrato de datos del dashboard y del build autocontenido.

Las pruebas con datos sintéticos corren siempre. Las que usan la geometría
real o ``riesgo_comunal.csv`` se saltan si esos archivos no están.
"""

import json
import re

import pandas as pd
import pytest

from dashboard.build import MARCA_DATOS, MARCA_ESTILOS, MARCA_SCRIPTS, ensamblar
from src.config import N_COMUNAS_RM, N_MINIMO_CONFIABLE, RUTA_GEOMETRIA_COMUNAL, RUTA_RIESGO_COMUNAL
from src.exportar_dashboard import (
    ESQUEMA,
    ContratoInvalido,
    cargar_geometria,
    cargar_modelo,
    construir_contrato,
    exportar,
    intervalo_wilson,
)

ANILLO = [[-70.6, -33.4], [-70.5, -33.4], [-70.5, -33.5], [-70.6, -33.4]]


def _comunas(*cuts):
    return [{"cut": c, "nombre": f"Comuna {c}", "rings": [ANILLO]} for c in cuts]


def _agg(filas):
    return pd.DataFrame(filas, columns=["comuna", "anio", "n_personas", "tasa_observada", "riesgo_predicho"])


# --- intervalo de Wilson ------------------------------------------------------

def test_wilson_contiene_la_proporcion_y_queda_en_rango():
    inf, sup = intervalo_wilson(0.2, 500)
    assert 0 <= inf < 0.2 < sup <= 1
    assert sup - inf == pytest.approx(0.0705, abs=0.002)


def test_wilson_en_los_extremos_no_sale_de_0_1():
    assert intervalo_wilson(0.0, 100)[0] == 0.0
    assert intervalo_wilson(1.0, 100)[1] == 1.0


def test_wilson_es_mas_ancho_con_menos_casos():
    ancho = lambda n: (lambda i: i[1] - i[0])(intervalo_wilson(0.1, n))
    assert ancho(100) > ancho(1000)


# --- contrato -----------------------------------------------------------------

def test_contrato_basico():
    agg = _agg([
        (13101, 2017, 300, 0.10, 0.12),
        (13101, 2024, 100, 0.05, 0.06),
        (13102, 2017, 100, 0.30, 0.25),
        (13102, 2024, 300, 0.20, 0.22),
    ])
    c = construir_contrato(agg, _comunas(13101, 13102), generado="2026-10-21T00:00:00+00:00")

    assert c["esquema"] == ESQUEMA
    assert c["meta"]["anios"] == [2017, 2024]
    assert len(c["series"]) == 4
    serie = next(s for s in c["series"] if s["cut"] == 13101 and s["anio"] == 2024)
    assert serie["ic_inf"] <= serie["observado"] <= serie["ic_sup"]
    assert serie["baja_precision"] == (100 < N_MINIMO_CONFIABLE)

    # Promedio regional ponderado por personas: (300*0.12 + 100*0.25) / 400
    reg_2017 = next(r for r in c["regional"] if r["anio"] == 2017)
    assert reg_2017["riesgo"] == pytest.approx(0.1525)
    assert reg_2017["n"] == 400


def test_contrato_avisa_comunas_sin_dato():
    agg = _agg([(13101, 2017, 300, 0.1, 0.1)])
    c = construir_contrato(agg, _comunas(13101, 13102))
    assert any("13102" in a for a in c["meta"]["avisos"])


def test_nombres_del_csv_prevalecen_sobre_la_geometria():
    agg = _agg([(13101, 2017, 300, 0.1, 0.1)]).assign(comuna_nombre="Santiago")
    c = construir_contrato(agg, _comunas(13101))
    assert c["comunas"][0]["nombre"] == "Santiago"


@pytest.mark.parametrize("filas, mensaje", [
    ([(13101, 2017, 300, 1.5, 0.1)], "tasa_observada"),
    ([(13101, 2017, 300, 0.1, -0.1)], "riesgo_predicho"),
    ([(13101, 2017, 0, 0.1, 0.1)], "n_personas"),
    ([(13101, 2017, 300, 0.1, 0.1), (13101, 2017, 200, 0.2, 0.2)], "duplicados"),
    ([(99999, 2017, 300, 0.1, 0.1)], "sin geometría"),
])
def test_contrato_rechaza_datos_invalidos(filas, mensaje):
    with pytest.raises(ContratoInvalido, match=mensaje):
        construir_contrato(_agg(filas), _comunas(13101))


def test_contrato_rechaza_columnas_faltantes():
    with pytest.raises(ContratoInvalido, match="Faltan columnas"):
        construir_contrato(pd.DataFrame({"comuna": [13101]}), _comunas(13101))


# --- build --------------------------------------------------------------------

def test_ensamblar_incrusta_todo_y_escapa_cierres_de_script():
    agg = _agg([(13101, 2017, 300, 0.1, 0.1)])
    contrato = construir_contrato(agg, [{"cut": 13101, "nombre": "</script><b>", "rings": [ANILLO]}])
    html = ensamblar(contrato)

    for marca in (MARCA_ESTILOS, MARCA_DATOS, MARCA_SCRIPTS):
        assert marca not in html
    bloque = re.search(r'<script id="pmhc-datos" type="application/json">(.*?)</script>', html, re.S).group(1)
    assert json.loads(bloque)["comunas"][0]["nombre"] == "</script><b>"
    assert "PMHC.datos" in html and "--superficie" in html


def test_fuentes_incrustadas_sin_dependencias_externas():
    contrato = construir_contrato(_agg([(13101, 2017, 300, 0.1, 0.1)]), _comunas(13101))
    html = ensamblar(contrato)
    assert html.count("data:font/woff2;base64,") == 5
    assert 'url("fuentes/' not in html
    assert "fonts.googleapis.com" not in html


def test_asistente_solo_si_se_pide():
    contrato = construir_contrato(_agg([(13101, 2017, 300, 0.1, 0.1)]), _comunas(13101))
    sin = ensamblar(contrato)
    con = ensamblar(contrato, con_asistente=True)
    assert 'id="asistente"' not in sin and "PMHC.vistas.asistente" not in sin
    assert 'id="asistente"' in con and "PMHC.vistas.asistente" in con
    # app.js debe seguir siendo el último script en ambos casos
    assert con.rindex("// --- js/app.js ---") > con.rindex("// --- js/asistente.js ---")


# --- sección opcional "modelo" ------------------------------------------------------

@pytest.mark.skipif(not (RUTA_GEOMETRIA_COMUNAL.exists() and RUTA_RIESGO_COMUNAL.exists()),
                    reason="sin geometría o riesgo comunal")
def test_exportar_incrusta_el_modelo_solo_si_existe(tmp_path):
    ruta = tmp_path / "modelo.json"
    assert "modelo" not in exportar(ruta_modelo=ruta)          # archivo inexistente: se omite
    assert "modelo" not in exportar(ruta_modelo=None)
    ruta.write_text(json.dumps({"avisos": ["x"]}), encoding="utf-8")
    assert exportar(ruta_modelo=ruta)["modelo"] == {"avisos": ["x"]}


def test_cargar_modelo_rechaza_lo_que_no_es_objeto(tmp_path):
    assert cargar_modelo(tmp_path / "no_existe.json") is None
    ruta = tmp_path / "lista.json"
    ruta.write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(ContratoInvalido, match="objeto JSON"):
        cargar_modelo(ruta)


def test_ensamblar_conserva_la_seccion_modelo():
    contrato = construir_contrato(_agg([(13101, 2017, 300, 0.1, 0.1)]), _comunas(13101))
    contrato["modelo"] = {"datos": {"personas": 10}, "avisos": ["</script>"]}
    bloque = re.search(r'<script id="pmhc-datos" type="application/json">(.*?)</script>', ensamblar(contrato), re.S).group(1)
    assert json.loads(bloque)["modelo"]["avisos"] == ["</script>"]


# --- datos reales (se saltan si no están) ---------------------------------------

@pytest.mark.skipif(not RUTA_GEOMETRIA_COMUNAL.exists(), reason="sin geometría comunal")
def test_geometria_tiene_las_52_comunas_de_la_rm():
    comunas = cargar_geometria()
    assert len(comunas) == N_COMUNAS_RM
    assert all(13101 <= c["cut"] <= 13605 for c in comunas)


@pytest.mark.skipif(not RUTA_RIESGO_COMUNAL.exists(), reason="sin data/output/riesgo_comunal.csv")
def test_riesgo_comunal_real_cumple_el_contrato():
    c = exportar()
    assert len(c["series"]) == N_COMUNAS_RM * len(c["meta"]["anios"])
    assert c["meta"]["avisos"] == []
