"""Pruebas de la dirección de los efectos SHAP (src.shap_direccion).

Las piezas se prueban con datos sintéticos; las pruebas que necesitan los CSV procesados o la salida de la
corrida (reports/fase6/shap_direccion.json) se saltan si no están.
"""

import json

import numpy as np
import pandas as pd
import pytest

from src import shap_direccion as sd
from src.features import RUTAS_CASEN, RUTA_CENSO2017

HAY_DATOS = all(pd.io.common.file_exists(r) for r in [*RUTAS_CASEN.values(), RUTA_CENSO2017])
requiere_datos = pytest.mark.skipif(not HAY_DATOS, reason="sin CSV procesados en data/processed/")
requiere_salida = pytest.mark.skipif(not sd.RUTA_JSON.exists(), reason="sin reports/fase6/shap_direccion.json")


# --- piezas con datos sintéticos -----------------------------------------------------------------------------

def test_coma_usa_coma_decimal_y_signo_menos():
    assert sd.coma(0.1018) == "0,102"
    assert sd.coma(-0.05, 2) == "−0,05"
    assert sd.coma(0.0961, 3, signo=True) == "+0,096"
    assert sd.miles(121523) == "121.523"


def test_a_json_convierte_tipos_de_numpy():
    r = sd.a_json({"a": np.float64(0.5), "b": np.int64(3), "c": np.array([1, 2]), "d": np.bool_(True),
                   "e": float("nan")})
    assert r == {"a": 0.5, "b": 3, "c": [1, 2], "d": True, "e": None}
    json.dumps(r)


def test_enjambre_acota_el_desplazamiento_y_separa_puntos_iguales():
    x = np.array([0.0] * 10 + [1.0] * 3)
    y = sd.enjambre(x, alto=0.4)
    assert y.shape == x.shape and np.abs(y).max() <= 0.4 + 1e-12
    assert len(np.unique(y[:10])) == 10          # puntos con el mismo valor no se superponen
    assert sd.enjambre(np.array([])).size == 0


def test_media_por_grupo_agrupa_las_categorias_chicas():
    valores = pd.Series([1.0] * 40 + [-1.0] * 40 + [5.0] * 3 + [7.0] * 2)
    grupos = pd.Series(["A"] * 40 + ["B"] * 40 + ["C"] * 3 + ["D"] * 2)
    filas = sd.media_por_grupo(valores, grupos, ["A", "B", "C", "D"], n_min=30)
    assert [f["grupo"] for f in filas[:2]] == ["A", "B"]
    assert filas[0]["media"] == pytest.approx(1.0) and filas[1]["fraccion_positiva"] == 0.0
    otras = filas[2]
    assert otras["grupo"].startswith("Otras categorías") and otras["n"] == 5
    assert otras["detalle"] == ["C", "D"] and otras["n_por_categoria"] == [3, 2]
    assert otras["media"] == pytest.approx((5 * 3 + 7 * 2) / 5)


def test_grupos_de_separa_a_los_menores_en_escolaridad():
    X = pd.DataFrame({"edad": [10, 20, 50, 70], "esc": [0, 12, 16, 20]})
    grupos, orden = sd.grupos_de("esc", X)
    assert grupos.iloc[0] == sd.ETIQUETA_MENORES and orden[-1] == sd.ETIQUETA_MENORES
    assert list(grupos.iloc[1:]) == ["9 a 12 años", "13 a 16 años", "17 años o más"]
    edad, _ = sd.grupos_de("edad", X)
    assert list(edad) == ["0 a 14 años", "15 a 29 años", "45 a 59 años", "60 años o más"]


def test_comparar_importancias_detecta_cambios_en_el_top():
    base = pd.Series([5, 4, 3, 2, 1, 0.5], index=list("abcdef"), dtype=float)
    igual = base * 2
    cambiado = pd.Series([5, 4, 3, 2, 0.4, 1.5], index=list("abcdef"), dtype=float)
    r = sd.comparar_importancias({"m1": igual, "m2": cambiado, "final": base}, "final", top=5)
    assert r["spearman_vs_referencia"]["m1"] == pytest.approx(1.0)
    assert r["spearman_vs_referencia"]["m2"] < 1.0
    assert r["top5_mismo_conjunto"] is False and r["top5"]["m2"][-1] == "f"
    r2 = sd.comparar_importancias({"m1": igual, "final": base}, "final", top=5)
    assert r2["top5_mismo_conjunto"] and r2["top5_mismo_orden"]


def test_perfil_tipico_toma_la_combinacion_modal_y_la_persona_mediana():
    clave = ["ten_viv", "allega_int"]
    X = pd.DataFrame({"ten_viv": [1, 2, 2, 2, 2], "allega_int": [0, 1, 1, 1, 0],
                      "edad": [30, 20, 40, 60, 40], "esc": [12, 12, 12, 12, 12]}, index=[10, 11, 12, 13, 14])
    pos = sd.perfil_tipico(X, np.ones(len(X), dtype=bool), clave=clave)
    assert pos == 2                                # tenencia 2 con allegamiento, edad igual a la mediana (40)


def test_tamano_minimo_texto_escala_con_el_ancho_final():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.text(0.5, 0.5, "x", fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
    assert sd.tamano_minimo_texto(fig, 5) == pytest.approx(5.0)
    plt.close(fig)


def test_etiquetas_p01_cubren_los_diez_codigos():
    assert sorted(sd.ETIQUETAS_P01) == list(range(1, 11))
    assert sd.ETIQUETAS_P01[4] == "Pieza en casa antigua o en conventillo"
    assert sd.ETIQUETAS_P01[8].startswith("Vivienda colectiva")


# --- salida de la corrida ------------------------------------------------------------------------------------

@requiere_salida
def test_salida_reproduce_la_tabla_y_declara_el_modo():
    r = json.loads(sd.RUTA_JSON.read_text(encoding="utf-8"))
    assert r["verificacion_tabla_4_8"]["reproduce"] is True
    m5 = r["M5"]
    assert m5["feature_perturbation"] == "tree_path_dependent" and m5["model_output"] == "raw"
    assert m5["max_error_aditividad"] < 1e-8
    assert m5["valor_base"] == pytest.approx(m5["valor_base_media_raices"], abs=1e-9)


@requiere_salida
def test_salida_sin_lenguaje_causal_y_con_coma_decimal():
    texto = sd.RUTA_MD.read_text(encoding="utf-8")
    for prohibido in ("causa ", "provoca", "determina el hacinamiento"):
        assert prohibido not in texto.lower()
    assert "0,1018" in texto or "0,102" in texto


@requiere_salida
def test_direccion_de_las_variables_principales():
    r = json.loads(sd.RUTA_JSON.read_text(encoding="utf-8"))
    d = r["E2"]["direccion"]
    ten = {f["grupo"]: f["media"] for f in d["ten_viv"]["por_grupo"]}
    assert ten["Propia"] < 0 < ten["Arrendada"]
    allega = d["allega_int"]["por_grupo"]
    assert allega[0]["media"] < 0 < allega[1]["media"]


# --- con datos -----------------------------------------------------------------------------------------------

@requiere_datos
def test_estabilidad_cv_trae_los_cinco_modelos_si_hay_salida():
    if not sd.RUTA_JSON.exists():
        pytest.skip("sin salida de la corrida")
    d15 = json.loads(sd.RUTA_JSON.read_text(encoding="utf-8")).get("D15")
    if not d15:
        pytest.skip("corrida hecha con --sin-cv")
    assert len(d15["por_modelo"]) == 5
    for m in d15["por_modelo"]:
        assert m["auc_fold"] == pytest.approx(m["auc_fold_corrida"], abs=1e-9)
    assert d15["variables_68"]["spearman_pares_min"] > 0.8
