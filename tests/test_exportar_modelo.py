"""Pruebas de la sección "modelo" del dashboard (src.exportar_modelo).

Las pruebas con datos sintéticos corren siempre. Las que revisan el JSON real
(``data/output/modelo_dashboard.json``) se saltan si no existe.
"""

import json

import numpy as np
import pandas as pd
import pytest

from src.config import RUTA_MODELO_DASHBOARD
from src.exportar_modelo import (
    ETIQUETAS_CASEN,
    VARIABLES_CASEN,
    _categorias,
    construir_correlacion,
    construir_validacion,
    curva_roc,
    etiqueta_limpia,
    grupos_de_codigo,
    nombre_censo,
    quintil_ingreso,
    revisar_codigos,
    tabla_umbrales,
)
from src.features import TARGET


@pytest.fixture
def predicciones():
    rng = np.random.default_rng(0)
    y = rng.random(2000) < 0.1
    proba = np.clip(rng.normal(0.3 + 0.3 * y, 0.15), 0, 1)
    return y.astype(int), proba


# --- umbrales y ROC -------------------------------------------------------------

def test_tabla_umbrales_tiene_101_filas_y_cuadra(predicciones):
    y, proba = predicciones
    tabla = tabla_umbrales(y, proba)
    assert len(tabla) == 101
    assert tabla[0]["umbral"] == 0.0 and tabla[-1]["umbral"] == 1.0
    assert [f["umbral"] for f in tabla] == pytest.approx([i / 100 for i in range(101)])
    for f in tabla:
        assert f["vp"] + f["fn"] == y.sum()
        assert f["fp"] + f["vn"] == len(y) - y.sum()
    assert tabla[0]["fn"] == 0 and tabla[0]["vn"] == 0
    vp = [f["vp"] for f in tabla]
    assert vp == sorted(vp, reverse=True)


def test_curva_roc_va_de_0_0_a_1_1(predicciones):
    y, proba = predicciones
    roc = curva_roc(y, proba)
    assert (roc["fpr"][0], roc["tpr"][0]) == (0.0, 0.0)
    assert (roc["fpr"][-1], roc["tpr"][-1]) == (1.0, 1.0)
    assert 2 <= len(roc["fpr"]) == len(roc["tpr"]) <= 101
    assert roc["fpr"] == sorted(roc["fpr"]) and roc["tpr"] == sorted(roc["tpr"])
    assert 0.5 < roc["auc"] <= 1


# --- libros de códigos ------------------------------------------------------------

def test_libros_tienen_los_tres_anios():
    for variable, por_anio in ETIQUETAS_CASEN.items():
        assert set(por_anio) == {2017, 2022, 2024}, variable


def test_revision_detecta_el_cambio_de_v1_codigo_6():
    cambios = revisar_codigos()
    assert set(cambios) == {"v1"}
    assert [c["codigo"] for c in cambios["v1"]] == [6]
    assert [g["anios"] for g in cambios["v1"][0]["grupos"]] == [[2017], [2022, 2024]]


def test_redaccion_distinta_no_es_cambio_de_significado():
    # "Chilena (Exclusiva)" = "Chile (exclusivamente)"; se muestra la redacción más reciente.
    assert grupos_de_codigo("r1a", 3) == [{"anios": [2017, 2022, 2024], "etiqueta": "Otro país (extranjeros)"}]
    assert len(grupos_de_codigo("v1", 10)) == 1                       # etiqueta truncada en 2017
    assert len(grupos_de_codigo("ten_viv", 4)) == 1                   # "Poseedor / ocupante" = "Poseedor/ocupante"
    assert grupos_de_codigo("v2", 9) == [{"anios": [2017], "etiqueta": "No sabe/no responde"}]


def test_revision_detecta_un_cambio_inventado():
    falsas = {"x": {2017: {1: "Propia"}, 2022: {1: "Arrendada"}, 2024: {1: "Arrendada"}}}
    assert revisar_codigos(falsas)["x"][0]["grupos"] == [
        {"anios": [2017], "etiqueta": "Propia"}, {"anios": [2022, 2024], "etiqueta": "Arrendada"}]


def test_etiqueta_limpia_quita_la_numeracion():
    assert etiqueta_limpia("10. Vivienda precaria") == "Vivienda precaria"
    assert etiqueta_limpia("sin allegamiento interno") == "Sin allegamiento interno"


def test_categorias_separan_por_anio_el_codigo_que_cambia():
    valores = pd.Series([6] * 300 + [1] * 300)
    anios = pd.Series([2017] * 150 + [2024] * 150 + [2017] * 300)
    y = pd.Series([1] * 150 + [0] * 150 + [0] * 300)
    cats = {c["etiqueta"]: c for c in _categorias("v1", valores, anios, y)}
    assert cats["Pieza en casa antigua o conventillo (2017)"]["tasa"] == 1.0
    assert cats["Pieza en casa antigua, en conventillo, en galpón o espacio subdividido (2022 y 2024)"]["tasa"] == 0.0
    assert cats["Casa aislada (no pareada)"]["n"] == 300


def test_categorias_pequenas_se_agrupan():
    valores = pd.Series([1] * 200 + [8] * 10 + [9] * 5)
    anios = pd.Series([2022] * 215)
    y = pd.Series([0] * 200 + [1] * 15)
    cats = _categorias("v1", valores, anios, y)
    otras = cats[-1]
    assert otras["n"] == 15 and otras["tasa"] == 1.0
    assert otras["detalle"] == ["Vivienda tradicional indígena", "Rancho o choza"]
    assert sum(c["n"] for c in cats) == 215


def test_nombre_censo():
    assert "Tipo de vivienda" in nombre_censo("TIPO_VIVIENDA_PROP_4")
    # P03A son los muros y P03B el techo: los nombres de columna están invertidos, las etiquetas no.
    assert "muros" in nombre_censo("MAT_TECHO_PROP_2") and "P03A" in nombre_censo("MAT_TECHO_PROP_2")
    assert "techo" in nombre_censo("MAT_PAREDES_PROP_3") and "P03B" in nombre_censo("MAT_PAREDES_PROP_3")
    assert "percentil 90" in nombre_censo("N_DORMITORIOS_P90")


# --- quintiles, correlación y validación ---------------------------------------------

def test_quintil_por_hogar_y_por_anio():
    hogares = np.repeat(np.arange(100), 2)
    anio = pd.Series(np.where(hogares < 50, 2017, 2024))
    ingreso = pd.Series(np.where(anio == 2017, 1, 10) * (hogares + 1.0))
    grupo = pd.Series(anio.astype(str) + "-" + pd.Series(hogares).astype(str))
    q = quintil_ingreso(ingreso, anio, grupo)
    assert set(q) == {1, 2, 3, 4, 5}
    for a in (2017, 2024):                                # cada año tiene sus propios quintiles
        assert q[anio == a].value_counts().tolist() == [20] * 5
    assert (q.groupby(grupo).nunique() == 1).all()        # mismo quintil para todo el hogar


def test_correlacion_simetrica_con_diagonal_1():
    rng = np.random.default_rng(1)
    X = pd.DataFrame(rng.integers(0, 5, size=(500, len(VARIABLES_CASEN))), columns=VARIABLES_CASEN)
    X["edad"] = rng.integers(0, 90, 500)
    y = pd.Series(rng.integers(0, 2, 500))
    c = construir_correlacion(X, y)
    m = np.array(c["matriz"])
    assert m.shape == (10, 10) and c["claves"][-1] == TARGET
    assert "esc_no_aplica" not in c["claves"]
    assert np.allclose(m, m.T) and np.allclose(np.diag(m), 1.0)
    assert np.all(np.abs(m) <= 1)


def test_asociacion_usa_cramer_en_nominales_y_spearman_en_el_resto():
    rng = np.random.default_rng(5)
    n = 4000
    X = pd.DataFrame(0, index=range(n), columns=VARIABLES_CASEN)
    X["ten_viv"] = rng.integers(1, 5, n)
    X["r1a"] = rng.integers(1, 4, n)
    X["v1"] = rng.integers(1, 11, n)
    X["edad"] = rng.integers(0, 90, n)
    X["esc"] = rng.integers(0, 18, n)
    X["quintil_ingreso"] = rng.integers(1, 6, n)
    # Asociación no monótona con la tenencia (códigos 1 y 4 sí, 2 y 3 no): Spearman casi no la ve, V de Cramér sí.
    y = pd.Series(np.isin(X["ten_viv"], (1, 4)).astype(int))
    c = construir_correlacion(X, y)
    claves = c["claves"]
    m, t = np.array(c["matriz"]), np.array(c["tipos"])
    i, j = claves.index("ten_viv"), claves.index(TARGET)
    assert t[i][j] == t[j][i] == "v" and m[i][j] > 0.9
    spearman = pd.Series(X["ten_viv"]).corr(y, method="spearman")
    assert abs(spearman) < 0.1                                    # el método anterior no lo habría detectado
    assert (t == t.T).all() and c["metodo"] == "mixto"
    k = claves.index("quintil_ingreso")
    assert t[k][claves.index("edad")] == "s" and t[k][j] == "s"   # ordinales y numéricas siguen con Spearman
    for a in range(len(claves)):
        for b in range(len(claves)):
            if t[a][b] == "v":
                assert 0 <= m[a][b] <= 1
                assert claves[a] in c["nominales"] or claves[b] in c["nominales"]
            elif a != b:
                assert claves[a] not in c["nominales"] and claves[b] not in c["nominales"]


def test_correlacion_de_escolaridad_excluye_a_los_menores_de_15():
    rng = np.random.default_rng(2)
    n = 2000
    edad = rng.integers(0, 90, n)
    esc = np.where(edad < 15, 0, rng.integers(0, 18, n))          # menores: 0 por "no aplica"
    y = pd.Series(np.where(edad < 15, rng.random(n) < 0.5, rng.random(n) < 0.05).astype(int))
    X = pd.DataFrame(0, index=range(n), columns=VARIABLES_CASEN)
    X["edad"], X["esc"] = edad, esc
    X["esc_no_aplica"] = (edad < 15).astype(int)
    c = construir_correlacion(X, y)
    r_esc = c["matriz"][c["claves"].index("esc")][c["claves"].index(TARGET)]
    # Entre personas de 15 años o más la escolaridad no se asocia con y (aquí es independiente).
    assert abs(r_esc) < 0.1
    # Con los ceros de los menores incluidos saldría una correlación negativa fuerte.
    r_con_ceros = pd.Series(esc).corr(y, method="spearman")
    assert r_con_ceros < -0.1


def test_validacion_lee_los_json_y_avisa_si_faltan(tmp_path):
    def guardar(nombre, auc_a, auc_t, clave):
        ruta = tmp_path / nombre
        ruta.write_text(json.dumps({e: {"modelos": {clave: {"evaluacion": {"auc_roc": a}}}}
                                    for e, a in (("aleatorio", auc_a), ("temporal", auc_t))}), encoding="utf-8")
        return ruta
    filas, avisos = construir_validacion(guardar("sin.json", 0.83, 0.78, "rf_final_sin_agrupar"),
                                    guardar("hogar.json", 0.79, 0.77, "random_forest"))
    assert [f["auc_roc"] for f in filas] == [0.83, 0.79, 0.77] and avisos == []
    filas, avisos = construir_validacion(tmp_path / "no_existe.json", tmp_path / "hogar.json")
    assert len(filas) == 2 and len(avisos) == 1


# --- JSON real (se salta si no está) -------------------------------------------------------

@pytest.fixture(scope="module")
def modelo_real():
    if not RUTA_MODELO_DASHBOARD.exists():
        pytest.skip("sin data/output/modelo_dashboard.json")
    return json.loads(RUTA_MODELO_DASHBOARD.read_text(encoding="utf-8"))


def test_real_tiene_todas_las_claves(modelo_real):
    for clave in ("generado", "configuracion", "datos", "prevalencia_anio", "variables", "desempeno", "validacion",
                  "roc", "umbrales", "umbral_validacion", "shap_importancia", "shap_dependencia", "descriptivo",
                  "correlacion", "avisos"):
        assert clave in modelo_real, clave


def test_real_desempeno_y_umbrales(modelo_real):
    m = modelo_real
    assert {(d["modelo"], d["esquema"]) for d in m["desempeno"]} == {
        (a, b) for a in ("random_forest", "regresion_logistica") for b in ("aleatorio", "temporal")}
    for d in m["desempeno"]:
        for k in ("auc_roc", "average_precision", "f1", "precision", "recall"):
            assert 0 <= d[k] <= 1
    positivos = m["datos"]["positivos_test"]
    for modelo in ("random_forest", "regresion_logistica"):
        tabla = m["umbrales"][modelo]
        assert len(tabla) == 101
        assert all(f["vp"] + f["fn"] == positivos for f in tabla)
        assert all(f["vp"] + f["fn"] + f["fp"] + f["vn"] == m["datos"]["n_test"] for f in tabla)
        roc = m["roc"][modelo]
        assert (roc["fpr"][0], roc["tpr"][0], roc["fpr"][-1], roc["tpr"][-1]) == (0, 0, 1, 1)
        assert 80 <= len(roc["fpr"]) <= 101
        assert 0 < m["umbral_validacion"][modelo] < 1
    # La evaluación por persona (con filtración) es la más alta; las otras dos van por hogar.
    aucs = [v["auc_roc"] for v in m["validacion"]]
    assert aucs[0] == max(aucs) and len(aucs) == 3


def test_real_shap_descriptivo_y_correlacion(modelo_real):
    m = modelo_real
    claves = [s["clave"] for s in m["shap_importancia"]]
    assert sorted(claves) == sorted(VARIABLES_CASEN + ["censo"])
    assert len(next(s for s in m["shap_importancia"] if s["clave"] == "censo")["detalle"]) == 5
    assert len(m["shap_dependencia"]) == 5
    assert {d["clave"] for d in m["descriptivo"]} == {
        "ten_viv", "allega_int", "allega_ext", "v1", "v2", "r1a", "ingreso", "esc", "edad"}
    for d in m["descriptivo"]:
        assert all(0 <= c["tasa"] <= 1 and c["n"] > 0 for c in d["categorias"])
        assert not any(c["etiqueta"].startswith("Código") for c in d["categorias"])
    r1a = next(d for d in m["descriptivo"] if d["clave"] == "r1a")
    assert [c["etiqueta"] for c in r1a["categorias"]] == [
        "Chile (exclusivamente)", "Chile y otro país", "Otro país (extranjeros)"]
    matriz = np.array(m["correlacion"]["matriz"])
    assert matriz.shape == (10, 10) and np.allclose(matriz, matriz.T) and np.allclose(np.diag(matriz), 1)
    assert sum(p["personas"] for p in m["prevalencia_anio"]) == m["datos"]["personas"]
    assert m["avisos"]
