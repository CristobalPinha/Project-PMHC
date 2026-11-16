"""Pruebas de la capa de datos de la Fase 6: ingreso relativo, factor de expansión, umbral y catálogo del Censo.

Las pruebas con datos reales se saltan si no están los CSV de data/processed/.
"""

import numpy as np
import pandas as pd
import pytest

from src.censo_variables import RUTA_CENSO, construir_catalogo
from src.config import UMBRAL_HACINAMIENTO, UMBRAL_HACINAMIENTO_CRITICO_OFICIAL
from src.data_cleaning import agregar_ingreso_relativo, renombrar_factor_expansion
from src.evidencia_hacinamiento import categoria_desde_personas_por_dormitorio
from src.features import (
    COLUMNAS_NO_PREDICTIVAS,
    INGRESO_PREDICTIVO,
    RUTAS_CASEN,
    RUTA_CENSO2017,
    _separar_X_y,
    construir_matriz_ml,
)

HAY_DATOS = all(pd.io.common.file_exists(r) for r in [*RUTAS_CASEN.values(), RUTA_CENSO2017])
requiere_datos = pytest.mark.skipif(not HAY_DATOS, reason="sin CSV procesados en data/processed/")


def _hogares(n=100, escala=1.0):
    """n hogares de 2 personas con ingreso creciente (hogar i gana (i + 1) * escala)."""
    folio = np.repeat(np.arange(n), 2)
    return pd.DataFrame({"folio": folio, "ytotcorh": (folio + 1.0) * escala})


def test_ingreso_relativo_por_hogar_y_balanceado():
    df = agregar_ingreso_relativo(_hogares())
    assert set(df["quintil_ingreso"]) == {1, 2, 3, 4, 5}
    hogares = df.drop_duplicates("folio")
    assert hogares["quintil_ingreso"].value_counts().tolist() == [20] * 5   # quintiles sobre hogares, no personas
    assert (df.groupby("folio")["quintil_ingreso"].nunique() == 1).all()
    assert df["percentil_ingreso"].between(1, 100).all()
    assert (df.groupby("folio")["percentil_ingreso"].nunique() == 1).all()


def test_ingreso_relativo_no_depende_de_la_inflacion():
    """El mismo reparto del ingreso con pesos 50 % más altos da los mismos quintiles y percentiles."""
    a = agregar_ingreso_relativo(_hogares(escala=1.0))
    b = agregar_ingreso_relativo(_hogares(escala=1.5))
    assert (a["quintil_ingreso"] == b["quintil_ingreso"]).all()
    assert (a["percentil_ingreso"] == b["percentil_ingreso"]).all()


def test_ingreso_relativo_empates_comparten_quintil():
    df = pd.DataFrame({"folio": np.arange(10), "ytotcorh": [0.0] * 5 + [100.0] * 5})
    df = agregar_ingreso_relativo(df)
    assert df.loc[df["ytotcorh"] == 0, "quintil_ingreso"].nunique() == 1


def test_factor_expansion_se_renombra():
    df = renombrar_factor_expansion(pd.DataFrame({"expr": [10.0, 20.0], "edad": [3, 4]}))
    assert "factor_expansion" in df.columns and "expr" not in df.columns


def test_ingreso_solo_entra_una_variante():
    df = agregar_ingreso_relativo(_hogares()).assign(
        factor_expansion=1.0, anio=2017, id_hogar=lambda d: d["folio"], hh_d_hacina=0, edad=30)
    df = df.drop(columns="folio")
    X, _ = _separar_X_y(df)
    assert INGRESO_PREDICTIVO == "quintil_ingreso"
    assert "quintil_ingreso" in X.columns
    assert not {"ytotcorh", "percentil_ingreso", "factor_expansion"} & set(X.columns)
    X_nominal, _ = _separar_X_y(df, ingreso="ytotcorh")
    assert "ytotcorh" in X_nominal.columns and "quintil_ingreso" not in X_nominal.columns


def test_factor_expansion_no_es_predictivo():
    assert "factor_expansion" in COLUMNAS_NO_PREDICTIVAS


def test_umbral_hacinamiento_definido():
    assert UMBRAL_HACINAMIENTO == 2.5 and UMBRAL_HACINAMIENTO_CRITICO_OFICIAL == 5.0


def test_categoria_oficial_desde_personas_por_dormitorio():
    numper = pd.Series([2, 5, 7, 5, 6, 3, 4])
    dorm_viv = pd.Series([2, 2, 2, 1, 0, 3, 1])
    v28 = pd.Series([1, 1, 1, 1, 1, np.nan, 2])
    dorm_hogar = pd.Series([np.nan] * 6 + [4])
    cat = categoria_desde_personas_por_dormitorio(numper, dorm_viv, v28, dorm_hogar)
    # 1,0 -> sin; 2,5 -> medio; 3,5 -> alto; 5,0 -> crítico; sin dormitorios -> crítico; 1,0 -> sin; hogar con 4 dormitorios -> sin
    assert cat.tolist() == [1, 2, 3, 4, 4, 1, 1]


@pytest.mark.skipif(not pd.io.common.file_exists(RUTA_CENSO), reason="sin Censo 2017 procesado")
def test_catalogo_censo_tiene_58_variables_y_marca_las_de_hacinamiento():
    cat = construir_catalogo()
    assert len(cat) == 58 and cat["columna"].is_unique
    marcadas = cat[cat["mide_hacinamiento_dormitorios_personas"] != "No"]
    assert len(marcadas) == 21
    assert set(marcadas["variable_origen"]) == {"P04", "CANT_PER", "CANT_HOG"}


@requiere_datos
@pytest.mark.parametrize("anio", [2017, 2022, 2024])
def test_procesados_traen_ingreso_relativo_y_factor(anio):
    df = pd.read_csv(RUTAS_CASEN[anio])
    assert {"ytotcorh", "quintil_ingreso", "percentil_ingreso", "factor_expansion"} <= set(df.columns)
    assert df["factor_expansion"].notna().all() and (df["factor_expansion"] > 0).all()
    hogares = df.drop_duplicates("id_hogar")
    assert set(hogares["quintil_ingreso"]) == {1, 2, 3, 4, 5}
    assert hogares["quintil_ingreso"].value_counts(normalize=True).between(0.19, 0.21).all()


@requiere_datos
def test_matriz_usa_quintil_y_no_ingreso_nominal():
    X_tr, *_ = construir_matriz_ml(aplicar_smote=False)
    assert X_tr.shape[1] == 68                      # 9 CASEN + esc_no_aplica + 58 del Censo
    assert "quintil_ingreso" in X_tr.columns
    assert not {"ytotcorh", "percentil_ingreso", "factor_expansion", "id_hogar"} & set(X_tr.columns)
