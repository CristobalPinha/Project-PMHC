"""Pruebas de la matriz de features: join comunal, columnas y separación por hogar.

Las pruebas con datos reales se saltan si no están los CSV de data/processed/.
"""

import pandas as pd
import pytest

from src.features import (
    COLUMNAS_NO_PREDICTIVAS,
    RUTAS_CASEN,
    RUTA_CENSO2017,
    _separar_por_hogar,
    construir_matriz_ml,
    construir_matriz_ml_temporal,
    grupos_hogar,
)

HAY_DATOS = all(pd.io.common.file_exists(r) for r in [*RUTAS_CASEN.values(), RUTA_CENSO2017])
requiere_datos = pytest.mark.skipif(not HAY_DATOS, reason="sin CSV procesados en data/processed/")


def _df_sintetico():
    # 6 hogares de 3 personas; el hogar 2017-1 y el 2022-1 son distintos aunque compartan folio.
    filas = [(anio, folio, persona) for anio in (2017, 2022) for folio in (1, 2, 3) for persona in range(3)]
    return pd.DataFrame(filas, columns=["anio", "id_hogar", "persona"])


def test_grupos_hogar_distingue_anio():
    g = grupos_hogar(_df_sintetico())
    assert g.nunique() == 6
    assert g.iloc[0] == "2017-1"


def test_grupos_hogar_sin_id_usa_cada_fila():
    g = grupos_hogar(_df_sintetico().drop(columns="id_hogar"))
    assert g.nunique() == 18


def test_separar_por_hogar_no_reparte_hogares():
    df = _df_sintetico()
    g = grupos_hogar(df)
    y = pd.Series([0, 1] * 9)
    _, _, _, _, ga, gb = _separar_por_hogar(df, y, g, 0.34, random_state=0)
    assert set(ga).isdisjoint(gb)
    assert len(ga) % 3 == 0 and len(gb) % 3 == 0


def test_id_hogar_no_es_variable_predictiva():
    assert "id_hogar" in COLUMNAS_NO_PREDICTIVAS


@requiere_datos
def test_matriz_aleatoria_sin_hogares_compartidos():
    X_tr, X_val, X_te, y_tr, y_val, y_te, g_tr = construir_matriz_ml(aplicar_smote=False, devolver_grupos=True)
    # 9 variables CASEN + indicador esc_no_aplica + 58 del Censo 2017
    assert X_tr.shape[1] == 68
    assert "id_hogar" not in X_tr.columns and "esc_no_aplica" in X_tr.columns
    # 121.933 personas de la RM menos 410 sin dato de hacinamiento (excluidas)
    assert len(X_tr) + len(X_val) + len(X_te) == 121523
    # Reconstruir los grupos de val y test para comprobar que no comparten hogares con train.
    from src.features import _construir_dataframe_unido
    grupos = grupos_hogar(_construir_dataframe_unido())
    assert set(g_tr).isdisjoint(grupos.loc[X_val.index])
    assert set(g_tr).isdisjoint(grupos.loc[X_te.index])
    assert set(grupos.loc[X_val.index]).isdisjoint(grupos.loc[X_te.index])
    for y in (y_tr, y_val, y_te):
        assert y.mean() == pytest.approx(0.0874, abs=0.01)


@requiere_datos
def test_matriz_temporal_prueba_en_2024():
    X_tr, X_val, X_te, y_tr, y_val, y_te, g_tr = construir_matriz_ml_temporal(aplicar_smote=False, devolver_grupos=True)
    assert len(X_te) == 40609   # CASEN 2024 RM: 40.658 personas menos 49 sin dato de hacinamiento
    assert all(g.startswith(("2017-", "2022-")) for g in g_tr)


def test_devolver_grupos_exige_sin_smote():
    with pytest.raises(ValueError):
        construir_matriz_ml(aplicar_smote=True, devolver_grupos=True)


# --- Cruce con el Censo 2017 ------------------------------------------------

def _censo_sintetico(tmp_path):
    ruta = tmp_path / "censo.csv"
    pd.DataFrame({
        "COMUNA": [13101, 13102],
        "COMUNA_NOMBRE": ["Santiago", "Cerrillos"],
        "N_VIVIENDAS": [100, 200],
    }).to_csv(ruta, index=False)
    return str(ruta)


def test_cruce_con_censo_es_por_comuna(tmp_path):
    from src.features import _unir_con_censo

    casen = pd.DataFrame({"comuna": [13101, 13102, 13102], "x": [1, 2, 3]})
    unido = _unir_con_censo(casen, _censo_sintetico(tmp_path))
    assert len(unido) == 3
    # cada registro recibe el valor de su propia comuna, no una constante
    assert unido.sort_values("x")["N_VIVIENDAS"].tolist() == [100, 200, 200]


def test_cruce_sin_comuna_lanza_error(tmp_path):
    from src.features import _unir_con_censo

    with pytest.raises(ValueError, match="comuna"):
        _unir_con_censo(pd.DataFrame({"x": [1, 2]}), _censo_sintetico(tmp_path))


def test_cruce_advierte_si_pierde_registros(tmp_path):
    from src.features import _unir_con_censo

    casen = pd.DataFrame({"comuna": [13101, 99999], "x": [1, 2]})
    with pytest.warns(UserWarning, match="perdió"):
        unido = _unir_con_censo(casen, _censo_sintetico(tmp_path))
    assert len(unido) == 1
