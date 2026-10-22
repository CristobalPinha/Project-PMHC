"""Pruebas de la limpieza CASEN: variable objetivo sin imputar, escolaridad de menores y esquema.

Las pruebas con datos reales se saltan si no están los CSV de data/processed/.
"""

import pandas as pd
import pytest

from src.data_cleaning import (
    ESQUEMA_ESTANDAR,
    excluir_objetivo_faltante,
    imputar_valores_faltantes_casen,
    tratar_escolaridad_menores,
)
from src.features import RUTAS_CASEN

HAY_PROCESADOS = all(pd.io.common.file_exists(r) for r in RUTAS_CASEN.values())


def _df():
    return pd.DataFrame({
        "edad": pd.array([5, 14, 15, 40, 70, 30], dtype="Int64"),
        "esc": pd.array([None, None, 8, None, 4, 16], dtype="Int64"),
        "hh_d_hacina": pd.array([0, 1, None, 0, 1, 0], dtype="Int64"),
    })


def test_objetivo_faltante_se_excluye():
    df = excluir_objetivo_faltante(_df())
    assert len(df) == 5
    assert df["hh_d_hacina"].notna().all()


def test_objetivo_no_se_imputa():
    df = imputar_valores_faltantes_casen(_df())
    assert df["hh_d_hacina"].isna().sum() == 1


def test_escolaridad_menores_es_explicita():
    df = tratar_escolaridad_menores(_df())
    menores = df["edad"] < 15
    assert (df.loc[menores, "esc"] == 0).all()
    assert (df.loc[menores, "esc_no_aplica"] == 1).all()
    assert (df.loc[~menores, "esc_no_aplica"] == 0).all()


def test_escolaridad_adulta_usa_mediana_de_adultos():
    df = tratar_escolaridad_menores(_df())
    # Adultos con dato: 8, 4, 16 -> mediana 8 (no se mezclan los menores).
    assert df.loc[df["edad"] == 40, "esc"].iloc[0] == 8
    assert df["esc"].notna().all()


def test_esquema_solo_renombres_vigentes():
    assert ESQUEMA_ESTANDAR == {"o": "id_persona", "hh_d_hacina_2015": "hh_d_hacina"}


@pytest.mark.skipif(not HAY_PROCESADOS, reason="sin CSV procesados en data/processed/")
@pytest.mark.parametrize("anio", [2017, 2022, 2024])
def test_procesados_reales(anio):
    df = pd.read_csv(RUTAS_CASEN[anio])
    assert df["hh_d_hacina"].notna().all()
    assert df["comuna"].nunique() == 52
    menores = df["edad"] < 15
    assert (df.loc[menores, "esc"] == 0).all() and (df.loc[menores, "esc_no_aplica"] == 1).all()
    # El objetivo es del hogar: igual para todos sus integrantes (antes la imputación lo rompía).
    assert (df.groupby("id_hogar")["hh_d_hacina"].nunique() == 1).all()
