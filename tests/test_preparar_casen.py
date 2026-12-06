"""La limpieza debe detenerse si el CSV crudo de CASEN no es la base oficial completa."""

import zipfile

import pandas as pd
import pytest

from src.data_cleaning import procesar_casen
from src.preparar_casen import COLUMNAS_OBLIGATORIAS, columnas_faltantes, preparar


def _base_oficial(n=4):
    return pd.DataFrame({
        "folio": range(n), "o": [1] * n, "expr": [100.0] * n, "ytotcorh": [500000.0] * n,
        "estrato": [1310111] * n, "region": [13] * n, "hh_d_hacina_2015": [0, 1] * (n // 2),
    })


def test_columnas_faltantes_detecta_folio_y_expr():
    reducido = _base_oficial().drop(columns=["folio", "expr"])
    assert columnas_faltantes(reducido.columns) == ["folio", "expr"]


def test_columnas_faltantes_acepta_objetivo_ya_renombrado():
    df = _base_oficial().rename(columns={"hh_d_hacina_2015": "hh_d_hacina"})
    assert columnas_faltantes(df.columns) == []


def test_procesar_casen_se_detiene_con_csv_reducido(tmp_path):
    ruta = tmp_path / "casen_2017.csv"
    _base_oficial().drop(columns=["folio", "expr"]).to_csv(ruta, index=False)
    with pytest.raises(ValueError, match="folio") as error:
        procesar_casen(2017, str(ruta))
    assert "src.preparar_casen" in str(error.value)


def test_preparar_convierte_dta_dentro_de_zip(tmp_path):
    dta = tmp_path / "casen_2017.dta"
    _base_oficial().to_stata(dta, write_index=False)
    zip_ = tmp_path / "casen_2017.dta.zip"
    with zipfile.ZipFile(zip_, "w") as z:
        z.write(dta, arcname="casen_2017.dta")
    salida = preparar(2017, zip_, dir_salida=tmp_path / "raw")
    leido = pd.read_csv(salida)
    assert set(COLUMNAS_OBLIGATORIAS) <= set(leido.columns)
    assert len(leido) == 4


def test_preparar_rechaza_base_incompleta(tmp_path):
    dta = tmp_path / "reducida.dta"
    _base_oficial().drop(columns=["expr"]).to_stata(dta, write_index=False)
    with pytest.raises(ValueError, match="expr"):
        preparar(2022, dta, dir_salida=tmp_path / "raw")
