"""Pipeline orquestador principal - Punto de entrada único para el proyecto.

Ejecuta el flujo de limpieza reformulado (``src.data_cleaning``) para las
tres fuentes de datos del proyecto -CASEN, Censo 2017 y Censo 2024- y
guarda los dataframes resultantes en ``data/processed/``.
"""

import os
from typing import Optional

import pandas as pd

from src.data_cleaning import (
    procesar_censo2017,
    procesar_censo2024,
    procesar_pipeline_casen,
)

DIRECTORIO_PROCESADOS = "data/processed"


def guardar_dataframe(df: Optional[pd.DataFrame], nombre_archivo: str) -> Optional[str]:
    """Guarda un dataframe como CSV en ``data/processed/``, si no es None ni está vacío."""
    if df is None or df.empty:
        print(f"[ADVERTENCIA] Sin datos para guardar: {nombre_archivo}")
        return None

    os.makedirs(DIRECTORIO_PROCESADOS, exist_ok=True)
    ruta = os.path.join(DIRECTORIO_PROCESADOS, nombre_archivo)
    df.to_csv(ruta, index=False)
    print(f"[OK] Guardado: {ruta} ({df.shape[0]} filas x {df.shape[1]} columnas)")
    return ruta


def main() -> None:
    """Ejecuta el pipeline completo de limpieza y exporta los resultados."""

    # --- CASEN (2017, 2022, 2024) -----------------------------------------
    resultados_casen = procesar_pipeline_casen([2017, 2022, 2024])
    for ano, df in resultados_casen.items():
        guardar_dataframe(df, f"casen_{ano}_processed_rm.csv")

    # --- Censo 2017: distribución comunal (microdatos de Viviendas) -------
    df_censo2017 = procesar_censo2017()
    guardar_dataframe(df_censo2017, "censo2017_rm_distribucion_comunal.csv")

    # --- Censo 2024: matrices Redatam consolidadas -------------------------
    try:
        df_censo2024 = procesar_censo2024()
        guardar_dataframe(df_censo2024, "censo2024_rm_matrices_comunales.csv")
    except FileNotFoundError as error:
        print(f"[ERROR] {error}")


if __name__ == "__main__":
    main()
