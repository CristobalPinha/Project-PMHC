"""Pipeline orquestador principal - Punto de entrada único para el proyecto.

Ejecuta el flujo de limpieza reformulado (``src.data_cleaning``) para las
tres fuentes de datos del proyecto -CASEN, Censo 2017 y Censo 2024- y
guarda los dataframes resultantes en ``data/processed/``. Luego entrena y
evalúa los modelos y, como último paso (Fase 5), agrega el riesgo por comuna
y año y construye el dashboard autocontenido en ``dashboard/dist/``.
"""

import os
from typing import Optional

import joblib
import pandas as pd

from dashboard.build import construir as construir_dashboard
from src.agregacion_comunal import main as agregar_riesgo_comunal
from src.data_cleaning import (
    procesar_censo2017,
    procesar_censo2024,
    procesar_pipeline_casen,
)
from src.explainability import calcular_shap
from src.features import construir_matriz_ml
from src.models import entrenar_modelos, evaluar_modelos
from src.visualization import generar_graficos

DIRECTORIO_PROCESADOS = "data/processed"
DIRECTORIO_MODELOS = "models"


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

    # --- Integración, modelado y explicabilidad -----------------------------
    try:
        # Sin SMOTE: los modelos compensan el desbalance con class_weight (ver reports/tuning_report.md).
        X_train, X_val, X_test, y_train, y_val, y_test = construir_matriz_ml(aplicar_smote=False)

        modelos = entrenar_modelos(X_train, y_train)
        resultados = evaluar_modelos(modelos, X_test, y_test)

        shap_values, _ = calcular_shap(modelos["random_forest"], X_test)
        generar_graficos(resultados, shap_values, X_test, list(X_test.columns))

        os.makedirs(DIRECTORIO_MODELOS, exist_ok=True)
        joblib.dump(modelos["random_forest"], os.path.join(DIRECTORIO_MODELOS, "rf_model.joblib"))
        joblib.dump(modelos["logistic_regression"], os.path.join(DIRECTORIO_MODELOS, "lr_model.joblib"))
        print(f"[OK] Modelos guardados en: {DIRECTORIO_MODELOS}")

    except FileNotFoundError as error:
        print(f"[ERROR] No se pudo construir la matriz ML: {error}")
        return

    # --- Fase 5: riesgo comunal y dashboard -----------------------------------
    try:
        agregar_riesgo_comunal()
        construir_dashboard()
    except FileNotFoundError as error:
        print(f"[ERROR] No se pudo generar el dashboard: {error}")


if __name__ == "__main__":
    main()
