"""Pipeline orquestador principal - Punto de entrada único para el proyecto.

Ejecuta el flujo de limpieza reformulado (``src.data_cleaning``) para las
tres fuentes de datos del proyecto -CASEN, Censo 2017 y Censo 2024- y
guarda los dataframes resultantes en ``data/processed/``. Luego entrena y
evalúa los modelos, exporta la sección "Modelo y explicación" del dashboard
(``src.exportar_modelo``) y, como último paso (Fase 5), agrega el riesgo por
comuna y año y construye el dashboard autocontenido en ``dashboard/dist/``.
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
from src.explainability import calcular_shap, muestra_shap
from src.exportar_modelo import exportar_modelo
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


def limpiar_fuentes() -> None:
    """Limpia CASEN, Censo 2017 y Censo 2024 y guarda los CSV en ``data/processed/``."""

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


def main(limpiar: bool = True) -> None:
    """Ejecuta el pipeline completo y exporta los resultados.

    Con ``limpiar=False`` reutiliza los CSV de ``data/processed/`` y corre solo
    modelos, explicabilidad y dashboard.
    """
    if limpiar:
        limpiar_fuentes()
    else:
        print(f"[OK] Limpieza omitida: se usan los CSV de {DIRECTORIO_PROCESADOS}/")

    # --- Integración, modelado y explicabilidad -----------------------------
    try:
        # Sin SMOTE: los modelos compensan el desbalance con class_weight (ver reports/tuning_report.md).
        X_train, X_val, X_test, y_train, y_val, y_test = construir_matriz_ml(aplicar_smote=False)

        modelos = entrenar_modelos(X_train, y_train)
        resultados = evaluar_modelos(modelos, X_test, y_test)

        # SHAP sobre una muestra de 3000 filas del test (random_state 42): con el test
        # completo tardaba ~26 min. La misma muestra se usa en las figuras y en el dashboard.
        X_shap = muestra_shap(X_test)
        shap_values, _ = calcular_shap(modelos["random_forest"], X_shap)
        generar_graficos(resultados, shap_values, X_shap, list(X_shap.columns))

        os.makedirs(DIRECTORIO_MODELOS, exist_ok=True)
        joblib.dump(modelos["random_forest"], os.path.join(DIRECTORIO_MODELOS, "rf_model.joblib"))
        joblib.dump(modelos["logistic_regression"], os.path.join(DIRECTORIO_MODELOS, "lr_model.joblib"))
        print(f"[OK] Modelos guardados en: {DIRECTORIO_MODELOS}")

        # Sección "Modelo y explicación" del dashboard (data/output/modelo_dashboard.json).
        exportar_modelo(modelos=modelos, shap_precalculado=(shap_values, X_shap))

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
    import argparse

    parser = argparse.ArgumentParser(description="Pipeline PMHC: limpieza, modelos, explicabilidad y dashboard.")
    parser.add_argument("--sin-limpieza", action="store_true",
                        help="Reutiliza los CSV de data/processed/ y corre solo modelos, explicabilidad y dashboard "
                             "(se ahorran ~10 min del Censo 2017 cuando la limpieza no cambió).")
    main(limpiar=not parser.parse_args().sin_limpieza)
