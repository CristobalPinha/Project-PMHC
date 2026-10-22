"""Entrenamiento y evaluación comparativa: Random Forest vs Regresión Logística.

Eje central del "Análisis Comparativo de Modelos Predictivos" del título de
tesis (Sección 6 de las Reglas de Negocio del proyecto).
"""

from typing import Dict

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42

# Configuración final (reports/tuning_report.md, sección 5). src.tuning eligió
# profundidad 6 por AUC-ROC (CV agrupada por hogar, 0,804 ± 0,012); con
# profundidad 12 el AUC queda dentro de esa variación (0,801 fuera de muestra
# frente a 0,805) y el riesgo comunal agregado reproduce mejor las tasas
# observadas (correlación entre comunas 0,83 a 0,86 frente a 0,75 a 0,84).
# El balanceo es solo class_weight="balanced" (sin SMOTE), que superó a SMOTE.
RF_PARAMS = dict(
    n_estimators=400,
    max_depth=12,
    min_samples_leaf=5,
    min_samples_split=5,
    max_features=0.5,
    class_weight="balanced",
    random_state=RANDOM_STATE,
    n_jobs=-1,
)
LR_C = 0.01


def construir_random_forest() -> RandomForestClassifier:
    """Random Forest con la configuración optimizada (``RF_PARAMS``)."""
    return RandomForestClassifier(**RF_PARAMS)


def construir_pipeline_lr(C: float = LR_C) -> Pipeline:
    """Pipeline StandardScaler + Regresión Logística (class_weight='balanced').

    Centraliza la construcción del pipeline para que ``entrenar_modelos`` y
    la optimización de hiperparámetros en ``src.tuning`` compartan la misma
    definición base (solo varía ``C``).
    """
    return Pipeline([
        ("scaler", StandardScaler()),
        # Penalización L2 por defecto; no se pasa `penalty` porque scikit-learn
        # lo deja obsoleto desde la 1.8 (se elimina en la 1.10).
        ("clf", LogisticRegression(
            C=C,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            max_iter=1000,
        )),
    ])


def entrenar_modelos(X_train: pd.DataFrame, y_train: pd.Series) -> Dict[str, object]:
    """Entrena Random Forest y Regresión Logística (con escalado) con la configuración optimizada.

    Ambos compensan el desbalance con ``class_weight="balanced"``, así que
    ``X_train`` debe venir sin SMOTE (``construir_matriz_ml(aplicar_smote=False)``).
    """
    try:
        modelo_rf = construir_random_forest()
        modelo_rf.fit(X_train, y_train)
        print("[OK] Random Forest entrenado")

        modelo_lr = construir_pipeline_lr()
        modelo_lr.fit(X_train, y_train)
        print("[OK] Regresión Logística entrenada")

    except Exception as error:
        print(f"[ERROR] Falló el entrenamiento de modelos: {error}")
        raise

    return {"random_forest": modelo_rf, "logistic_regression": modelo_lr}


def evaluar_modelos(
    modelos: Dict[str, object], X_test: pd.DataFrame, y_test: pd.Series
) -> Dict[str, Dict[str, object]]:
    """Calcula AUC-ROC, F1, Precisión, Recall y matriz de confusión por modelo.

    Nota: dado el desbalance severo de clases (~8-10% positivos), Accuracy
    no se reporta como métrica principal; se prioriza Recall y AUC-ROC.
    """
    resultados: Dict[str, Dict[str, object]] = {}

    for nombre, modelo in modelos.items():
        try:
            y_pred = modelo.predict(X_test)
            y_proba = modelo.predict_proba(X_test)[:, 1]

            resultados[nombre] = {
                "auc_roc": roc_auc_score(y_test, y_proba),
                "f1": f1_score(y_test, y_pred),
                "precision": precision_score(y_test, y_pred, zero_division=0),
                "recall": recall_score(y_test, y_pred),
                "confusion_matrix": confusion_matrix(y_test, y_pred),
                "y_pred": y_pred,
                "y_proba": y_proba,
                "y_true": np.asarray(y_test),
            }
        except Exception as error:
            print(f"[ERROR] Falló la evaluación de '{nombre}': {error}")
            continue

    print(f"\n{'=' * 60}")
    print("Resumen comparativo de modelos")
    print(f"{'=' * 60}")
    print(f"{'Modelo':<22}{'AUC-ROC':>10}{'F1':>10}{'Precisión':>12}{'Recall':>10}")
    for nombre, metricas in resultados.items():
        print(
            f"{nombre:<22}{metricas['auc_roc']:>10.4f}{metricas['f1']:>10.4f}"
            f"{metricas['precision']:>12.4f}{metricas['recall']:>10.4f}"
        )

    return resultados
