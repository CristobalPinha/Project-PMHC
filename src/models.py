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


def construir_pipeline_lr(C: float = 0.1) -> Pipeline:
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
    """Entrena Random Forest y Regresión Logística (con escalado) sobre el train balanceado."""
    try:
        modelo_rf = RandomForestClassifier(
            n_estimators=300,
            max_depth=12,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        )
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
