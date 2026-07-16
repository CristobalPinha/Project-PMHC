"""Entrena Random Forest y Regresión Logística (modelos base, sin optimizar)
para predecir hacinamiento con CASEN 2017/2022/2024.

Uso: python -m src.models
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features import VARIABLES_CONTINUAS, cargar_casen_todos, construir_matriz_features

RANDOM_STATE = 42


@dataclass
class ResultadoModelo:
    nombre: str
    esquema_split: str
    roc_auc: float
    f1: float
    recall: float
    reporte: str
    matriz_confusion: np.ndarray
    mejores_hiperparametros: Optional[dict] = field(default=None)


# Regresión Logística que solo escala las variables continuas (no las dummy).
def _pipeline_logistica(columnas: List[str]) -> Pipeline:
    continuas_presentes = [c for c in VARIABLES_CONTINUAS if c in columnas]
    preprocesador = ColumnTransformer(
        transformers=[("escalar", StandardScaler(), continuas_presentes)],
        remainder="passthrough",
    )
    return Pipeline([
        ("prep", preprocesador),
        ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE)),
    ])


def _entrenar_evaluar(nombre, modelo, X_train, X_test, y_train, y_test, esquema_split) -> ResultadoModelo:
    modelo.fit(X_train, y_train)
    y_pred = modelo.predict(X_test)
    y_proba = modelo.predict_proba(X_test)[:, 1]
    return ResultadoModelo(
        nombre=nombre,
        esquema_split=esquema_split,
        roc_auc=roc_auc_score(y_test, y_proba),
        f1=f1_score(y_test, y_pred),
        recall=recall_score(y_test, y_pred),
        reporte=classification_report(y_test, y_pred, digits=3, zero_division=0),
        matriz_confusion=confusion_matrix(y_test, y_pred),
    )


def _entrenar_ambos(X_train, X_test, y_train, y_test, esquema_split) -> Dict[str, ResultadoModelo]:
    rf = RandomForestClassifier(
        n_estimators=300, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1
    )
    lr = _pipeline_logistica(list(X_train.columns))

    return {
        "RandomForest": _entrenar_evaluar("RandomForest", rf, X_train, X_test, y_train, y_test, esquema_split),
        "RegresionLogistica": _entrenar_evaluar(
            "RegresionLogistica", lr, X_train, X_test, y_train, y_test, esquema_split
        ),
    }


# Separa los datos al azar (85/15), mezclando 2017+2022+2024.
def evaluar_split_aleatorio(X: pd.DataFrame, y: pd.Series) -> Dict[str, ResultadoModelo]:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, stratify=y, random_state=RANDOM_STATE
    )
    return _entrenar_ambos(X_train, X_test, y_train, y_test, "aleatorio_estratificado (85/15)")


# Entrena con 2017+2022 y prueba en 2024, un año que el modelo no vio.
def evaluar_split_temporal(X: pd.DataFrame, y: pd.Series, año: pd.Series) -> Dict[str, ResultadoModelo]:
    train_mask = año.isin([2017, 2022])
    test_mask = año == 2024
    return _entrenar_ambos(
        X[train_mask], X[test_mask], y[train_mask], y[test_mask],
        "temporal (train=2017+2022, test=2024)",
    )


def imprimir_resultados(resultados: Dict[str, ResultadoModelo]) -> None:
    for r in resultados.values():
        print(f"\n--- {r.nombre} | split: {r.esquema_split} ---")
        print(f"ROC-AUC={r.roc_auc:.3f}  F1={r.f1:.3f}  Recall={r.recall:.3f}")
        print(f"Matriz de confusion:\n{r.matriz_confusion}")
        print(r.reporte)


def main() -> None:
    df = cargar_casen_todos()
    X, y = construir_matriz_features(df)
    print(f"[OK] Dataset combinado CASEN 2017+2022+2024: {X.shape[0]} filas, {X.shape[1]} features")
    print(f"[OK] Prevalencia hacinamiento: {y.mean():.2%}")

    print("\n" + "=" * 70)
    print("BASELINE - Split aleatorio estratificado")
    print("=" * 70)
    imprimir_resultados(evaluar_split_aleatorio(X, y))

    print("\n" + "=" * 70)
    print("BASELINE - Split temporal (train=2017+2022, test=2024)")
    print("=" * 70)
    imprimir_resultados(evaluar_split_temporal(X, y, df["año"]))


if __name__ == "__main__":
    main()
