"""Optimización de hiperparámetros (Fase 3.3) para los modelos de hacinamiento
crítico — CASEN 2017/2022/2024.

Complementa a ``src.models`` (modelos base, Fase 3.2): aquí se aplica
``RandomizedSearchCV`` / ``GridSearchCV`` con validación cruzada estratificada
(k=5), tal como se comprometió en el Anteproyecto (Fase 3.3, OE3).

Uso: python -m src.tuning
"""

from typing import Dict

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold

from src.features import cargar_casen_todos, construir_matriz_features
from src.models import (
    RANDOM_STATE,
    ResultadoModelo,
    _pipeline_logistica,
    imprimir_resultados,
)
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    recall_score,
    roc_auc_score,
)

# Métrica que guía la búsqueda: priorizamos Recall/F1 sobre Accuracy,
# consistente con el hallazgo de desbalance severo del EDA.
SCORING = "f1"
N_FOLDS = 5


# Prueba distintas combinaciones de hiperparámetros para el Random Forest.
def optimizar_random_forest(
    X_train: pd.DataFrame, y_train: pd.Series, n_iter: int = 25, scoring: str = SCORING
) -> RandomizedSearchCV:
    param_distributions = {
        "n_estimators": [200, 300, 400, 600],
        "max_depth": [4, 6, 8, 12, None],
        "min_samples_leaf": [1, 2, 5, 10, 20],
        "min_samples_split": [2, 5, 10, 20],
        "max_features": ["sqrt", "log2", 0.5],
    }
    base = RandomForestClassifier(
        class_weight="balanced", random_state=RANDOM_STATE, n_jobs=1
    )
    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    busqueda = RandomizedSearchCV(
        base,
        param_distributions,
        n_iter=n_iter,
        scoring=scoring,
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        refit=True,
    )
    busqueda.fit(X_train, y_train)
    return busqueda


# Prueba distintos valores de regularización (C) para la Regresión Logística.
def optimizar_regresion_logistica(
    X_train: pd.DataFrame, y_train: pd.Series, scoring: str = SCORING
) -> GridSearchCV:
    pipe = _pipeline_logistica(list(X_train.columns))
    param_grid = {"clf__C": [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]}
    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    busqueda = GridSearchCV(
        pipe, param_grid, scoring=scoring, cv=cv, n_jobs=-1, refit=True
    )
    busqueda.fit(X_train, y_train)
    return busqueda


# Evalúa un modelo ya entrenado (no lo vuelve a entrenar).
def _evaluar_entrenado(nombre, modelo_entrenado, X_test, y_test, esquema_split, mejores_hiperparametros) -> ResultadoModelo:
    y_pred = modelo_entrenado.predict(X_test)
    y_proba = modelo_entrenado.predict_proba(X_test)[:, 1]
    return ResultadoModelo(
        nombre=nombre,
        esquema_split=esquema_split,
        roc_auc=roc_auc_score(y_test, y_proba),
        f1=f1_score(y_test, y_pred),
        recall=recall_score(y_test, y_pred),
        reporte=classification_report(y_test, y_pred, digits=3, zero_division=0),
        matriz_confusion=confusion_matrix(y_test, y_pred),
        mejores_hiperparametros=mejores_hiperparametros,
    )


# Optimiza ambos modelos sobre train (con CV) y los evalúa en test.
def evaluar_optimizado(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    esquema_split: str,
) -> Dict[str, ResultadoModelo]:
    busqueda_rf = optimizar_random_forest(X_train, y_train)
    busqueda_lr = optimizar_regresion_logistica(X_train, y_train)

    resultado_rf = _evaluar_entrenado(
        "RandomForest (optimizado)", busqueda_rf.best_estimator_, X_test, y_test,
        esquema_split, busqueda_rf.best_params_,
    )
    resultado_lr = _evaluar_entrenado(
        "RegresionLogistica (optimizada)", busqueda_lr.best_estimator_, X_test, y_test,
        esquema_split, busqueda_lr.best_params_,
    )
    return {"RandomForest": resultado_rf, "RegresionLogistica": resultado_lr}


def main() -> None:
    from sklearn.model_selection import train_test_split

    df = cargar_casen_todos()
    X, y = construir_matriz_features(df)
    print(f"[OK] Dataset combinado CASEN 2017+2022+2024: {X.shape[0]} filas, {X.shape[1]} features")
    print(f"[OK] Optimizando con scoring='{SCORING}', CV estratificada k={N_FOLDS}\n")

    # --- Esquema aleatorio ---------------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, stratify=y, random_state=RANDOM_STATE
    )
    print("=" * 70)
    print("OPTIMIZADO - Split aleatorio estratificado")
    print("=" * 70)
    resultados_aleatorio = evaluar_optimizado(
        X_train, X_test, y_train, y_test, "aleatorio_estratificado (85/15)"
    )
    imprimir_resultados(resultados_aleatorio)
    for r in resultados_aleatorio.values():
        print(f"[Mejores hiperparámetros] {r.nombre}: {r.mejores_hiperparametros}")

    # --- Esquema temporal (train=2017+2022, test=2024) ------------------
    año = df["año"]
    train_mask = año.isin([2017, 2022])
    test_mask = año == 2024
    print("\n" + "=" * 70)
    print("OPTIMIZADO - Split temporal (train=2017+2022, test=2024)")
    print("=" * 70)
    resultados_temporal = evaluar_optimizado(
        X[train_mask], X[test_mask], y[train_mask], y[test_mask],
        "temporal (train=2017+2022, test=2024)",
    )
    imprimir_resultados(resultados_temporal)
    for r in resultados_temporal.values():
        print(f"[Mejores hiperparámetros] {r.nombre}: {r.mejores_hiperparametros}")


if __name__ == "__main__":
    main()
