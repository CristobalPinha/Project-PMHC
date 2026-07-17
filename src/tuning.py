"""Optimización de hiperparámetros (Fase 3.3) para los modelos de hacinamiento
crítico — CASEN 2017/2022/2024 + Censo 2017 comunal.

Complementa a ``src.models`` (modelos base, Fase 3.2): aquí se aplica
``RandomizedSearchCV`` / ``GridSearchCV`` con validación cruzada estratificada
(k=5), tal como se comprometió en el Anteproyecto (Fase 3.3, OE3). Reutiliza
la matriz de features de ``src.features`` (join comunal CASEN-Censo, SMOTE
sobre train) y el resumen de métricas de ``src.models.evaluar_modelos``.

Uso: python -m src.tuning
"""

from typing import Dict

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold

from src.features import construir_matriz_ml, construir_matriz_ml_temporal
from src.models import RANDOM_STATE, construir_pipeline_lr, evaluar_modelos

# Métrica que guía la búsqueda: priorizamos Recall/F1 sobre Accuracy,
# consistente con el desbalance severo de clases (~8-10% positivos).
SCORING = "f1"
N_FOLDS = 5


def optimizar_random_forest(
    X_train: pd.DataFrame, y_train: pd.Series, n_iter: int = 25, scoring: str = SCORING
) -> RandomizedSearchCV:
    """Búsqueda aleatoria de hiperparámetros para Random Forest con CV estratificada."""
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


def optimizar_regresion_logistica(
    X_train: pd.DataFrame, y_train: pd.Series, scoring: str = SCORING
) -> GridSearchCV:
    """Búsqueda en grilla del parámetro de regularización C para Regresión Logística."""
    pipe = construir_pipeline_lr()
    param_grid = {"clf__C": [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]}
    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    busqueda = GridSearchCV(
        pipe, param_grid, scoring=scoring, cv=cv, n_jobs=-1, refit=True
    )
    busqueda.fit(X_train, y_train)
    return busqueda


def evaluar_optimizado(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> Dict[str, Dict[str, object]]:
    """Optimiza ambos modelos sobre train (con CV) y los evalúa en test.

    Retorna el mismo formato dict que ``src.models.evaluar_modelos`` (uno
    puede alimentar directamente ``src.visualization.generar_graficos``),
    e imprime los mejores hiperparámetros encontrados por cada búsqueda.
    """
    busqueda_rf = optimizar_random_forest(X_train, y_train)
    busqueda_lr = optimizar_regresion_logistica(X_train, y_train)

    print(f"[Mejores hiperparámetros] Random Forest: {busqueda_rf.best_params_}")
    print(f"[Mejores hiperparámetros] Regresión Logística: {busqueda_lr.best_params_}")

    modelos_optimizados = {
        "random_forest_optimizado": busqueda_rf.best_estimator_,
        "logistic_regression_optimizada": busqueda_lr.best_estimator_,
    }
    return evaluar_modelos(modelos_optimizados, X_test, y_test)


def main() -> None:
    print("=" * 70)
    print(f"OPTIMIZADO - Split aleatorio estratificado, scoring='{SCORING}', CV k={N_FOLDS}")
    print("=" * 70)
    X_train, _, X_test, y_train, _, y_test = construir_matriz_ml()
    evaluar_optimizado(X_train, X_test, y_train, y_test)

    print("\n" + "=" * 70)
    print(f"OPTIMIZADO - Split temporal (train=2017+2022, test=2024), scoring='{SCORING}'")
    print("=" * 70)
    X_train_t, _, X_test_t, y_train_t, _, y_test_t = construir_matriz_ml_temporal()
    evaluar_optimizado(X_train_t, X_test_t, y_train_t, y_test_t)


if __name__ == "__main__":
    main()
