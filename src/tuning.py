"""Optimización de hiperparámetros (Fase 3.3, OE3) para los modelos de hacinamiento
(2,5 o más personas por dormitorio) — CASEN 2017/2022/2024 + Censo 2017 comunal.

Complementa a ``src.models`` (modelos base, Fase 3.2): aplica
``RandomizedSearchCV`` (Random Forest) y ``GridSearchCV`` (Regresión Logística)
con validación cruzada estratificada (k=5), tal como se comprometió en el
Anteproyecto. Resuelve además tres pendientes observados en la revisión del TT1:

- **Validación por hogar.** Cada fila es una persona, pero la variable objetivo
  y las de vivienda son del hogar. Los folds (``StratifiedGroupKFold``) y los
  splits mantienen a todas las personas de un hogar del mismo lado; si no, un
  árbol profundo "reconoce" el hogar y la CV premia la memorización (en la
  corrida sin agrupar, el RF elegido tuvo AUC 0,94 en CV y 0,74 en 2024).
- **Balanceo sin filtración.** SMOTE se aplica *dentro* de cada fold (pipeline de
  imbalanced-learn), nunca antes de la validación cruzada: si se sobremuestrea
  primero, los ejemplos sintéticos de un registro caen en los folds de
  validación y las puntuaciones de la CV salen infladas.
- **Balanceo redundante (C4).** La estrategia de balanceo es un hiperparámetro
  más: solo SMOTE, solo ``class_weight="balanced"`` o ambos (la configuración
  de la Entrega Final). La CV decide cuál conviene.
- **Umbral de decisión (C5).** El modelo se elige por AUC-ROC (la métrica de la
  hipótesis, que no depende del umbral) y el umbral se ajusta después con el
  conjunto de validación, maximizando F1. En test se reportan ambos umbrales.

Se ejecuta con dos esquemas: split aleatorio estratificado (70/15/15) y split
temporal (train 2017+2022, test 2024, pendiente C3). En cada uno se evalúa
también el modelo de la Entrega Final como referencia. Los resultados quedan
en ``reports/tuning_resultados.json``.

Fase 6 (corrida unificada): la búsqueda se repitió con los datos finales (``quintil_ingreso``
como variable de ingreso) y registra, además, el AUC-ROC, la precisión promedio y el F1 de cada
fold de la mejor configuración (``cv_por_fold``) y la tabla de todas las combinaciones probadas
(``candidatas``). Las demás cifras del informe (intervalos, ablación del Censo, modelo por hogar,
SHAP) salen de ``src.corrida_unificada``, que parte de estos resultados.

Uso: python -m src.tuning
"""

import json
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as PipelineImb
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedGroupKFold

from src.features import construir_matriz_ml, construir_matriz_ml_temporal
from src.models import RANDOM_STATE, construir_pipeline_lr

N_FOLDS = 5
N_ITER_RF = 25
# Trabajos en paralelo de la búsqueda. Limitado porque los bosques profundos
# (max_depth=None) ocupan mucha memoria por proceso.
N_JOBS = 5
SCORING = {"roc_auc": "roc_auc", "average_precision": "average_precision", "f1": "f1"}
REFIT = "roc_auc"
RUTA_RESULTADOS = Path("reports/tuning_resultados.json")

# Estrategias de balanceo comparadas: (paso de sobremuestreo, class_weight).
BALANCEOS = {
    "smote": ("smote", None),
    "class_weight": ("passthrough", "balanced"),
    "smote+class_weight": ("smote", "balanced"),
}


def _paso_balanceo(nombre: str):
    return SMOTE(random_state=RANDOM_STATE) if nombre == "smote" else "passthrough"


def _espacio_con_balanceo(espacio: Dict[str, list]) -> list:
    """Repite el espacio de búsqueda para cada estrategia de balanceo."""
    return [
        {**espacio, "balanceo": [_paso_balanceo(paso)], "clf__class_weight": [peso]}
        for paso, peso in BALANCEOS.values()
    ]


def _nombre_balanceo(params: Dict) -> str:
    paso = "passthrough" if params.get("balanceo") == "passthrough" else "smote"
    peso = params.get("clf__class_weight")
    return next(n for n, (p, w) in BALANCEOS.items() if p == paso and w == peso)


def _cv() -> StratifiedGroupKFold:
    return StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)


def optimizar_random_forest(X_train: pd.DataFrame, y_train: pd.Series, grupos: pd.Series,
                            n_iter: int = N_ITER_RF) -> RandomizedSearchCV:
    """Búsqueda aleatoria de hiperparámetros y balanceo para Random Forest (CV estratificada por hogar, k=5)."""
    espacio = {
        "clf__n_estimators": [200, 300, 400, 600],
        "clf__max_depth": [4, 6, 8, 12, None],
        "clf__min_samples_leaf": [1, 2, 5, 10, 20],
        "clf__min_samples_split": [2, 5, 10, 20],
        "clf__max_features": ["sqrt", "log2", 0.5],
    }
    pipe = PipelineImb([
        ("balanceo", SMOTE(random_state=RANDOM_STATE)),
        ("clf", RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1)),
    ])
    busqueda = RandomizedSearchCV(
        pipe, _espacio_con_balanceo(espacio), n_iter=n_iter, scoring=SCORING, refit=REFIT,
        cv=_cv(), random_state=RANDOM_STATE, n_jobs=N_JOBS, verbose=1,
    )
    return busqueda.fit(X_train, y_train, groups=grupos)


def optimizar_regresion_logistica(X_train: pd.DataFrame, y_train: pd.Series, grupos: pd.Series) -> GridSearchCV:
    """Búsqueda en grilla de C y del balanceo para Regresión Logística (CV estratificada por hogar, k=5)."""
    pipe = PipelineImb([("balanceo", SMOTE(random_state=RANDOM_STATE)), *construir_pipeline_lr().steps])
    espacio = {"clf__C": [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]}
    busqueda = GridSearchCV(pipe, _espacio_con_balanceo(espacio), scoring=SCORING, refit=REFIT,
                            cv=_cv(), n_jobs=N_JOBS)
    return busqueda.fit(X_train, y_train, groups=grupos)


def modelo_entrega_final() -> PipelineImb:
    """Configuración del Random Forest de la Entrega Final (referencia): SMOTE + class_weight, 300 árboles, profundidad 12."""
    return PipelineImb([
        ("balanceo", SMOTE(random_state=RANDOM_STATE)),
        ("clf", RandomForestClassifier(n_estimators=300, max_depth=12, class_weight="balanced",
                                       random_state=RANDOM_STATE, n_jobs=-1)),
    ])


def umbral_por_f1(y_val: pd.Series, proba_val: np.ndarray) -> float:
    """Umbral que maximiza F1 en el conjunto de validación."""
    precision, recall, umbrales = precision_recall_curve(y_val, proba_val)
    f1 = 2 * precision[:-1] * recall[:-1] / np.clip(precision[:-1] + recall[:-1], 1e-12, None)
    return float(umbrales[int(np.argmax(f1))])


def _metricas(y: pd.Series, proba: np.ndarray, umbral: float) -> Dict[str, object]:
    pred = (proba >= umbral).astype(int)
    return {
        "umbral": round(umbral, 4),
        "f1": round(f1_score(y, pred), 4),
        "precision": round(precision_score(y, pred, zero_division=0), 4),
        "recall": round(recall_score(y, pred), 4),
        "matriz_confusion": confusion_matrix(y, pred).tolist(),
    }


def evaluar(modelo, X_val, y_val, X_test, y_test) -> Dict[str, object]:
    """Métricas en test con umbral 0,5 y con el umbral ajustado en validación."""
    proba_test = modelo.predict_proba(X_test)[:, 1]
    umbral = umbral_por_f1(y_val, modelo.predict_proba(X_val)[:, 1])
    return {
        "auc_roc": round(roc_auc_score(y_test, proba_test), 4),
        "average_precision": round(average_precision_score(y_test, proba_test), 4),
        "umbral_0_5": _metricas(y_test, proba_test, 0.5),
        "umbral_validacion": _metricas(y_test, proba_test, umbral),
    }


def _tabla_candidatas(r) -> list:
    """Todas las combinaciones probadas, con AUC-ROC por fold (para auditar la búsqueda)."""
    filas = []
    for j, p in enumerate(r["params"]):
        filas.append({
            "balanceo": _nombre_balanceo(p),
            "hiperparametros": {k.replace("clf__", ""): v for k, v in p.items() if k.startswith("clf__") and k != "clf__class_weight"},
            "auc_media": round(float(r["mean_test_roc_auc"][j]), 4),
            "auc_desv": round(float(r["std_test_roc_auc"][j]), 4),
            "ap_media": round(float(r["mean_test_average_precision"][j]), 4),
            "f1_media": round(float(r["mean_test_f1"][j]), 4),
            "auc_por_fold": [round(float(r[f"split{k}_test_roc_auc"][j]), 4) for k in range(N_FOLDS)],
        })
    return sorted(filas, key=lambda f: -f["auc_media"])


def _resumen_busqueda(busqueda) -> Dict[str, object]:
    i = busqueda.best_index_
    r = busqueda.cv_results_
    params = {k.replace("clf__", ""): v for k, v in busqueda.best_params_.items() if k.startswith("clf__") and k != "clf__class_weight"}
    por_fold = {m: [round(float(r[f"split{k}_test_{m}"][i]), 4) for k in range(N_FOLDS)] for m in SCORING}
    return {
        "balanceo": _nombre_balanceo(busqueda.best_params_),
        "hiperparametros": params,
        "cv": {m: {"media": round(float(r[f"mean_test_{m}"][i]), 4), "desv": round(float(r[f"std_test_{m}"][i]), 4)} for m in SCORING},
        "cv_por_fold": por_fold,
        "candidatas": _tabla_candidatas(r),
        "cv_por_balanceo": {
            nombre: round(float(max(r["mean_test_roc_auc"][j] for j, p in enumerate(r["params"]) if _nombre_balanceo(p) == nombre)), 4)
            for nombre in BALANCEOS
            if any(_nombre_balanceo(p) == nombre for p in r["params"])
        },
    }


def ejecutar_esquema(nombre: str, datos: Tuple) -> Dict[str, object]:
    """Optimiza ambos modelos sobre train (CV), ajusta el umbral en validación y evalúa en test."""
    X_train, X_val, X_test, y_train, y_val, y_test, g_train = datos
    print(f"\n{'=' * 70}\n{nombre}: train={len(X_train)} ({g_train.nunique()} hogares) val={len(X_val)} test={len(X_test)} "
          f"(positivos test {y_test.mean():.2%})\n{'=' * 70}", flush=True)
    salida = {"n": {"train": len(X_train), "val": len(X_val), "test": len(X_test)}, "modelos": {}}

    t0 = time.time()
    referencia = modelo_entrega_final().fit(X_train, y_train)
    salida["modelos"]["rf_entrega_final"] = {"evaluacion": evaluar(referencia, X_val, y_val, X_test, y_test)}
    print(f"[OK] Referencia Entrega Final ({time.time() - t0:.0f} s): {salida['modelos']['rf_entrega_final']['evaluacion']['auc_roc']}", flush=True)

    for clave, funcion in (("random_forest", optimizar_random_forest), ("regresion_logistica", optimizar_regresion_logistica)):
        t0 = time.time()
        busqueda = funcion(X_train, y_train, g_train)
        salida["modelos"][clave] = {**_resumen_busqueda(busqueda),
                                    "evaluacion": evaluar(busqueda.best_estimator_, X_val, y_val, X_test, y_test),
                                    "segundos": round(time.time() - t0)}
        print(f"[OK] {clave} ({time.time() - t0:.0f} s): {json.dumps({k: v for k, v in salida['modelos'][clave].items() if k != 'evaluacion'}, default=str)}", flush=True)
        print(f"     test: {json.dumps(salida['modelos'][clave]['evaluacion'])}", flush=True)
    return salida


def main() -> None:
    resultados = {
        "config": {"n_folds": N_FOLDS, "n_iter_rf": N_ITER_RF, "refit": REFIT, "scoring": list(SCORING),
                   "random_state": RANDOM_STATE, "validacion": "StratifiedGroupKFold por hogar"},
        "aleatorio": ejecutar_esquema("Split aleatorio por hogar 70/15/15",
                                      construir_matriz_ml(aplicar_smote=False, devolver_grupos=True)),
        "temporal": ejecutar_esquema("Split temporal: train 2017+2022, test 2024",
                                     construir_matriz_ml_temporal(aplicar_smote=False, devolver_grupos=True)),
    }
    RUTA_RESULTADOS.parent.mkdir(parents=True, exist_ok=True)
    RUTA_RESULTADOS.write_text(json.dumps(resultados, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"\n[OK] Resultados guardados en {RUTA_RESULTADOS}", flush=True)


if __name__ == "__main__":
    main()
