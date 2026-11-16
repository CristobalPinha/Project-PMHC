"""Agregación comunal del riesgo de hacinamiento (Fase 5, dashboard).

Hacinamiento = 2,5 o más personas por dormitorio (``hh_d_hacina``, ver
``src.config.UMBRAL_HACINAMIENTO``); no es el hacinamiento crítico oficial (5 o más).

Genera ``data/output/riesgo_comunal.csv`` con un registro por comuna y año
(52 comunas x 2017/2022/2024), que es lo que consume el dashboard.

Decisiones de método:

- **Predicciones fuera de muestra (out-of-fold).** Cada persona recibe la
  probabilidad que le asigna un Random Forest que NO vio su hogar al entrenar
  (validación cruzada estratificada por hogar, k=5: todas las personas de un
  hogar caen en el mismo fold, porque comparten la variable objetivo y las
  variables de vivienda). Usa el Random Forest optimizado de ``src.models``
  (``RF_PARAMS``, elegido en ``src.tuning``), el mismo de ``models/rf_model.joblib``.
- **Calibración.** El modelo compensa el desbalance con
  ``class_weight="balanced"``, por lo que sus probabilidades crudas están
  infladas y no se leen como porcentajes reales. Se calibran con regresión isotónica ajustada de forma
  cruzada: la calibración de cada fold se aprende solo con las predicciones de
  los otros folds, para no usar la misma información dos veces.
- **Unidad de análisis.** Los CSV procesados de CASEN tienen una fila por
  persona (no por hogar), sin factor de expansión: los indicadores se leen como
  "% de personas que viven en hogares con hacinamiento", sin ponderar (el factor de expansión está en la columna
  ``factor_expansion`` y se documenta en ``src.factor_expansion``).

Uso: python -m src.agregacion_comunal
"""

import os
import time

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from src.config import DIR_OUTPUT, RUTA_PREDICCIONES_OOF, RUTA_RIESGO_COMUNAL
from src.features import RANDOM_STATE, _construir_dataframe_unido, _separar_X_y, grupos_hogar
from src.models import construir_random_forest

N_FOLDS = 5
RUTA_SALIDA = RUTA_RIESGO_COMUNAL
RUTA_PREDICCIONES = RUTA_PREDICCIONES_OOF


def predicciones_fuera_de_muestra(X: pd.DataFrame, y: pd.Series, grupos: pd.Series):
    """Probabilidad out-of-fold de hacinamiento para cada fila y el fold de cada una."""
    proba = np.zeros(len(y))
    fold = np.zeros(len(y), dtype=int)
    cv = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    for k, (tr, te) in enumerate(cv.split(X, y, groups=grupos), start=1):
        fold[te] = k
        t0 = time.time()
        modelo = construir_random_forest().fit(X.iloc[tr], y.iloc[tr])
        proba[te] = modelo.predict_proba(X.iloc[te])[:, 1]
        print(f"[OK] Fold {k}/{N_FOLDS}: AUC={roc_auc_score(y.iloc[te], proba[te]):.4f} "
              f"({time.time() - t0:.0f} s)", flush=True)
    return proba, fold


def calibrar_cruzado(proba: np.ndarray, y: pd.Series, fold: np.ndarray) -> np.ndarray:
    """Calibración isotónica cross-fitted: cada fold se calibra con los demás folds."""
    calibrada = np.zeros(len(proba))
    for k in np.unique(fold):
        otros, este = fold != k, fold == k
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        iso.fit(proba[otros], y.values[otros])
        calibrada[este] = iso.predict(proba[este])
    return calibrada


def main() -> None:
    df = _construir_dataframe_unido()
    X, y = _separar_X_y(df)
    meta = df.loc[X.index, ["comuna", "comuna_nombre", "anio"]].reset_index(drop=True)
    grupos = grupos_hogar(df).loc[X.index].reset_index(drop=True)
    X, y = X.reset_index(drop=True), y.reset_index(drop=True)
    prevalencia = float(y.mean())
    print(f"[OK] Matriz: {X.shape[0]} filas x {X.shape[1]} features, prevalencia {prevalencia:.4f}, "
          f"{grupos.nunique()} hogares", flush=True)

    proba, fold = predicciones_fuera_de_muestra(X, y, grupos)
    proba_aj = calibrar_cruzado(proba, y, fold)
    print(f"[OK] AUC-ROC out-of-fold global: {roc_auc_score(y, proba):.4f} | "
          f"prob. calibrada media {proba_aj.mean():.4f} vs prevalencia {prevalencia:.4f}", flush=True)

    pred = meta.assign(observado=y, proba_modelo=proba, proba_ajustada=proba_aj,
                       predicho_positivo=(proba >= 0.5).astype(int))
    os.makedirs(DIR_OUTPUT, exist_ok=True)
    pred.to_csv(RUTA_PREDICCIONES, index=False)

    agg = (pred.groupby(["comuna", "comuna_nombre", "anio"])
           .agg(n_personas=("observado", "size"),
                tasa_observada=("observado", "mean"),
                riesgo_predicho=("proba_ajustada", "mean"),
                proba_modelo_media=("proba_modelo", "mean"),
                pct_marcado_positivo=("predicho_positivo", "mean"))
           .reset_index())
    agg.to_csv(RUTA_SALIDA, index=False)
    print(f"[OK] Guardado: {RUTA_SALIDA} ({len(agg)} filas comuna-año)", flush=True)
    for anio, g in agg.groupby("anio"):
        print(f"     {anio}: observada {g.tasa_observada.mean():.4f} | predicha {g.riesgo_predicho.mean():.4f} "
              f"| corr(obs, pred) entre comunas {g.tasa_observada.corr(g.riesgo_predicho):.3f}", flush=True)


if __name__ == "__main__":
    main()
