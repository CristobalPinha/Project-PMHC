"""Comparación de tres formas de usar el ingreso del hogar (Fase 6, ingreso sin inflación).

CASEN expresa ``ytotcorh`` en pesos nominales de cada año, así que en la validación
temporal los hogares de 2024 parecen más ricos solo por inflación. Se comparan:

- (a) ``ytotcorh``: ingreso nominal;
- (b) ``quintil_ingreso``: quintil del hogar dentro de su año (calculado sobre hogares);
- (c) ``percentil_ingreso``: percentil del hogar dentro de su año.

Validación igual a la del repo: ``StratifiedGroupKFold`` (k = 5, por hogar) sobre
todos los datos y prueba temporal (entrenar 2017 y 2022, predecir 2024), con
``RF_PARAMS`` y Regresión Logística con ``C = 0,01``. Se informa el AUC-ROC (media y
desviación entre folds) y la precisión promedio.

Uso: python -m src.comparar_ingreso
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from src.config import DIR_FASE6
from src.features import RANDOM_STATE, VARIANTES_INGRESO, _construir_dataframe_unido, _separar_X_y, grupos_hogar
from src.models import construir_pipeline_lr, construir_random_forest

N_FOLDS = 5
MODELOS = {"random_forest": construir_random_forest, "regresion_logistica": construir_pipeline_lr}
RUTA_SALIDA_DEFECTO = DIR_FASE6 / "ingreso_comparacion.json"


def _auc_ap(modelo, X_tr, y_tr, X_te, y_te) -> tuple:
    proba = modelo.fit(X_tr, y_tr).predict_proba(X_te)[:, 1]
    return roc_auc_score(y_te, proba), average_precision_score(y_te, proba)


def evaluar_variante(df: pd.DataFrame, ingreso: str) -> dict:
    """AUC-ROC en validación cruzada por hogar y en la prueba temporal con la variante de ingreso dada."""
    X, y = _separar_X_y(df, ingreso=ingreso)
    grupos = grupos_hogar(df).loc[X.index]
    anio = df.loc[X.index, "anio"]
    salida = {"n_filas": int(len(X)), "n_variables": int(X.shape[1])}
    cv = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    folds = list(cv.split(X, y, groups=grupos))
    for nombre, fabrica in MODELOS.items():
        t0 = time.time()
        res = [_auc_ap(fabrica(), X.iloc[a], y.iloc[a], X.iloc[b], y.iloc[b]) for a, b in folds]
        auc, ap = np.array(res).T
        entrenamiento, prueba = (anio < 2024).to_numpy(), (anio == 2024).to_numpy()
        auc_t, ap_t = _auc_ap(fabrica(), X[entrenamiento], y[entrenamiento], X[prueba], y[prueba])
        salida[nombre] = {"cv_auc_media": round(float(auc.mean()), 4), "cv_auc_desv": round(float(auc.std(ddof=0)), 4),
                          "cv_auc_folds": [round(float(v), 4) for v in auc],
                          "cv_ap_media": round(float(ap.mean()), 4),
                          "temporal_auc_2024": round(float(auc_t), 4), "temporal_ap_2024": round(float(ap_t), 4)}
        print(f"[OK] {ingreso} | {nombre}: CV {auc.mean():.4f} ± {auc.std(ddof=0):.4f}, 2024 {auc_t:.4f} "
              f"({time.time() - t0:.0f} s)", flush=True)
    return salida


def main(ruta_salida: Path = RUTA_SALIDA_DEFECTO) -> dict:
    """Evalúa las tres variantes y guarda el resultado en JSON."""
    df = _construir_dataframe_unido()
    resultado = {v: evaluar_variante(df, v) for v in VARIANTES_INGRESO}
    ruta_salida.parent.mkdir(parents=True, exist_ok=True)
    ruta_salida.write_text(json.dumps(resultado, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] Guardado: {ruta_salida}")
    return resultado


if __name__ == "__main__":
    main()
