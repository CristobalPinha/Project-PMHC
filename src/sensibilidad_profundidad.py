"""Sensibilidad del Random Forest a la profundidad máxima (Anexo C de la memoria).

La búsqueda de hiperparámetros (``src.tuning``) probó las profundidades 4, 6, 8, 12 y sin
límite, y eligió la 6. Este módulo evalúa todas las profundidades de 5 a 10 con el mismo
diseño del modelo final: validación cruzada de 5 particiones agrupada por hogar, las mismas
particiones, la semilla 42 y los demás hiperparámetros de la búsqueda fijos. Solo cambia
``max_depth``.

Para cada profundidad informa:

* AUC-ROC por partición y global, precisión promedio y ajuste comunal por año (por hogar);
* diferencia de AUC-ROC global frente a la profundidad 6 (bootstrap pareado por hogar);
* AUC-ROC global con 5 particiones por persona (estratificadas, sin agrupar hogares) y la
  brecha entre ambos esquemas, que mide cuánto memoriza el modelo los hogares vistos;
* qué elegiría la regla de selección (``elegir_configuracion``) aplicada a estas profundidades.

Es una verificación posterior: no cambia el modelo final ni ``reports/corrida_unificada.json``.

Uso: python -m src.sensibilidad_profundidad [--salida reports/fase6/sensibilidad_profundidad.json]
"""

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src.config import DIR_FASE6
from src.corrida_unificada import (
    ANIOS,
    N_BOOT,
    N_FOLDS,
    Datos,
    a_json,
    candidatas_tuning,
    cargar_datos,
    elegir_configuracion,
    fabrica_rf,
    oof,
    resumen_modelo,
)
from src.evaluacion_robusta import bootstrap_por_hogar
from src.models import RANDOM_STATE

PROFUNDIDADES = (5, 6, 7, 8, 9, 10)
REFERENCIA = 6
RUTA_JSON = DIR_FASE6 / "sensibilidad_profundidad.json"


def nombre(profundidad: int) -> str:
    return f"d{profundidad}"


def folds_por_persona(datos: Datos) -> List[tuple]:
    """Particiones estratificadas por persona, sin agrupar hogares (esquema con filtración)."""
    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    return list(cv.split(datos.X, datos.y))


def auc_por_persona(fabrica, datos: Datos, folds: List[tuple]) -> Dict[str, float]:
    """AUC-ROC global y por partición con particiones por persona."""
    proba = np.zeros(len(datos.y))
    aucs = []
    for tr, te in folds:
        modelo = fabrica().fit(datos.X.iloc[tr], datos.y.iloc[tr])
        proba[te] = modelo.predict_proba(datos.X.iloc[te])[:, 1]
        aucs.append(roc_auc_score(datos.y.iloc[te], proba[te]))
    return {"auc_global": roc_auc_score(datos.y, proba), "media": float(np.mean(aucs)),
            "desv": float(np.std(aucs))}


def evaluar_profundidades(datos: Datos, base: Dict, balanceo: str, profundidades=PROFUNDIDADES,
                          n_jobs: int = -1, n_rep: int = N_BOOT) -> Dict:
    folds_persona = folds_por_persona(datos)
    resultados, probas = {}, {}
    for d in profundidades:
        t0 = time.time()
        fabrica = fabrica_rf({**base, "max_depth": d}, balanceo, n_jobs)
        res = oof(fabrica, datos, nombre=nombre(d))
        probas[nombre(d)] = res["proba"]
        r = {"familia": "rf", "profundidad": d, **resumen_modelo(res, datos)}
        r["por_persona"] = auc_por_persona(fabrica, datos, folds_persona)
        r["brecha_memorizacion"] = r["por_persona"]["auc_global"] - r["auc_global"]
        r["segundos"] = time.time() - t0
        resultados[nombre(d)] = r
        c = r["comunal"]
        print(f"[OK] {nombre(d)}: AUC hogar {r['auc_global']:.4f} | persona {r['por_persona']['auc_global']:.4f} | "
              f"brecha {r['brecha_memorizacion']:.4f} | error comunal "
              + " / ".join(f"{c[a]['error_medio_pts']:.2f}" for a in ANIOS) + f" ({r['segundos']:.0f} s)", flush=True)
    ref = nombre(REFERENCIA)
    pares = [(n, ref) for n in probas if n != ref]
    boot = bootstrap_por_hogar(datos.y.to_numpy(), probas, datos.grupos, n_rep=n_rep, pares=pares, metricas=("auc",))
    return {"resultados": resultados, "bootstrap_auc": boot,
            "seleccion_misma_regla": elegir_configuracion(resultados)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--salida", type=Path, default=RUTA_JSON)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--n-boot", type=int, default=N_BOOT)
    args = parser.parse_args()

    t0 = time.time()
    tuning = candidatas_tuning()
    if not tuning:
        raise SystemExit("Falta reports/tuning_resultados.json: corre antes python -m src.tuning")
    base = {k: v for k, v in tuning["rf"]["hiperparametros"].items() if k != "max_depth"}
    balanceo = tuning["rf"]["balanceo"]
    datos = cargar_datos()
    salida = {"profundidades": list(PROFUNDIDADES), "referencia": REFERENCIA, "hiperparametros_fijos": base,
              "balanceo": balanceo, "semilla": RANDOM_STATE, "n_folds": N_FOLDS,
              **evaluar_profundidades(datos, base, balanceo, n_jobs=args.n_jobs, n_rep=args.n_boot)}
    salida["segundos"] = time.time() - t0
    args.salida.parent.mkdir(parents=True, exist_ok=True)
    args.salida.write_text(json.dumps(a_json(salida), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] {args.salida} ({salida['segundos']:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
