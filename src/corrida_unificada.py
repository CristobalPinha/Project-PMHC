"""Corrida unificada del modelo de hacinamiento (Fase 6): todas las cifras del informe salen de aquí.

Con los datos finales (``quintil_ingreso`` como variable de ingreso) y el mismo código,
reúne en una sola corrida lo que antes estaba repartido entre ``src.tuning``, los análisis
de robustez del Avance 2 y el tablero:

1. **candidatas**: Random Forest de la búsqueda de ``src.tuning``, profundidad 12 con hoja 5,
   profundidad 12 con hoja 1 y Regresión Logística, con predicciones fuera de muestra
   (``StratifiedGroupKFold`` por hogar, k = 5) y su ajuste al riesgo comunal. La selección usa
   solo 2017 y 2022; 2024 verifica (sin circularidad, ver :func:`elegir_configuracion`).
2. **final**: desempeño por fold, intervalos por bootstrap de hogares, comparación pareada de
   Random Forest y Regresión Logística, lift, calibración y sensibilidad ponderada.
3. **temporal**: entrenar con 2017 y 2022 y predecir 2024.
4. **ablacion**: CASEN con Censo, solo CASEN, solo Censo y las variantes sin las 21 variables
   comunales de dormitorios, personas y hogares por vivienda.
5. **hogar**: modelo con una fila por hogar (sensibilidad pedida por el profesor).
6. **shap**: importancia con dos semillas de la muestra.

El factor de expansión se usa solo como análisis de sensibilidad: no entra al entrenamiento.

Uso: python -m src.corrida_unificada --etapa candidatas|final|temporal|ablacion|hogar|shap|todo
"""

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as PipelineImb
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold, StratifiedKFold, train_test_split

from src.agregacion_comunal import calibrar_cruzado
from src.evaluacion_robusta import (
    EvaluadorPonderado,
    bootstrap_por_hogar,
    captura_con_ic,
    delong,
    desviacion,
    metricas_comunales,
    resumen_folds,
    tasa_comunal_fuera_de_fold,
)
from src.exportar_modelo import VARIABLES_CASEN
from src.features import _construir_dataframe_unido, _separar_X_y, construir_matriz_ml, grupos_hogar
from src.models import LR_C, RANDOM_STATE, RF_PARAMS, construir_pipeline_lr
from src.config import RUTA_TUNING_SIN_AGRUPAR
from src.tuning import RUTA_RESULTADOS, evaluar, modelo_entrega_final, umbral_por_f1

N_FOLDS = 5
N_BOOT = 1000
ANIOS = (2017, 2022, 2024)
RUTA_SALIDA = Path("reports/corrida_unificada.json")

# Configuraciones candidatas fijas (la elegida por la búsqueda se agrega al leer tuning_resultados.json).
RF_D12_H5 = dict(n_estimators=400, max_depth=12, min_samples_leaf=5, min_samples_split=5, max_features=0.5)
RF_D12_H1 = {**RF_D12_H5, "min_samples_leaf": 1}

PREFIJOS_HACINAMIENTO = ("N_DORMITORIOS_", "N_PERSONAS_", "N_HOGARES_")
COLUMNAS_PERSONA = ["r1a", "esc", "edad", "esc_no_aplica"]
COLUMNAS_HOGAR = ["ten_viv", "allega_int", "allega_ext", "quintil_ingreso", "v1", "v2"]


@dataclass
class Datos:
    """Matriz final de modelado con lo necesario para evaluar por hogar, comuna y año."""
    X: pd.DataFrame
    y: pd.Series
    meta: pd.DataFrame            # comuna, comuna_nombre, anio, factor_expansion
    grupos: pd.Series             # anio-id_hogar
    fold: np.ndarray              # fold (1 a 5) de cada persona
    folds: List[tuple]            # (índices de entrenamiento, índices de prueba)

    @property
    def casen(self) -> List[str]:
        return list(VARIABLES_CASEN)

    @property
    def censo(self) -> List[str]:
        return [c for c in self.X.columns if c not in VARIABLES_CASEN]

    @property
    def censo_hacinamiento(self) -> List[str]:
        return [c for c in self.censo if c.startswith(PREFIJOS_HACINAMIENTO)]

    @property
    def censo_otras(self) -> List[str]:
        return [c for c in self.censo if not c.startswith(PREFIJOS_HACINAMIENTO)]


def cargar_datos() -> Datos:
    df = _construir_dataframe_unido()
    X, y = _separar_X_y(df)
    meta = df.loc[X.index, ["comuna", "comuna_nombre", "anio", "factor_expansion"]].reset_index(drop=True)
    grupos = grupos_hogar(df).loc[X.index].reset_index(drop=True)
    X, y = X.reset_index(drop=True), y.reset_index(drop=True)
    cv = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    folds = list(cv.split(X, y, groups=grupos))
    fold = np.zeros(len(y), dtype=int)
    for k, (_, te) in enumerate(folds, start=1):
        fold[te] = k
    return Datos(X, y, meta, grupos, fold, folds)


# --- Utilidades ------------------------------------------------------------------------------

class Cache:
    """Guarda resultados intermedios en disco para no repetir ajustes largos (``directorio`` None = sin caché)."""

    def __init__(self, directorio: Optional[Path]):
        self.dir = Path(directorio) if directorio else None
        if self.dir:
            self.dir.mkdir(parents=True, exist_ok=True)

    def obtener(self, nombre: str, calcular: Callable):
        if self.dir:
            ruta = self.dir / f"{nombre}.joblib"
            if ruta.exists():
                print(f"[CACHE] {nombre}", flush=True)
                return joblib.load(ruta)
        valor = calcular()
        if self.dir:
            joblib.dump(valor, self.dir / f"{nombre}.joblib")
        return valor


def a_json(o):
    """Convierte tipos de numpy y pandas a tipos nativos para guardar en JSON."""
    if isinstance(o, dict):
        return {str(k): a_json(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [a_json(v) for v in o]
    if isinstance(o, np.ndarray):
        return [a_json(v) for v in o.tolist()]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def fabrica_rf(params: Optional[Dict] = None, balanceo: str = "class_weight", n_jobs: int = -1) -> Callable:
    """Fábrica de Random Forest. ``balanceo``: ``class_weight`` (por defecto), ``smote`` o ``smote+class_weight``."""
    def crear():
        p = {**RF_PARAMS, **(params or {}), "n_jobs": n_jobs}
        p["class_weight"] = "balanced" if balanceo in ("class_weight", "smote+class_weight") else None
        rf = RandomForestClassifier(**p)
        if balanceo.startswith("smote"):
            return PipelineImb([("balanceo", SMOTE(random_state=RANDOM_STATE)), ("clf", rf)])
        return rf
    return crear


def fabrica_lr(C: float = LR_C, balanceo: str = "class_weight") -> Callable:
    def crear():
        pipe = construir_pipeline_lr(C)
        if balanceo == "smote":
            pipe.steps[-1][1].set_params(class_weight=None)
        if balanceo.startswith("smote"):
            return PipelineImb([("balanceo", SMOTE(random_state=RANDOM_STATE)), *pipe.steps])
        return pipe
    return crear


def _metricas_basicas(y, p, umbral: float = 0.5) -> Dict[str, float]:
    pred = (p >= umbral).astype(int)
    return {"auc": roc_auc_score(y, p), "ap": average_precision_score(y, p),
            "f1": f1_score(y, pred, zero_division=0), "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0)}


def oof(fabrica: Callable, datos: Datos, columnas: Optional[List[str]] = None, nombre: str = "") -> Dict:
    """Predicciones fuera de muestra (5 folds por hogar) y métricas por fold con umbral 0,5."""
    cols = columnas or list(datos.X.columns)
    proba = np.zeros(len(datos.y))
    por_fold = []
    for k, (tr, te) in enumerate(datos.folds, start=1):
        t0 = time.time()
        modelo = fabrica().fit(datos.X.iloc[tr][cols], datos.y.iloc[tr])
        proba[te] = modelo.predict_proba(datos.X.iloc[te][cols])[:, 1]
        m = _metricas_basicas(datos.y.iloc[te], proba[te])
        por_fold.append({"fold": k, "n": int(len(te)), "positivos": int(datos.y.iloc[te].sum()), **m})
        print(f"[OK] {nombre} fold {k}/{N_FOLDS}: AUC {m['auc']:.4f} ({time.time() - t0:.0f} s)", flush=True)
    return {"proba": proba, "por_fold": por_fold}


def metricas_umbral_validacion(fabrica: Callable, datos: Datos, columnas: Optional[List[str]] = None,
                               nombre: str = "") -> List[Dict]:
    """Por fold: umbral de máximo F1 en un 15 % de hogares separado del entrenamiento y métricas en el fold de prueba."""
    cols = columnas or list(datos.X.columns)
    filas = []
    for k, (tr, te) in enumerate(datos.folds, start=1):
        g = datos.grupos.iloc[tr]
        a, b = next(GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=RANDOM_STATE + k).split(tr, groups=g))
        modelo = fabrica().fit(datos.X.iloc[tr[a]][cols], datos.y.iloc[tr[a]])
        umbral = umbral_por_f1(datos.y.iloc[tr[b]], modelo.predict_proba(datos.X.iloc[tr[b]][cols])[:, 1])
        p = modelo.predict_proba(datos.X.iloc[te][cols])[:, 1]
        m = _metricas_basicas(datos.y.iloc[te], p, umbral)
        filas.append({"fold": k, "umbral": umbral, "f1": m["f1"], "precision": m["precision"], "recall": m["recall"]})
        print(f"[OK] {nombre} umbral fold {k}: {umbral:.3f} F1 {m['f1']:.3f}", flush=True)
    return filas


def resumen_modelo(res: Dict, datos: Datos) -> Dict:
    """Resumen de una corrida ``oof``: por fold, media ± desviación, AUC global y ajuste al riesgo comunal."""
    p = res["proba"]
    calibrada = calibrar_cruzado(p, datos.y, datos.fold)
    return {
        "por_fold": res["por_fold"],
        "resumen": resumen_folds(res["por_fold"], ["auc", "ap", "f1", "precision", "recall"]),
        "auc_global": roc_auc_score(datos.y, p),
        "ap_global": average_precision_score(datos.y, p),
        "comunal": metricas_comunales(datos.meta, datos.y, calibrada),
    }


# --- 1. Candidatas y selección ---------------------------------------------------------------

def candidatas_tuning(ruta: Path = RUTA_RESULTADOS) -> Dict[str, Dict]:
    """Configuración que eligió la búsqueda (split aleatorio) para cada modelo, o {} si aún no existe."""
    try:
        t = json.loads(Path(ruta).read_text(encoding="utf-8"))["aleatorio"]["modelos"]
    except (FileNotFoundError, KeyError, json.JSONDecodeError):
        return {}
    if "cv_por_fold" not in t.get("random_forest", {}):
        return {}
    return {"rf": t["random_forest"], "lr": t["regresion_logistica"]}


def elegir_configuracion(candidatas: Dict[str, Dict], referencia: str = "d12_h5") -> Dict:
    """Elige la configuración del Random Forest sin usar 2024, y verifica en 2024.

    Criterio, fijado antes de mirar 2024: (1) equivalencia en AUC: se descartan las
    configuraciones cuyo AUC global queda más de una desviación estándar entre folds bajo la
    mejor; (2) entre las equivalentes gana la de menor error medio comunal promedio de 2017 y
    2022 (desempate por mayor correlación). La Regresión Logística se evalúa igual, solo como
    referencia. El año 2024 no entra a la decisión: se informa como verificación.
    """
    rf = {n: c for n, c in candidatas.items() if c.get("familia") == "rf"}
    mejor = max(rf.values(), key=lambda c: c["auc_global"])
    tolerancia = mejor["resumen"]["auc"]["desv"]
    equivalentes = {n: c for n, c in rf.items() if c["auc_global"] >= mejor["auc_global"] - tolerancia}

    def puntaje(c):
        s = [c["comunal"][a] for a in (2017, 2022)]
        return (float(np.mean([x["error_medio_pts"] for x in s])), -float(np.mean([x["correlacion"] for x in s])))

    ordenadas = sorted(equivalentes, key=lambda n: puntaje(equivalentes[n]))
    elegida = ordenadas[0]
    verificacion = {n: {"error_2024": c["comunal"][2024]["error_medio_pts"], "correlacion_2024": c["comunal"][2024]["correlacion"]}
                    for n, c in rf.items()}
    return {"elegida": elegida, "tolerancia_auc": tolerancia, "equivalentes": ordenadas,
            "descartadas": [n for n in rf if n not in equivalentes],
            "puntaje_2017_2022": {n: dict(zip(("error_medio_pts", "menos_correlacion"), puntaje(c))) for n, c in rf.items()},
            "verificacion_2024": verificacion,
            "mejor_2024_por_error": min(verificacion, key=lambda n: verificacion[n]["error_2024"]),
            "coincide_con_2024": min(verificacion, key=lambda n: verificacion[n]["error_2024"]) == elegida}


def etapa_candidatas(datos: Datos, cache: Cache, n_jobs: int, ruta_tuning: Path = RUTA_RESULTADOS,
                     n_rep: int = N_BOOT) -> Dict:
    config = {
        "d12_h5": ("rf", fabrica_rf(RF_D12_H5, n_jobs=n_jobs)),
        "d12_h1": ("rf", fabrica_rf(RF_D12_H1, n_jobs=n_jobs)),
        "lr_c0_01": ("lr", fabrica_lr(0.01)),
    }
    tuning = candidatas_tuning(ruta_tuning)
    if tuning:
        h = tuning["rf"]
        config["tuning"] = ("rf", fabrica_rf(h["hiperparametros"], h["balanceo"], n_jobs))
        c_lr = tuning["lr"]["hiperparametros"].get("C")
        if (c_lr is not None and c_lr != 0.01) or tuning["lr"]["balanceo"] != "class_weight":
            config["lr_tuning"] = ("lr", fabrica_lr(c_lr, tuning["lr"]["balanceo"]))
    salida, probas = {}, {}
    for nombre, (familia, fabrica) in config.items():
        res = cache.obtener(f"oof_{nombre}", lambda f=fabrica, n=nombre: oof(f, datos, nombre=n))
        probas[nombre] = res["proba"]
        salida[nombre] = {"familia": familia, **resumen_modelo(res, datos)}
        if tuning and nombre == "tuning":
            salida[nombre]["hiperparametros"] = tuning["rf"]["hiperparametros"]
            salida[nombre]["balanceo"] = tuning["rf"]["balanceo"]
        c = salida[nombre]["comunal"]
        print(f"[OK] {nombre}: AUC {salida[nombre]['auc_global']:.4f} | error comunal "
              + " / ".join(f"{c[a]['error_medio_pts']:.2f}" for a in ANIOS), flush=True)
    # Referencia: tasa comunal observada fuera de fold.
    ref = tasa_comunal_fuera_de_fold(datos.meta, datos.y, datos.fold)
    salida["tasa_comunal"] = {"familia": "referencia", "comunal": metricas_comunales(datos.meta, datos.y, ref),
                              "auc_global": roc_auc_score(datos.y, ref)}
    seleccion = elegir_configuracion({n: c for n, c in salida.items() if c["familia"] == "rf"})
    # Diferencias de AUC global entre candidatas (bootstrap pareado por hogar): contexto de la decisión.
    nombres = list(probas)
    pares = [(a, b) for i, a in enumerate(nombres) for b in nombres[i + 1:]]
    boot = bootstrap_por_hogar(datos.y.to_numpy(), probas, datos.grupos, n_rep=n_rep, pares=pares, metricas=("auc",))
    return {"candidatas": salida, "seleccion": seleccion, "tuning": tuning, "bootstrap_auc": boot}


# --- 2. Final: desempeño, comparación RF y RL, lift, calibración, ponderado ------------------

def tabla_deciles(y: np.ndarray, proba: np.ndarray, n: int = 10) -> List[Dict]:
    """Lift y captura acumulada por decil de riesgo (1 = mayor riesgo), con la probabilidad cruda."""
    orden = np.argsort(-proba, kind="mergesort")
    base, total = y.mean(), y.sum()
    filas, acumulado = [], 0
    for i, idx in enumerate(np.array_split(orden, n), start=1):
        casos = int(y[idx].sum())
        acumulado += casos
        filas.append({"decil": i, "personas": int(len(idx)), "casos": casos, "tasa": casos / len(idx),
                      "lift": casos / len(idx) / base, "captura_acumulada": acumulado / total})
    return filas


def calibracion(y: np.ndarray, cruda: np.ndarray, calibrada: np.ndarray, meta: pd.DataFrame) -> Dict:
    base = y.mean()
    orden = np.argsort(cruda, kind="mergesort")
    deciles = []
    for i, idx in enumerate(np.array_split(orden, 10), start=1):
        deciles.append({"decil": i, "cruda": float(cruda[idx].mean()), "calibrada": float(calibrada[idx].mean()),
                        "observada": float(y[idx].mean()), "personas": int(len(idx))})
    ece = lambda col: float(sum(d["personas"] * abs(d[col] - d["observada"]) for d in deciles) / len(y))
    intervalos = []
    for i in range(10):
        m = (calibrada >= i / 10) & ((calibrada < (i + 1) / 10) if i < 9 else (calibrada <= 1))
        if m.sum():
            intervalos.append({"intervalo": f"{i / 10:.1f}-{(i + 1) / 10:.1f}", "personas": int(m.sum()),
                               "predicha": float(calibrada[m].mean()), "observada": float(y[m].mean())})
    por_anio = [{"anio": int(a), "predicha": float(calibrada[meta["anio"].to_numpy() == a].mean()),
                 "observada": float(y[meta["anio"].to_numpy() == a].mean())} for a in ANIOS]
    brier_ref = base * (1 - base)
    return {"brier_cruda": brier_score_loss(y, cruda), "brier_calibrada": brier_score_loss(y, calibrada),
            "brier_referencia": brier_ref, "brier_skill": 1 - brier_score_loss(y, calibrada) / brier_ref,
            "ece_deciles_calibrada": ece("calibrada"), "ece_deciles_cruda": ece("cruda"),
            "auc_calibrada": roc_auc_score(y, calibrada), "media_cruda": float(cruda.mean()),
            "deciles": deciles, "intervalos": intervalos, "por_anio": por_anio}


def sensibilidad_ponderada(datos: Datos, p_rf: np.ndarray, p_lr: np.ndarray, n_rep: int) -> Dict:
    """Prevalencia y AUC ponderados por el factor de expansión (solo sensibilidad; no se usa para entrenar)."""
    w = datos.meta["factor_expansion"].to_numpy(dtype=float)
    y = datos.y.to_numpy()
    anio = datos.meta["anio"].to_numpy()
    prevalencia = {"total": {"sin_ponderar": float(y.mean()), "ponderada": float((w * y).sum() / w.sum())}}
    for a in ANIOS:
        m = anio == a
        prevalencia[int(a)] = {"sin_ponderar": float(y[m].mean()), "ponderada": float((w[m] * y[m]).sum() / w[m].sum())}
    boot = bootstrap_por_hogar(y, {"rf": p_rf, "lr": p_lr}, datos.grupos, n_rep=n_rep, pares=[("rf", "lr")], pesos_base=w)
    return {"prevalencia": prevalencia, "auc_ap_ponderados": boot,
            "auc_rf_sin_ponderar": roc_auc_score(y, p_rf), "auc_rf_ponderado": roc_auc_score(y, p_rf, sample_weight=w),
            "auc_lr_sin_ponderar": roc_auc_score(y, p_lr), "auc_lr_ponderado": roc_auc_score(y, p_lr, sample_weight=w),
            "ap_rf_ponderada": average_precision_score(y, p_rf, sample_weight=w),
            "ap_lr_ponderada": average_precision_score(y, p_lr, sample_weight=w),
            "nota": "El factor de expansión es regional y por persona; solo se usa para esta sensibilidad, no para entrenar."}


def etapa_final(datos: Datos, cache: Cache, n_jobs: int, n_rep: int = N_BOOT) -> Dict:
    f_rf, f_lr = fabrica_rf(n_jobs=n_jobs), fabrica_lr()
    res_rf = cache.obtener("oof_final_rf", lambda: oof(f_rf, datos, nombre="RF final"))
    res_lr = cache.obtener("oof_final_lr", lambda: oof(f_lr, datos, nombre="LR final"))
    umb_rf = cache.obtener("umbral_final_rf", lambda: metricas_umbral_validacion(f_rf, datos, nombre="RF final"))
    umb_lr = cache.obtener("umbral_final_lr", lambda: metricas_umbral_validacion(f_lr, datos, nombre="LR final"))
    y = datos.y.to_numpy()
    p_rf, p_lr = res_rf["proba"], res_lr["proba"]

    salida = {"n": {"personas": int(len(y)), "hogares": int(datos.grupos.nunique()), "variables": int(datos.X.shape[1]),
                    "prevalencia": float(y.mean())}}
    for clave, res, umb in (("rf", res_rf, umb_rf), ("lr", res_lr, umb_lr)):
        resumen = resumen_modelo(res, datos)
        resumen["umbral_validacion_por_fold"] = umb
        resumen["resumen_umbral_validacion"] = resumen_folds(umb, ["umbral", "f1", "precision", "recall"])
        salida[clave] = resumen
    t0 = time.time()
    salida["bootstrap"] = cache.obtener("bootstrap_final", lambda: bootstrap_por_hogar(
        y, {"rf": p_rf, "lr": p_lr}, datos.grupos, n_rep=n_rep, pares=[("rf", "lr")]))
    print(f"[OK] Bootstrap {n_rep} réplicas ({time.time() - t0:.0f} s)", flush=True)
    salida["delong_rf_vs_lr"] = delong(y, p_rf, p_lr)
    salida["delong_nota"] = "DeLong supone observaciones independientes; con hogares de varias personas es anticonservador."

    # Lift, captura y calibración (probabilidad cruda para el orden; calibrada isotónica cruzada para las tasas).
    salida["deciles_rf"] = tabla_deciles(y, p_rf)
    salida["deciles_lr"] = tabla_deciles(y, p_lr)
    salida["captura_rf"] = captura_con_ic(y, p_rf, datos.grupos, n_rep=500)
    salida["captura_lr"] = captura_con_ic(y, p_lr, datos.grupos, n_rep=500)
    cal_rf = calibrar_cruzado(p_rf, datos.y, datos.fold)
    salida["calibracion_rf"] = calibracion(y, p_rf, cal_rf, datos.meta)
    salida["calibracion_lr"] = calibracion(y, p_lr, calibrar_cruzado(p_lr, datos.y, datos.fold), datos.meta)
    salida["ponderado"] = sensibilidad_ponderada(datos, p_rf, p_lr, n_rep=500)
    return salida


# --- 3. Validación temporal --------------------------------------------------------------------

def etapa_temporal(datos: Datos, cache: Cache, n_jobs: int, n_rep: int = N_BOOT) -> Dict:
    """Entrena con 2017 y 2022 y predice 2024 (año no visto)."""
    anio = datos.meta["anio"].to_numpy()
    pool = np.flatnonzero(np.isin(anio, (2017, 2022)))
    prueba = np.flatnonzero(anio == 2024)
    Xp, yp, gp = datos.X.iloc[pool], datos.y.iloc[pool], datos.grupos.iloc[pool]
    Xt, yt, gt = datos.X.iloc[prueba], datos.y.iloc[prueba], datos.grupos.iloc[prueba]
    fabricas = {"rf": fabrica_rf(n_jobs=n_jobs), "lr": fabrica_lr()}
    salida = {"n": {"entrenamiento": int(len(pool)), "prueba": int(len(prueba)), "prevalencia_prueba": float(yt.mean()),
                    "hogares_prueba": int(gt.nunique())}}
    probas = {}
    for clave, fabrica in fabricas.items():
        modelo = fabrica().fit(Xp, yp)
        p = modelo.predict_proba(Xt)[:, 1]
        probas[clave] = p
        # Umbral: 15 % de hogares del conjunto de entrenamiento (como src.features.construir_matriz_ml_temporal).
        a, b = next(GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=RANDOM_STATE).split(Xp, groups=gp))
        interno = fabrica().fit(Xp.iloc[a], yp.iloc[a])
        umbral = umbral_por_f1(yp.iloc[b], interno.predict_proba(Xp.iloc[b])[:, 1])
        p_interno = interno.predict_proba(Xt)[:, 1]
        m_umbral = _metricas_basicas(yt, p_interno, umbral)
        # Riesgo comunal de 2024 con un modelo que no vio ese año: calibración isotónica ajustada solo con el
        # 15 % de hogares de 2017 y 2022 reservado (nada de 2024 interviene).
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(
            interno.predict_proba(Xp.iloc[b])[:, 1], yp.iloc[b])
        meta_t = datos.meta.iloc[prueba]
        comunal_2024 = metricas_comunales(meta_t, yt, iso.predict(p_interno))[2024]
        salida[clave] = {"completo": _metricas_basicas(yt, p), "umbral_validacion": {"umbral": umbral, **m_umbral},
                         "comunal_2024": comunal_2024}
        # Media y desviación entre cinco modelos entrenados con 4/5 de los hogares de 2017 y 2022.
        cv = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
        sub = []
        for k, (tr, _) in enumerate(cv.split(Xp, yp, groups=gp), start=1):
            mk = fabrica().fit(Xp.iloc[tr], yp.iloc[tr])
            pk = mk.predict_proba(Xt)[:, 1]
            sub.append({"submuestra": k, **_metricas_basicas(yt, pk)})
        salida[clave]["submuestras"] = sub
        salida[clave]["resumen_submuestras"] = resumen_folds(sub, ["auc", "ap", "f1", "precision", "recall"])
        print(f"[OK] Temporal {clave}: AUC 2024 {salida[clave]['completo']['auc']:.4f}", flush=True)
    salida["bootstrap"] = bootstrap_por_hogar(yt.to_numpy(), probas, gt, n_rep=n_rep, pares=[("rf", "lr")])
    salida["delong_rf_vs_lr"] = delong(yt, probas["rf"], probas["lr"])
    # Comuna en 2024 con el modelo que no vio ese año (solo correlación: el error exige una calibración fuera de 2024).
    c = pd.DataFrame({"comuna": datos.meta["comuna"].to_numpy()[prueba], "y": yt.to_numpy(), "p": probas["rf"]})
    g = c.groupby("comuna").agg(n=("y", "size"), obs=("y", "mean"), pred=("p", "mean"))
    salida["correlacion_comunal_2024_rf"] = float(g["obs"].corr(g["pred"]))
    # Referencia: la tasa comunal de 2017 y 2022 como predicción de la tasa comunal de 2024.
    previa = pd.DataFrame({"comuna": datos.meta["comuna"].to_numpy()[pool], "y": yp.to_numpy()}).groupby("comuna")["y"].mean()
    comunas = g.join(previa.rename("previa"), how="inner")
    salida["tasa_comunal_previa_vs_2024"] = {
        "correlacion": float(comunas["obs"].corr(comunas["previa"])),
        "error_medio_pts": float(np.average((comunas["obs"] - comunas["previa"]).abs(), weights=comunas["n"]) * 100)}
    return salida


# --- 4. Ablación del Censo -----------------------------------------------------------------------

def variantes_variables(datos: Datos) -> Dict[str, List[str]]:
    return {
        "casen_censo": list(datos.X.columns),
        "solo_casen": datos.casen,
        "solo_censo": datos.censo,
        "casen_censo_sin21": datos.casen + datos.censo_otras,
        "solo_censo_sin21": datos.censo_otras,
        "solo_las21": datos.censo_hacinamiento,
    }


def etapa_ablacion(datos: Datos, cache: Cache, n_jobs: int, n_rep: int = N_BOOT) -> Dict:
    variantes = variantes_variables(datos)
    salida = {"variables": {k: len(v) for k, v in variantes.items()},
              "las_21": datos.censo_hacinamiento, "n_censo": len(datos.censo)}
    probas = {}
    for familia, fabrica in (("rf", fabrica_rf(n_jobs=n_jobs)), ("lr", fabrica_lr())):
        for v, cols in variantes.items():
            nombre = f"{familia}_{v}"
            res = cache.obtener(f"oof_abl_{nombre}", lambda f=fabrica, c=cols, n=nombre: oof(f, datos, c, n))
            probas[nombre] = res["proba"]
            salida[nombre] = resumen_modelo(res, datos)
    ref = tasa_comunal_fuera_de_fold(datos.meta, datos.y, datos.fold)
    salida["tasa_comunal"] = {"comunal": metricas_comunales(datos.meta, datos.y, ref), "auc_global": roc_auc_score(datos.y, ref)}
    y = datos.y.to_numpy()
    pares = []
    for familia in ("rf", "lr"):
        base = f"{familia}_casen_censo"
        pares += [(base, f"{familia}_solo_casen"), (base, f"{familia}_casen_censo_sin21"),
                  (f"{familia}_casen_censo_sin21", f"{familia}_solo_casen")]
    salida["bootstrap"] = cache.obtener("bootstrap_ablacion", lambda: bootstrap_por_hogar(
        y, probas, datos.grupos, n_rep=n_rep, pares=pares, metricas=("auc",)))
    # Año 2024 con modelos entrenados en 2017 y 2022.
    anio = datos.meta["anio"].to_numpy()
    pool, prueba = np.flatnonzero(np.isin(anio, (2017, 2022))), np.flatnonzero(anio == 2024)
    p24 = {}
    for familia, fabrica in (("rf", fabrica_rf(n_jobs=n_jobs)), ("lr", fabrica_lr())):
        for v in ("casen_censo", "solo_casen", "casen_censo_sin21", "solo_censo"):
            cols = variantes[v]
            m = cache.obtener(f"temporal_abl_{familia}_{v}", lambda f=fabrica, c=cols: f().fit(
                datos.X.iloc[pool][c], datos.y.iloc[pool]).predict_proba(datos.X.iloc[prueba][c])[:, 1])
            p24[f"{familia}_{v}"] = m
    pares24 = [(f"{f}_casen_censo", f"{f}_solo_casen") for f in ("rf", "lr")] + \
              [(f"{f}_casen_censo", f"{f}_casen_censo_sin21") for f in ("rf", "lr")]
    salida["temporal_2024"] = bootstrap_por_hogar(datos.y.iloc[prueba].to_numpy(), p24, datos.grupos.iloc[prueba],
                                                  n_rep=n_rep, pares=pares24, metricas=("auc",))
    return salida


# --- 5. Modelo por hogar ----------------------------------------------------------------------------

def tabla_por_hogar(datos: Datos) -> Dict:
    """Una fila por hogar: variables de persona promediadas y del hogar con su valor."""
    g = datos.grupos
    X = datos.X
    constantes = X.groupby(g)[COLUMNAS_HOGAR + datos.censo].nunique().max().max()
    agregados = X.groupby(g).agg({**{c: "mean" for c in COLUMNAS_PERSONA},
                                  **{c: "first" for c in COLUMNAS_HOGAR + datos.censo}})
    agregados["n_personas"] = g.groupby(g).size()
    y_h = datos.y.groupby(g).agg(["first", "nunique"])
    fold_h = pd.Series(datos.fold, index=g.index).groupby(g).agg(["first", "nunique"])
    assert y_h["nunique"].max() == 1 and fold_h["nunique"].max() == 1
    assert constantes == 1, "las variables de hogar y del Censo deben ser constantes dentro del hogar"
    return {"X": agregados[X.columns.tolist() + ["n_personas"]], "y": y_h["first"], "fold": fold_h["first"].to_numpy(),
            "hogares": agregados.index}


def etapa_hogar(datos: Datos, cache: Cache, n_jobs: int, p_personas_rf: np.ndarray, p_personas_lr: np.ndarray,
                n_rep: int = N_BOOT) -> Dict:
    h = tabla_por_hogar(datos)
    Xh, yh, fold_h = h["X"], h["y"].astype(int), h["fold"]
    folds_h = [(np.flatnonzero(fold_h != k), np.flatnonzero(fold_h == k)) for k in range(1, N_FOLDS + 1)]
    dh = Datos(Xh, yh.reset_index(drop=True), datos.meta.iloc[:0], pd.Series(Xh.index), fold_h, folds_h)
    cols = {"casen_censo": list(datos.X.columns), "solo_casen": datos.casen,
            "n_personas_casen_censo": list(datos.X.columns) + ["n_personas"],
            "n_personas_solo_casen": datos.casen + ["n_personas"]}
    y_p = datos.y.to_numpy()
    codigos_h = pd.Series(range(len(Xh)), index=Xh.index)
    a_persona = codigos_h.reindex(datos.grupos).to_numpy()          # fila del hogar de cada persona
    salida = {"n": {"hogares": int(len(Xh)), "prevalencia_hogar": float(yh.mean()),
                    "prevalencia_persona": float(y_p.mean())}}
    probas_persona = {}
    for familia, fabrica in (("rf", fabrica_rf(n_jobs=n_jobs)), ("lr", fabrica_lr())):
        for v, c in cols.items():
            nombre = f"hogar_{familia}_{v}"
            res = cache.obtener(f"oof_{nombre}", lambda f=fabrica, c=c, n=nombre: oof(f, dh, c, n))
            p_h = res["proba"]
            p_per = p_h[a_persona]
            probas_persona[nombre] = p_per
            salida[nombre] = {
                "por_fold": res["por_fold"], "resumen": resumen_folds(res["por_fold"], ["auc", "ap"]),
                "auc_hogar": roc_auc_score(yh, p_h), "ap_hogar": average_precision_score(yh, p_h),
                "auc_persona": roc_auc_score(y_p, p_per), "ap_persona": average_precision_score(y_p, p_per)}
    # Referencia: el modelo de personas evaluado por hogar (probabilidad media de sus integrantes).
    for familia, p in (("rf", p_personas_rf), ("lr", p_personas_lr)):
        p_h = pd.Series(p).groupby(datos.grupos.to_numpy()).mean().reindex(Xh.index).to_numpy()
        salida[f"personas_{familia}"] = {"auc_hogar": roc_auc_score(yh, p_h), "ap_hogar": average_precision_score(yh, p_h),
                                         "auc_persona": roc_auc_score(y_p, p), "ap_persona": average_precision_score(y_p, p)}
    # Diferencia pareada por persona entre el modelo de hogar y el de personas (RF, CASEN + Censo).
    probas = {"personas_rf": p_personas_rf, "personas_lr": p_personas_lr,
              "hogar_rf": probas_persona["hogar_rf_casen_censo"], "hogar_lr": probas_persona["hogar_lr_casen_censo"]}
    salida["bootstrap_persona"] = bootstrap_por_hogar(
        y_p, probas, datos.grupos, n_rep=n_rep, pares=[("hogar_rf", "personas_rf"), ("hogar_lr", "personas_lr")],
        metricas=("auc",))
    return salida


# --- 6. SHAP con dos semillas ----------------------------------------------------------------------------

def _shap_importancia(modelo, X_test: pd.DataFrame, n: int, semilla: int) -> Dict:
    from src.explainability import calcular_shap, muestra_shap
    muestra = muestra_shap(X_test, n=n, random_state=semilla)
    t0 = time.time()
    valores, _ = calcular_shap(modelo, muestra)
    imp = pd.Series(np.abs(valores).mean(axis=0), index=muestra.columns)
    return {"semilla": semilla, "n": int(len(muestra)), "segundos": time.time() - t0,
            "importancia": imp.to_dict(), "indices": muestra.index.tolist()}


def comparar_rankings(a: Dict, b: Dict, casen: List[str], top: int = 10) -> Dict:
    """Spearman entre los dos rankings de importancia, y coincidencia de las ``top`` primeras variables."""
    s = pd.DataFrame({"a": pd.Series(a["importancia"]), "b": pd.Series(b["importancia"])})
    grupo = pd.DataFrame({"a": s["a"][casen].tolist() + [s["a"].drop(casen).sum()],
                          "b": s["b"][casen].tolist() + [s["b"].drop(casen).sum()]}, index=casen + ["censo"])
    top_a, top_b = s["a"].nlargest(top).index.tolist(), s["b"].nlargest(top).index.tolist()
    return {"spearman_variables": float(s["a"].corr(s["b"], method="spearman")),
            "spearman_grupos": float(grupo["a"].corr(grupo["b"], method="spearman")),
            "top_a": top_a, "top_b": top_b, "coinciden_top": len(set(top_a) & set(top_b)),
            "mismo_orden_top": top_a == top_b}


def etapa_shap(n_jobs: int = 3, semillas=(42, 7), n_grande: int = 6000) -> Dict:
    """SHAP del Random Forest final (entrenado con el split aleatorio por hogar) con dos muestras de 3.000 personas."""
    X_train, _, X_test, y_train, _, y_test = construir_matriz_ml(aplicar_smote=False)
    modelo = fabrica_rf(n_jobs=-1)().fit(X_train, y_train)
    pedidos = [(3000, s) for s in semillas] + [(n_grande, semillas[0])]
    resultados = joblib.Parallel(n_jobs=n_jobs)(joblib.delayed(_shap_importancia)(modelo, X_test, n, s) for n, s in pedidos)
    casen = list(VARIABLES_CASEN)
    r1, r2, r6 = resultados
    ranking = lambda r: pd.Series(r["importancia"]).sort_values(ascending=False)
    return {"n_test": int(len(X_test)), "muestras": [{k: v for k, v in r.items() if k not in ("importancia", "indices")}
                                                       for r in resultados],
            "semilla_a_vs_b": comparar_rankings(r1, r2, casen),
            "semilla_a_vs_6000": comparar_rankings(r1, r6, casen),
            "ranking_a": ranking(r1).head(15).to_dict(), "ranking_b": ranking(r2).head(15).to_dict(),
            "ranking_6000": ranking(r6).head(15).to_dict(),
            "importancia_grupos_a": {**{c: r1["importancia"][c] for c in casen},
                                     "censo_total": sum(v for k, v in r1["importancia"].items() if k not in casen)},
            "importancia_grupos_b": {**{c: r2["importancia"][c] for c in casen},
                                     "censo_total": sum(v for k, v in r2["importancia"].items() if k not in casen)}}


# --- 7. Referencia sin agrupar por hogar (la filtración) -----------------------------------------------------

# Random Forest que eligió la búsqueda sin agrupar de la corrida del 21/10 (memoriza el hogar).
RF_SIN_AGRUPAR = dict(n_estimators=300, max_depth=None, min_samples_leaf=1, min_samples_split=10, max_features="sqrt")


def etapa_sin_agrupar(ruta: Path = RUTA_TUNING_SIN_AGRUPAR, n_jobs: int = -1) -> Dict:
    """Recalcula con los datos finales la referencia que muestra la filtración por hogar.

    Separa por persona (no por hogar) 70/15/15 y evalúa el modelo de la Entrega Final y el Random Forest que
    eligió la búsqueda sin agrupar. Actualiza ``tuning_resultados_sin_agrupar.json``, que lee el tablero
    (el valor anterior queda en ``valor_corrida_21_10``). El resto de ese archivo es histórico.
    """
    df = _construir_dataframe_unido()
    X, y = _separar_X_y(df)
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.30, stratify=y, random_state=RANDOM_STATE)
    X_val, X_te, y_val, y_te = train_test_split(X_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=RANDOM_STATE)
    salida = {"n": {"train": len(X_tr), "val": len(X_val), "test": len(X_te)}}
    referencia = modelo_entrega_final().fit(X_tr, y_tr)
    salida["rf_entrega_final"] = evaluar(referencia, X_val, y_val, X_te, y_te)
    # El modelo final (profundidad 6, pesos por clase) con el mismo split por persona: es lo que muestra el tablero.
    final = fabrica_rf(n_jobs=n_jobs)().fit(X_tr, y_tr)
    salida["rf_final"] = evaluar(final, X_val, y_val, X_te, y_te)
    fabrica = fabrica_rf(RF_SIN_AGRUPAR, n_jobs=n_jobs)
    memoriza = fabrica().fit(X_tr, y_tr)
    salida["rf_sin_agrupar"] = evaluar(memoriza, X_val, y_val, X_te, y_te)
    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    aucs = [roc_auc_score(y_tr.iloc[te], fabrica().fit(X_tr.iloc[tr], y_tr.iloc[tr]).predict_proba(X_tr.iloc[te])[:, 1])
            for tr, te in cv.split(X_tr, y_tr)]
    salida["rf_sin_agrupar"]["cv_auc_por_persona"] = {"media": float(np.mean(aucs)), "desv": desviacion(aucs), "por_fold": aucs}
    # Para comparar: el mismo modelo evaluado por hogar (corrida del RF final de esta fase, split por hogar).
    ruta = Path(ruta)
    historico = json.loads(ruta.read_text(encoding="utf-8")) if ruta.exists() else {"aleatorio": {"modelos": {}}}
    ref = historico["aleatorio"]["modelos"].setdefault("rf_entrega_final", {"evaluacion": {}})
    anterior = ref["evaluacion"].get("auc_roc")
    if "valor_corrida_21_10" not in ref:
        ref["valor_corrida_21_10"] = anterior
    ref["evaluacion"] = salida["rf_entrega_final"]
    historico["aleatorio"]["modelos"]["rf_final_sin_agrupar"] = {"evaluacion": salida["rf_final"]}
    historico["aleatorio"]["n"] = salida["n"]
    historico["aleatorio"]["recalculado_fase6"] = {
        "nota": "Split por persona con los datos finales (quintil_ingreso). Solo rf_entrega_final, rf_final y rf_sin_agrupar se recalcularon; "
                "la búsqueda sin agrupar de la corrida del 21/10 es histórica.", **{k: v for k, v in salida.items() if k != "n"}}
    ruta.write_text(json.dumps(a_json(historico), ensure_ascii=False, indent=2), encoding="utf-8")
    return salida


# --- Orquestación -----------------------------------------------------------------------------------------

ETAPAS = ("candidatas", "final", "temporal", "ablacion", "hogar", "shap", "sin_agrupar")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--etapa", default="todo", choices=ETAPAS + ("todo",))
    parser.add_argument("--salida", type=Path, default=RUTA_SALIDA, help="JSON de resultados (se actualiza por etapa).")
    parser.add_argument("--cache", type=Path, default=None, help="Directorio para guardar ajustes intermedios.")
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--tuning", type=Path, default=RUTA_RESULTADOS, help="JSON de src.tuning con la configuración elegida.")
    parser.add_argument("--n-boot", type=int, default=N_BOOT)
    args = parser.parse_args()

    etapas = ETAPAS if args.etapa == "todo" else (args.etapa,)
    cache = Cache(args.cache)
    resultados = json.loads(args.salida.read_text(encoding="utf-8")) if args.salida.exists() else {}
    datos = cargar_datos() if any(e not in ("shap", "sin_agrupar") for e in etapas) else None
    resultados["config"] = {"n_folds": N_FOLDS, "n_boot": args.n_boot, "semilla": RANDOM_STATE,
                            "rf_params": {k: v for k, v in RF_PARAMS.items() if k not in ("n_jobs",)}, "lr_C": LR_C}
    for etapa in etapas:
        t0 = time.time()
        print(f"\n===== Etapa {etapa} =====", flush=True)
        if etapa == "candidatas":
            resultados[etapa] = etapa_candidatas(datos, cache, args.n_jobs, args.tuning, args.n_boot)
        elif etapa == "final":
            resultados[etapa] = etapa_final(datos, cache, args.n_jobs, args.n_boot)
        elif etapa == "temporal":
            resultados[etapa] = etapa_temporal(datos, cache, args.n_jobs, args.n_boot)
        elif etapa == "ablacion":
            resultados[etapa] = etapa_ablacion(datos, cache, args.n_jobs, args.n_boot)
        elif etapa == "hogar":
            p_rf = cache.obtener("oof_final_rf", lambda: oof(fabrica_rf(n_jobs=args.n_jobs), datos, nombre="RF final"))["proba"]
            p_lr = cache.obtener("oof_final_lr", lambda: oof(fabrica_lr(), datos, nombre="LR final"))["proba"]
            resultados[etapa] = etapa_hogar(datos, cache, args.n_jobs, p_rf, p_lr, args.n_boot)
        elif etapa == "shap":
            resultados[etapa] = etapa_shap()
        elif etapa == "sin_agrupar":
            resultados[etapa] = etapa_sin_agrupar(n_jobs=args.n_jobs)
        resultados[etapa]["segundos"] = round(time.time() - t0)
        args.salida.parent.mkdir(parents=True, exist_ok=True)
        args.salida.write_text(json.dumps(a_json(resultados), ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[OK] Etapa {etapa} guardada en {args.salida} ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
