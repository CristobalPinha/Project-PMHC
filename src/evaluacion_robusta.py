"""Utilidades de evaluación de la corrida unificada (Fase 6): intervalos, comparación de modelos y métricas comunales.

Reúne las piezas estadísticas que usa ``src.corrida_unificada``:

- :class:`EvaluadorPonderado`: AUC-ROC, precisión promedio y captura en el tope del
  ranking con pesos por observación. El bootstrap por hogar usa como peso cuántas
  veces entra cada hogar en el remuestreo, lo que equivale a duplicar sus filas pero
  sin reconstruir la matriz (1.000 réplicas en segundos).
- :func:`bootstrap_por_hogar`: intervalos de percentiles y diferencias pareadas entre modelos.
- :func:`delong`: prueba de DeLong para dos AUC correlacionados (ignora que las personas de
  un hogar no son independientes; el bootstrap por hogar es la prueba principal).
- :func:`v_cramer`: asociación entre dos variables nominales (usada en la matriz del tablero).
- :func:`metricas_comunales`: correlación y error medio entre el riesgo predicho y la tasa
  observada por comuna y año (lo que muestra el tablero).
"""

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats

NIVEL_IC = 0.95


def _inicios_de_grupo(valores_ordenados: np.ndarray) -> np.ndarray:
    """Índices donde empieza cada grupo de valores iguales (el arreglo ya viene ordenado)."""
    return np.flatnonzero(np.r_[True, np.diff(valores_ordenados) != 0])


class EvaluadorPonderado:
    """Métricas de ranking con pesos, calculadas sobre un orden fijado de antemano.

    ``y`` es 0/1 y ``proba`` la puntuación del modelo. Los empates se tratan como en
    scikit-learn (AUC con medio punto por empate; precisión promedio con los empates en
    un solo umbral), así que con pesos enteros el resultado coincide con duplicar las filas.
    """

    def __init__(self, y: Sequence, proba: Sequence):
        self.y = np.asarray(y, dtype=float)
        p = np.asarray(proba, dtype=float)
        self._asc = np.argsort(p, kind="mergesort")
        self._ini_asc = _inicios_de_grupo(p[self._asc])
        self._desc = self._asc[::-1]
        self._ini_desc = _inicios_de_grupo(p[self._desc])

    def auc(self, w: Optional[np.ndarray] = None) -> float:
        w = np.ones_like(self.y) if w is None else np.asarray(w, dtype=float)
        ys, ws = self.y[self._asc], w[self._asc]
        pos, neg = ws * ys, ws * (1 - ys)
        debajo = (np.cumsum(neg) - neg)[self._ini_asc]
        pos_g, neg_g = np.add.reduceat(pos, self._ini_asc), np.add.reduceat(neg, self._ini_asc)
        return float((pos_g * (debajo + 0.5 * neg_g)).sum() / (pos.sum() * neg.sum()))

    def precision_promedio(self, w: Optional[np.ndarray] = None) -> float:
        w = np.ones_like(self.y) if w is None else np.asarray(w, dtype=float)
        ys, ws = self.y[self._desc], w[self._desc]
        pos, neg = ws * ys, ws * (1 - ys)
        tp = np.cumsum(np.add.reduceat(pos, self._ini_desc))
        fp = np.cumsum(np.add.reduceat(neg, self._ini_desc))
        incremento = np.add.reduceat(pos, self._ini_desc) / pos.sum()
        total = tp + fp
        precision = np.divide(tp, total, out=np.zeros_like(tp), where=total > 0)   # remuestreos con peso 0 en el tope
        return float((incremento * precision).sum())

    def captura(self, fraccion: float, w: Optional[np.ndarray] = None) -> float:
        """Proporción de los casos que quedan dentro del ``fraccion`` de personas con mayor riesgo."""
        w = np.ones_like(self.y) if w is None else np.asarray(w, dtype=float)
        ys, ws = self.y[self._desc], w[self._desc]
        corte = int(np.searchsorted(np.cumsum(ws), fraccion * ws.sum(), side="right"))
        return float((ws * ys)[:corte].sum() / (ws * ys).sum())


def pesos_bootstrap(codigos: np.ndarray, n_grupos: int, rng: np.random.Generator) -> np.ndarray:
    """Peso de cada fila = veces que su hogar sale en un remuestreo de hogares con reemplazo."""
    veces = np.bincount(rng.integers(0, n_grupos, n_grupos), minlength=n_grupos)
    return veces[codigos].astype(float)


def resumen_ic(valores: np.ndarray, estimado: float, nivel: float = NIVEL_IC) -> Dict[str, float]:
    """Estimado puntual, intervalo de percentiles, error estándar y media del bootstrap."""
    a = (1 - nivel) / 2 * 100
    return {"estimado": float(estimado), "ic_inf": float(np.percentile(valores, a)),
            "ic_sup": float(np.percentile(valores, 100 - a)), "ee": float(np.std(valores, ddof=1)),
            "media_boot": float(np.mean(valores))}


def bootstrap_por_hogar(y: Sequence, probas: Dict[str, np.ndarray], grupos: Sequence,
                        n_rep: int = 1000, semilla: int = 42,
                        pares: Iterable[Tuple[str, str]] = (), metricas: Sequence[str] = ("auc", "ap"),
                        pesos_base: Optional[np.ndarray] = None) -> Dict:
    """Bootstrap agrupado por hogar de AUC-ROC y precisión promedio, con diferencias pareadas.

    Se remuestrean hogares completos (no personas) con reemplazo, y cada réplica se usa para
    todos los modelos, así que las diferencias entre modelos son pareadas. ``pesos_base``
    (p. ej. el factor de expansión) se multiplica por el peso del remuestreo.
    """
    codigos, unicos = pd.factorize(np.asarray(grupos))
    n_grupos = len(unicos)
    evaluadores = {m: EvaluadorPonderado(y, p) for m, p in probas.items()}
    f = {"auc": lambda e, w: e.auc(w), "ap": lambda e, w: e.precision_promedio(w)}
    rng = np.random.default_rng(semilla)
    base = None if pesos_base is None else np.asarray(pesos_base, dtype=float)
    valores = {(m, k): np.empty(n_rep) for m in probas for k in metricas}
    for r in range(n_rep):
        w = pesos_bootstrap(codigos, n_grupos, rng)
        if base is not None:
            w = w * base
        for m, e in evaluadores.items():
            for k in metricas:
                valores[(m, k)][r] = f[k](e, w)
    salida: Dict = {"n_rep": n_rep, "n_hogares": int(n_grupos), "modelos": {}, "diferencias": {}}
    puntual = {m: {k: f[k](e, base) for k in metricas} for m, e in evaluadores.items()}
    for m in probas:
        salida["modelos"][m] = {k: resumen_ic(valores[(m, k)], puntual[m][k]) for k in metricas}
    for a, b in pares:
        salida["diferencias"][f"{a} - {b}"] = {}
        for k in metricas:
            d = valores[(a, k)] - valores[(b, k)]
            res = resumen_ic(d, puntual[a][k] - puntual[b][k])
            res["p_bootstrap"] = float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))
            salida["diferencias"][f"{a} - {b}"][k] = res
    return salida


def captura_con_ic(y: Sequence, proba: np.ndarray, grupos: Sequence, fracciones=(0.1, 0.2, 0.3),
                   n_rep: int = 500, semilla: int = 42) -> Dict:
    """Casos capturados y lift en el tope del ranking, con IC por bootstrap de hogares."""
    codigos, unicos = pd.factorize(np.asarray(grupos))
    e = EvaluadorPonderado(y, proba)
    rng = np.random.default_rng(semilla)
    boots = {q: np.empty(n_rep) for q in fracciones}
    for r in range(n_rep):
        w = pesos_bootstrap(codigos, len(unicos), rng)
        for q in fracciones:
            boots[q][r] = e.captura(q, w)
    return {f"{int(q * 100)}": {"captura": resumen_ic(boots[q], e.captura(q)),
                                "lift": resumen_ic(boots[q] / q, e.captura(q) / q)} for q in fracciones}


# --- DeLong -------------------------------------------------------------------------------

def _componentes_delong(y: np.ndarray, proba: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
    pos, neg = proba[y == 1], proba[y == 0]
    m, n = len(pos), len(neg)
    todos = np.r_[pos, neg]
    rango_todos = stats.rankdata(todos, method="average")
    rango_pos = stats.rankdata(pos, method="average")
    rango_neg = stats.rankdata(neg, method="average")
    v10 = (rango_todos[:m] - rango_pos) / n
    v01 = 1.0 - (rango_todos[m:] - rango_neg) / m
    return float(v10.mean()), v10, v01


def delong(y: Sequence, p1: Sequence, p2: Sequence) -> Dict[str, float]:
    """Prueba de DeLong (Sun y Xu, 2014) para la diferencia de dos AUC sobre las mismas observaciones.

    Supone observaciones independientes: con varias personas por hogar subestima la varianza,
    por lo que se informa como contraste y no reemplaza al bootstrap por hogar.
    """
    y = np.asarray(y).astype(int)
    a1, v10_1, v01_1 = _componentes_delong(y, np.asarray(p1, dtype=float))
    a2, v10_2, v01_2 = _componentes_delong(y, np.asarray(p2, dtype=float))
    m, n = len(v10_1), len(v01_1)
    s10 = np.cov(np.vstack([v10_1, v10_2]))
    s01 = np.cov(np.vstack([v01_1, v01_2]))
    s = s10 / m + s01 / n
    varianza = s[0, 0] + s[1, 1] - 2 * s[0, 1]
    z = (a1 - a2) / np.sqrt(varianza) if varianza > 0 else 0.0
    return {"auc_1": a1, "auc_2": a2, "diferencia": a1 - a2, "ee": float(np.sqrt(max(varianza, 0))),
            "z": float(z), "p": float(2 * stats.norm.sf(abs(z)))}


# --- V de Cramér --------------------------------------------------------------------------

def v_cramer(a: Sequence, b: Sequence, corregir: bool = True) -> float:
    """V de Cramér entre dos variables categóricas (0 sin asociación, 1 asociación perfecta).

    Con ``corregir`` aplica la corrección de sesgo de Bergsma (2013), que evita que variables
    con muchas categorías parezcan asociadas solo por azar. Ignora los pares con dato faltante.
    """
    tabla = pd.crosstab(pd.Series(np.asarray(a)), pd.Series(np.asarray(b)))
    n = tabla.to_numpy().sum()
    if n == 0 or min(tabla.shape) < 2:
        return 0.0
    chi2 = stats.chi2_contingency(tabla.to_numpy(), correction=False)[0]
    r, k = tabla.shape
    phi2 = chi2 / n
    if corregir:
        phi2 = max(0.0, phi2 - (k - 1) * (r - 1) / (n - 1))
        r = r - (r - 1) ** 2 / (n - 1)
        k = k - (k - 1) ** 2 / (n - 1)
    denominador = min(k - 1, r - 1)
    return float(np.sqrt(phi2 / denominador)) if denominador > 0 else 0.0


# --- Métricas por comuna ---------------------------------------------------------------------

def metricas_comunales(meta: pd.DataFrame, y: Sequence, proba: Sequence) -> Dict[int, Dict[str, float]]:
    """Por año: correlación entre comunas y error medio absoluto (en puntos, ponderado por personas).

    ``meta`` trae ``comuna`` y ``anio``; ``proba`` es el riesgo calibrado de cada persona.
    """
    df = pd.DataFrame({"comuna": meta["comuna"].to_numpy(), "anio": meta["anio"].to_numpy(),
                       "y": np.asarray(y, dtype=float), "p": np.asarray(proba, dtype=float)})
    salida = {}
    for anio, g in df.groupby("anio"):
        c = g.groupby("comuna").agg(n=("y", "size"), obs=("y", "mean"), pred=("p", "mean"))
        salida[int(anio)] = {
            "correlacion": float(c["obs"].corr(c["pred"])),
            "error_medio_pts": float(np.average((c["obs"] - c["pred"]).abs(), weights=c["n"]) * 100),
            "comunas": int(len(c)),
        }
    return salida


def tasa_comunal_fuera_de_fold(meta: pd.DataFrame, y: Sequence, fold: np.ndarray) -> np.ndarray:
    """Predicción trivial: la tasa observada de la comuna en los otros folds (referencia de comparación)."""
    y = np.asarray(y, dtype=float)
    comuna = meta["comuna"].to_numpy()
    pred = np.zeros(len(y))
    for k in np.unique(fold):
        este = fold == k
        tasa = pd.Series(y[~este]).groupby(comuna[~este]).mean()
        pred[este] = pd.Series(comuna[este]).map(tasa).fillna(y[~este].mean()).to_numpy()
    return pred


def desviacion(valores: Sequence[float]) -> float:
    """Desviación estándar entre folds (ddof = 0, igual que ``cv_results_`` de scikit-learn)."""
    return float(np.std(np.asarray(valores, dtype=float)))


def resumen_folds(filas: List[Dict[str, float]], claves: Sequence[str]) -> Dict[str, Dict[str, float]]:
    """Media y desviación entre folds de cada métrica de una lista de diccionarios por fold."""
    return {k: {"media": float(np.mean([f[k] for f in filas])), "desv": desviacion([f[k] for f in filas])}
            for k in claves}
