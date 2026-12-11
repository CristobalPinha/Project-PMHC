"""Análisis complementarios pedidos en la revisión final de la memoria (diciembre de 2026).

Cada etapa responde a una observación del informe de revisión, identificada por su ID (I3, D1, D2, ...),
y reutiliza las piezas de la corrida unificada (``src.corrida_unificada``): la misma matriz (68 variables,
121.523 personas), las mismas 5 particiones ``StratifiedGroupKFold`` agrupadas por año-folio, la semilla 42 y
los hiperparámetros finales (Random Forest de profundidad 6, 400 árboles, hoja 5, división 5, ``max_features``
0,5 y pesos de clase; Regresión Logística con su ``Pipeline`` y C = 0,01). Nada de lo que aquí se calcula
cambia el modelo final ni las cifras de ``reports/corrida_unificada.json``: son análisis de sensibilidad y
verificaciones.

Salidas: ``reports/fase6/complementarios.json`` (una clave por ID) y ``reports/fase6/complementarios.md``
(resumen legible en español con cada cifra, su significado y cómo se calculó).

Etapas:

- I3: efecto de diseño de los intervalos de Wilson (suma de m² sobre suma de m del tamaño del hogar).
- F3: prevalencias por año con dos decimales (Tabla 3.3).
- G12: cifras históricas del esquema temporal de la búsqueda sin agrupar.
- D3: regla de selección con desviación muestral (ddof = 1).
- D13, D14: cómo se calculan la tasa comunal observada, la correlación comunal, las réplicas y el umbral.
- G11: correlaciones de ``verificar_materiales``.
- D10: AUC-ROC de la Regresión Logística actual en la zona baja de C.
- D1: Regresión Logística con variables indicadoras para las nominales, y razones de chances.
- D2: error comunal medio de 2017 y 2022 con tres decimales.
- E5: diferencia pareada de captura entre Random Forest y Regresión Logística.
- E7: AUC-ROC univariado fuera de muestra.
- E8: el Censo reemplazado por la comuna (indicadoras o tasa observada fuera de partición).
- E1: bosque sin límite de profundidad con la partición aleatoria por hogar (Tabla 4.7 y Figura 4.3).
- D16: particiones agrupadas por vivienda (``id_vivienda``).
- D5: datos faltantes por variable y año antes de imputar (CSV crudos de CASEN).

Uso: python -m src.analisis_complementarios --etapa D1|E1|...|todo [--cache <carpeta>] [--n-jobs 6]
"""

import argparse
import json
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from threadpoolctl import threadpool_limits

from src import corrida_unificada as cu
from src.config import DIR_CASEN_CRUDOS, RUTA_PREDICCIONES_OOF, RUTA_TUNING_POR_HOGAR, RUTA_TUNING_SIN_AGRUPAR
from src.evaluacion_robusta import (
    EvaluadorPonderado,
    bootstrap_por_hogar,
    captura_con_ic,
    delong,
    desviacion,
    metricas_comunales,
    pesos_bootstrap,
    resumen_ic,
    resumen_folds,
    tasa_comunal_fuera_de_fold,
)
from src.models import LR_C, RANDOM_STATE, construir_pipeline_lr

RUTA_SALIDA = Path("reports/fase6/complementarios.json")
RUTA_MD = RUTA_SALIDA.with_suffix(".md")
RUTA_CORRIDA = cu.RUTA_SALIDA
N_JOBS_DEFECTO = 6
N_BOOT = cu.N_BOOT

# Variables de CASEN codificadas como número sin orden ni distancia: tenencia, tipo de vivienda, material de
# los muros (incluye el código 9 "no sabe", que no es un nivel de material) y nacionalidad. allega_int,
# allega_ext y esc_no_aplica son binarias (0/1: una indicadora ya es su codificación) y quintil_ingreso es
# ordinal con pasos iguales; edad y esc son cuantitativas. Las 58 del Censo son proporciones y estadísticos.
NOMINALES = ["ten_viv", "v1", "v2", "r1a"]
GRILLA_C_PROYECTO = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]            # src.tuning.optimizar_regresion_logistica
GRILLA_C = [0.001, 0.003] + GRILLA_C_PROYECTO
GRILLA_C_D10 = [0.001, 0.003, 0.01, 0.03, 0.1, 1.0]
FRACCIONES_CAPTURA = (0.1, 0.2, 0.3)
N_MIN_CATEGORIA_OR = 100        # categorías con menos personas se agrupan en "otros códigos" solo para las razones de chances


# --- Contexto compartido entre etapas -----------------------------------------------------------------

class Contexto:
    """Datos, caché y predicciones fuera de muestra compartidas entre etapas (se calculan una sola vez)."""

    def __init__(self, cache_dir: Optional[Path] = None, n_jobs: int = N_JOBS_DEFECTO, n_boot: int = N_BOOT,
                 resultados: Optional[Dict] = None):
        self.cache = cu.Cache(cache_dir)
        self.n_jobs = n_jobs
        self.n_boot = n_boot
        self.resultados = resultados if resultados is not None else {}
        self._datos = None
        self._memo: Dict = {}

    @property
    def datos(self) -> cu.Datos:
        if self._datos is None:
            self._datos = cu.cargar_datos()
        return self._datos

    def memo(self, nombre: str, calcular: Callable, disco: bool = True):
        if nombre not in self._memo:
            self._memo[nombre] = self.cache.obtener(nombre, calcular) if disco else calcular()
        return self._memo[nombre]

    def oof(self, nombre: str, fabrica: Callable, columnas: Optional[List[str]] = None) -> Dict:
        return self.memo(f"oof_{nombre}", lambda: cu.oof(fabrica, self.datos, columnas, nombre))

    def rf(self) -> np.ndarray:
        return self.oof("rf_final", cu.fabrica_rf(n_jobs=self.n_jobs))["proba"]

    def lr(self) -> np.ndarray:
        return self.oof("lr_final", cu.fabrica_lr())["proba"]

    def particion_busqueda(self):
        """Partición aleatoria por hogar 70/15/15 de ``src.tuning`` (con los grupos del entrenamiento)."""
        from src.features import construir_matriz_ml
        return self.memo("particion_busqueda", lambda: construir_matriz_ml(aplicar_smote=False, devolver_grupos=True),
                         disco=False)

    def corrida(self) -> Dict:
        return self.memo("corrida_json", lambda: json.loads(RUTA_CORRIDA.read_text(encoding="utf-8")), disco=False)


# --- Piezas reutilizables -------------------------------------------------------------------------------

def construir_pipeline_lr_indicadoras(C: float = LR_C, nominales: Sequence[str] = NOMINALES) -> Pipeline:
    """La Regresión Logística del proyecto con un ``OneHotEncoder`` para las nominales antes del escalado.

    Es el mismo ``Pipeline`` de ``src.models.construir_pipeline_lr`` (estandarización y regresión con pesos de
    clase) precedido de las indicadoras; todo se ajusta dentro de cada partición de entrenamiento. Las
    categorías que no aparecen en el entrenamiento quedan con todas sus indicadoras en cero.
    """
    indicadoras = ColumnTransformer(
        [("nominales", OneHotEncoder(handle_unknown="ignore", sparse_output=False), list(nominales))],
        remainder="passthrough", verbose_feature_names_out=False)
    return Pipeline([("indicadoras", indicadoras), *construir_pipeline_lr(C).steps])


def fabrica_lr_indicadoras(C: float = LR_C, columnas: Optional[Sequence[str]] = None) -> Callable:
    """Fábrica para ``cu.oof``: indicadoras solo para las nominales presentes en ``columnas``."""
    nominales = [c for c in NOMINALES if columnas is None or c in columnas]

    def crear():
        return construir_pipeline_lr_indicadoras(C, nominales) if nominales else construir_pipeline_lr(C)
    return crear


def efecto_diseno(tamanos: Sequence[float]) -> Dict[str, float]:
    """Efecto de diseño de una proporción por persona cuando todo el hogar comparte la condición (ICC = 1).

    Con hogares de tamaños m_h, la varianza de la proporción por persona se multiplica por
    sum(m_h^2) / sum(m_h) respecto de personas independientes; el intervalo se ensancha por su raíz.
    """
    m = np.asarray(tamanos, dtype=float)
    deff = float((m ** 2).sum() / m.sum())
    return {"hogares": int(len(m)), "personas": int(m.sum()), "tamano_medio": float(m.mean()),
            "suma_m2_sobre_suma_m": deff, "raiz": float(np.sqrt(deff)), "raiz_tamano_medio": float(np.sqrt(m.mean()))}


def diferencia_captura_pareada(y: Sequence, probas: Dict[str, np.ndarray], grupos: Sequence, pares,
                               fracciones=FRACCIONES_CAPTURA, n_rep: int = N_BOOT, semilla: int = RANDOM_STATE) -> Dict:
    """Captura en el tope del ranking de cada modelo y diferencias pareadas, con bootstrap por hogar.

    Igual que ``evaluacion_robusta.captura_con_ic``, pero con las mismas réplicas para todos los modelos,
    de modo que la diferencia es pareada (p bilateral como en ``bootstrap_por_hogar``).
    """
    codigos, unicos = pd.factorize(np.asarray(grupos))
    ev = {m: EvaluadorPonderado(y, p) for m, p in probas.items()}
    rng = np.random.default_rng(semilla)
    boots = {(m, q): np.empty(n_rep) for m in probas for q in fracciones}
    for r in range(n_rep):
        w = pesos_bootstrap(codigos, len(unicos), rng)
        for m, e in ev.items():
            for q in fracciones:
                boots[(m, q)][r] = e.captura(q, w)
    salida = {"n_rep": n_rep, "n_hogares": int(len(unicos)), "modelos": {}, "diferencias": {}}
    for m, e in ev.items():
        salida["modelos"][m] = {f"{int(q * 100)}": resumen_ic(boots[(m, q)], e.captura(q)) for q in fracciones}
    for a, b in pares:
        salida["diferencias"][f"{a} - {b}"] = {}
        for q in fracciones:
            d = boots[(a, q)] - boots[(b, q)]
            res = resumen_ic(d, ev[a].captura(q) - ev[b].captura(q))
            res["p_bootstrap"] = float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))
            salida["diferencias"][f"{a} - {b}"][f"{int(q * 100)}"] = res
    return salida


def tasa_comunal_codificada(comuna: np.ndarray, y: np.ndarray, grupos: np.ndarray, tr: np.ndarray, te: np.ndarray,
                            n_interno: int = 5, semilla: int = RANDOM_STATE):
    """Tasa observada de la comuna como variable, sin usar la etiqueta de la propia persona ni de su hogar.

    Prueba: tasa de la comuna en todo el entrenamiento ``tr``. Entrenamiento: tasa en las otras particiones
    internas (``StratifiedGroupKFold`` por hogar dentro de ``tr``), para que el modelo no aprenda de una
    variable que contiene su propia etiqueta. Comunas sin datos reciben la tasa global correspondiente.
    """
    y = np.asarray(y, dtype=float)
    serie = lambda idx: pd.Series(y[idx]).groupby(comuna[idx]).mean()
    tasa_tr = serie(tr)
    enc_te = pd.Series(comuna[te]).map(tasa_tr).fillna(y[tr].mean()).to_numpy()
    enc_tr = np.zeros(len(tr))
    cv = StratifiedGroupKFold(n_splits=n_interno, shuffle=True, random_state=semilla)
    for a, b in cv.split(tr, y[tr], groups=grupos[tr]):
        tasa = serie(tr[a])
        enc_tr[b] = pd.Series(comuna[tr[b]]).map(tasa).fillna(y[tr[a]].mean()).to_numpy()
    return enc_tr, enc_te


def errores_estandar_conglomerados(Z: np.ndarray, y: np.ndarray, p: np.ndarray, grupos: Sequence) -> np.ndarray:
    """Matriz de covarianza robusta por conglomerado (sándwich) de una regresión logística sin penalización.

    V = G/(G-1) · H⁻¹ (Σ_g s_g s_gᵀ) H⁻¹, con H = Zᵀ diag(p(1-p)) Z y s_g la suma de Z_i (y_i - p_i) del hogar g.
    """
    H = (Z * (p * (1 - p))[:, None]).T @ Z
    H_inv = np.linalg.inv(H)
    puntaje = pd.DataFrame(Z * (y - p)[:, None]).groupby(np.asarray(grupos)).sum().to_numpy()
    G = puntaje.shape[0]
    return G / (G - 1) * H_inv @ (puntaje.T @ puntaje) @ H_inv


def razones_de_chances(X: pd.DataFrame, y: pd.Series, grupos: pd.Series, comuna: Optional[pd.Series] = None,
                       n_min: int = N_MIN_CATEGORIA_OR) -> Dict:
    """Regresión logística sin penalización ni pesos con las 10 variables de CASEN; IC robustos por hogar.

    Nominales como indicadoras con la categoría más frecuente como referencia (las de menos de ``n_min``
    personas se agrupan en "otros códigos"); edad por 10 años; el resto en su unidad. Con ``comuna`` se
    agregan efectos fijos de comuna (ocupan el lugar del Censo, que actúa como identificador de comuna).
    """
    from src.exportar_modelo import ETIQUETAS_CASEN, NOMBRES
    partes, info = [], {}
    for v in NOMINALES:
        conteo = X[v].value_counts()
        ref = int(conteo.idxmax())
        raras = sorted(int(c) for c in conteo[conteo < n_min].index)
        codigo = X[v].where(~X[v].isin(raras), other=-1).astype(int)
        etiqueta = lambda c, v=v: ("otros códigos con menos de %d personas (%s)" % (n_min, ", ".join(map(str, raras)))
                                   if c == -1 else ETIQUETAS_CASEN[v][2022].get(c, ETIQUETAS_CASEN[v][2017].get(c, str(c))))
        for c in sorted(codigo.unique()):
            if c == ref:
                continue
            nombre = f"{v}={'otros' if c == -1 else c}"
            partes.append((codigo == c).astype(float).rename(nombre))
            info[nombre] = {"variable": NOMBRES[v], "categoria": etiqueta(c), "referencia": etiqueta(ref),
                            "personas": int((codigo == c).sum())}
    unidades = {"allega_int": (1, "con frente a sin allegamiento interno"),
                "allega_ext": (1, "con frente a sin allegamiento externo"),
                "quintil_ingreso": (1, "por cada quintil más"), "esc": (1, "por cada año de escolaridad"),
                "esc_no_aplica": (1, "menor de 15 (escolaridad = 0) frente a 15 o más"),
                "edad": (10, "por cada 10 años de edad")}
    for v, (u, texto) in unidades.items():
        partes.append((X[v].astype(float) / u).rename(v))
        info[v] = {"variable": NOMBRES[v], "categoria": texto, "referencia": None, "personas": int(len(X))}
    if comuna is not None:
        ref_c = comuna.value_counts().idxmax()
        partes.append(pd.get_dummies(comuna, prefix="comuna", dtype=float).drop(columns=f"comuna_{ref_c}"))
    M = pd.concat(partes, axis=1)
    modelo = LogisticRegression(penalty=None, solver="newton-cholesky", max_iter=500).fit(M, y)
    beta = np.r_[modelo.intercept_, modelo.coef_[0]]
    Z = np.c_[np.ones(len(M)), M.to_numpy()]
    p = modelo.predict_proba(M)[:, 1]
    V = errores_estandar_conglomerados(Z, y.to_numpy(dtype=float), p, grupos)
    ee = np.sqrt(np.diag(V))
    z = stats.norm.ppf(0.975)
    nombres = ["intercepto"] + list(M.columns)
    filas = {}
    for i, n in enumerate(nombres):
        if n not in info:
            continue
        filas[n] = {**info[n], "coef": float(beta[i]), "ee_robusto": float(ee[i]), "or": float(np.exp(beta[i])),
                    "ic_inf": float(np.exp(beta[i] - z * ee[i])), "ic_sup": float(np.exp(beta[i] + z * ee[i])),
                    "p": float(2 * stats.norm.sf(abs(beta[i] / ee[i])))}
    return {"n": int(len(M)), "hogares": int(pd.Series(grupos).nunique()), "parametros": int(len(nombres)),
            "efectos_fijos_comuna": comuna is not None, "auc_en_muestra": float(roc_auc_score(y, p)),
            "iteraciones": int(np.max(modelo.n_iter_)), "razones": filas}


def _resumen_oof(res: Dict, datos: cu.Datos) -> Dict:
    """``cu.resumen_modelo`` sin repetir las predicciones (solo cifras)."""
    return cu.resumen_modelo(res, datos)


def _comunal_int(c: Dict) -> Dict:
    """Las claves de año del JSON vuelven como texto; ``elegir_configuracion`` las espera enteras."""
    return {**c, "comunal": {int(a): v for a, v in c["comunal"].items()}}


def _con_desviacion(candidatas: Dict, ddof: int) -> Dict:
    salida = {}
    for n, c in candidatas.items():
        c = _comunal_int(c)
        aucs = [f["auc"] for f in c["por_fold"]]
        c["resumen"] = {**c["resumen"], "auc": {**c["resumen"]["auc"], "desv": float(np.std(aucs, ddof=ddof))}}
        salida[n] = c
    return salida


def _metricas_completas(y, p) -> Dict[str, float]:
    return {"auc": float(roc_auc_score(y, p)), "ap": float(average_precision_score(y, p))}


def temporal_un_modelo(fabrica: Callable, datos: cu.Datos, columnas: Optional[List[str]] = None,
                       completo: bool = True) -> Dict:
    """Bloque por modelo de ``cu.etapa_temporal``: entrenar con 2017 y 2022 y predecir 2024 (mismo procedimiento)."""
    cols = columnas or list(datos.X.columns)
    anio = datos.meta["anio"].to_numpy()
    pool, prueba = np.flatnonzero(np.isin(anio, (2017, 2022))), np.flatnonzero(anio == 2024)
    Xp, yp, gp = datos.X.iloc[pool][cols], datos.y.iloc[pool], datos.grupos.iloc[pool]
    Xt, yt = datos.X.iloc[prueba][cols], datos.y.iloc[prueba]
    p = fabrica().fit(Xp, yp).predict_proba(Xt)[:, 1]
    salida = {"proba": p, "completo": cu._metricas_basicas(yt, p)}
    if not completo:
        return salida
    a, b = next(GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=RANDOM_STATE).split(Xp, groups=gp))
    interno = fabrica().fit(Xp.iloc[a], yp.iloc[a])
    p_val = interno.predict_proba(Xp.iloc[b])[:, 1]
    umbral = cu.umbral_por_f1(yp.iloc[b], p_val)
    p_interno = interno.predict_proba(Xt)[:, 1]
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(p_val, yp.iloc[b])
    salida["umbral_validacion"] = {"umbral": umbral, **cu._metricas_basicas(yt, p_interno, umbral)}
    salida["comunal_2024"] = metricas_comunales(datos.meta.iloc[prueba], yt, iso.predict(p_interno))[2024]
    cv = StratifiedGroupKFold(n_splits=cu.N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    sub = []
    for k, (tr, _) in enumerate(cv.split(Xp, yp, groups=gp), start=1):
        sub.append({"submuestra": k, **cu._metricas_basicas(yt, fabrica().fit(Xp.iloc[tr], yp.iloc[tr]).predict_proba(Xt)[:, 1])})
    salida["submuestras"] = sub
    salida["resumen_submuestras"] = resumen_folds(sub, ["auc", "ap"])
    return salida


def _sin_proba(d: Dict) -> Dict:
    return {k: v for k, v in d.items() if k != "proba"}


def _auc_por_c(fabrica_de_c: Callable, grilla: Sequence[float], X: pd.DataFrame, y: pd.Series, g: pd.Series) -> Dict:
    """Búsqueda de C como ``src.tuning`` (5 particiones por hogar del 70 % de entrenamiento, elegir por AUC media)."""
    from src.tuning import _cv
    splits = list(_cv().split(X, y, groups=g))
    filas = []
    for C in grilla:
        aucs = []
        for tr, te in splits:
            m = fabrica_de_c(C)().fit(X.iloc[tr], y.iloc[tr])
            aucs.append(float(roc_auc_score(y.iloc[te], m.predict_proba(X.iloc[te])[:, 1])))
        filas.append({"C": C, "auc_media": float(np.mean(aucs)), "auc_desv": desviacion(aucs), "auc_por_fold": aucs})
        print(f"[OK] búsqueda C = {C}: AUC {np.mean(aucs):.4f} ± {desviacion(aucs):.4f}", flush=True)
    elegido = max(filas, key=lambda f: f["auc_media"])      # empates: el primero de la grilla, como GridSearchCV
    return {"grilla": list(grilla), "por_c": filas, "C_elegido": elegido["C"], "auc_elegido": elegido["auc_media"]}


# --- I3 y F3: tamaño de los hogares y prevalencias -------------------------------------------------------

def etapa_i3(ctx: Contexto) -> Dict:
    d = ctx.datos
    hog = pd.DataFrame({"grupo": d.grupos, "anio": d.meta["anio"], "comuna": d.meta["comuna"]})
    tam = hog.groupby("grupo").agg(m=("grupo", "size"), anio=("anio", "first"), comuna=("comuna", "first"))
    global_ = efecto_diseno(tam["m"])
    por_anio = {int(a): efecto_diseno(g["m"]) for a, g in tam.groupby("anio")}
    celdas = tam.groupby(["comuna", "anio"])["m"].apply(lambda m: efecto_diseno(m)["raiz"])
    return {
        "metodo": "m_h = personas del hogar h en la matriz final (121.523 personas, 40.832 hogares). Si todos los "
                  "integrantes comparten la condición (correlación intraclase 1), el efecto de diseño de una "
                  "proporción por persona es suma(m_h^2)/suma(m_h); el intervalo de Wilson por persona debe "
                  "ensancharse por su raíz. También por año y por comuna-año (las celdas del tablero).",
        "global": global_, "por_anio": por_anio,
        "comuna_anio_raiz": {"celdas": int(len(celdas)), "min": float(celdas.min()), "p10": float(celdas.quantile(0.1)),
                             "mediana": float(celdas.median()), "p90": float(celdas.quantile(0.9)),
                             "max": float(celdas.max())},
        "raiz_2_98": float(np.sqrt(2.98)),
    }


def etapa_f3(ctx: Contexto) -> Dict:
    d = ctx.datos
    df = pd.DataFrame({"anio": d.meta["anio"], "y": d.y, "grupo": d.grupos})
    hog = df.drop_duplicates("grupo")
    filas = {int(a): {"personas": int(len(g)), "hogares": int(g["grupo"].nunique()), "prevalencia_personas_pct": float(g["y"].mean() * 100),
                      "prevalencia_hogares_pct": float(hog.loc[hog["anio"] == a, "y"].mean() * 100)}
             for a, g in df.groupby("anio")}
    filas["total"] = {"personas": int(len(df)), "hogares": int(hog.shape[0]), "prevalencia_personas_pct": float(df["y"].mean() * 100),
                      "prevalencia_hogares_pct": float(hog["y"].mean() * 100)}
    return {"metodo": "Nada que calcular para F3: se entregan las prevalencias de la Tabla 3.3 con dos decimales para unificar.",
            "por_anio": filas}


# --- G12: búsqueda temporal sin agrupar (histórica) ---------------------------------------------------------

def etapa_g12(ctx: Contexto) -> Dict:
    t = json.loads(Path(RUTA_TUNING_SIN_AGRUPAR).read_text(encoding="utf-8"))
    tem = t["temporal"]
    rf = tem["modelos"]["random_forest"]
    actual = ctx.corrida()["temporal"]["n"]
    return {
        "fuente": "reports/" + Path(RUTA_TUNING_SIN_AGRUPAR).name,
        "esquema": "temporal: entrenamiento 2017+2022 con búsqueda de 5 particiones por persona (StratifiedKFold), prueba 2024",
        "hiperparametros": rf["hiperparametros"], "balanceo": rf["balanceo"],
        "auc_cv_por_persona": rf["cv"]["roc_auc"], "auc_prueba_2024": rf["evaluacion"]["auc_roc"],
        "ap_prueba_2024": rf["evaluacion"]["average_precision"],
        "n_archivo": tem["n"],
        "n_corrida_final": {"entrenamiento": actual["entrenamiento"], "prueba": actual["prueba"]},
        "misma_version_de_datos": tem["n"]["test"] == actual["prueba"],
        "esquema_aleatorio_historico": {"auc_cv_por_persona": t["aleatorio"]["modelos"]["random_forest"]["cv"]["roc_auc"],
                                        "auc_prueba": t["aleatorio"]["modelos"]["random_forest"]["evaluacion"]["auc_roc"]},
        "fecha": "El JSON no guarda la fecha. reports/tuning_report.md (corrida unificada del 15 y 16/11/2026) dice que "
                 "la búsqueda sin agrupar completa es la del 21/10/2026 y que no se repitió; el archivo se reescribió el "
                 "16/11/2026 (etapa sin_agrupar de src.corrida_unificada), que solo actualizó aleatorio.n, "
                 "rf_entrega_final, rf_final_sin_agrupar y recalculado_fase6.",
        "aviso": "aleatorio.n del archivo tiene los tamaños de la partición por persona de los datos finales, pero "
                 "aleatorio.modelos.random_forest y todo el bloque temporal son de la corrida del 21/10.",
    }


# --- D3 y D2: regla de selección ---------------------------------------------------------------------------

def etapa_d3(ctx: Contexto) -> Dict:
    cand = ctx.corrida()["candidatas"]["candidatas"]
    rf = {n: c for n, c in cand.items() if c.get("familia") == "rf"}
    folds = [f["auc"] for f in rf["tuning"]["por_fold"]]
    salida = {"auc_por_fold_rf_final": folds, "media": float(np.mean(folds)),
              "desv_ddof0": float(np.std(folds)), "desv_ddof1": float(np.std(folds, ddof=1))}
    for ddof in (0, 1):
        sel = cu.elegir_configuracion(_con_desviacion(rf, ddof))
        mejor = max(rf.values(), key=lambda c: c["auc_global"])["auc_global"]
        brechas = {n: mejor - c["auc_global"] for n, c in rf.items()}
        salida[f"ddof{ddof}"] = {"tolerancia": sel["tolerancia_auc"], "elegida": sel["elegida"],
                                 "equivalentes": sel["equivalentes"], "descartadas": sel["descartadas"],
                                 "brecha_auc": brechas,
                                 "margen": {n: sel["tolerancia_auc"] - b for n, b in brechas.items()},
                                 "puntaje_2017_2022": sel["puntaje_2017_2022"]}
    return salida


def etapa_d2(ctx: Contexto) -> Dict:
    cand = ctx.corrida()["candidatas"]["candidatas"]
    tabla = {}
    for n, c in cand.items():
        com = {int(a): v for a, v in c["comunal"].items()}
        tabla[n] = {"error_2017": com[2017]["error_medio_pts"], "error_2022": com[2022]["error_medio_pts"],
                    "error_2024": com[2024]["error_medio_pts"],
                    "error_medio_2017_2022": float(np.mean([com[2017]["error_medio_pts"], com[2022]["error_medio_pts"]])),
                    "correlacion_media_2017_2022": float(np.mean([com[2017]["correlacion"], com[2022]["correlacion"]])),
                    "auc_global": c.get("auc_global")}
    d1 = ctx.resultados.get("D1", {}).get("cv", {}).get("lr_indicadoras")
    if d1:
        com = {int(a): v for a, v in d1["comunal"].items()}
        tabla["lr_indicadoras"] = {"error_2017": com[2017]["error_medio_pts"], "error_2022": com[2022]["error_medio_pts"],
                                   "error_2024": com[2024]["error_medio_pts"],
                                   "error_medio_2017_2022": float(np.mean([com[2017]["error_medio_pts"], com[2022]["error_medio_pts"]])),
                                   "correlacion_media_2017_2022": float(np.mean([com[2017]["correlacion"], com[2022]["correlacion"]])),
                                   "auc_global": d1["auc_global"]}
    # Escenario: la Regresión Logística como candidata más (no lo es en la regla fijada).
    con_lr = {n: {**c, "familia": "rf"} for n, c in cand.items() if c.get("familia") in ("rf", "lr")}
    escenarios = {}
    for ddof in (0, 1):
        sel = cu.elegir_configuracion(_con_desviacion(con_lr, ddof))
        escenarios[f"con_rl_ddof{ddof}"] = {"tolerancia": sel["tolerancia_auc"], "equivalentes": sel["equivalentes"],
                                            "elegida": sel["elegida"]}
    mejor = max(c["auc_global"] for c in cand.values() if c.get("familia") == "rf")
    return {"metodo": "Error medio comunal (puntos porcentuales, ponderado por personas) de la probabilidad calibrada "
                      "fuera de muestra, desde reports/corrida_unificada.json (etapa candidatas); promedio simple de 2017 y 2022.",
            "tabla": tabla, "limite_banda_ddof0": mejor - ctx.corrida()["candidatas"]["seleccion"]["tolerancia_auc"],
            "escenarios_rl_candidata": escenarios}


# --- D13 y D14: lectura del código ----------------------------------------------------------------------

def etapa_d13(ctx: Contexto) -> Dict:
    d = ctx.datos
    y = d.y.to_numpy(dtype=float)
    ref = tasa_comunal_fuera_de_fold(d.meta, d.y, d.fold)
    comuna, anio = d.meta["comuna"].to_numpy(), d.meta["anio"].to_numpy()
    en_muestra = pd.Series(y).groupby(comuna).transform("mean").to_numpy()
    por_anio = pd.Series(y).groupby([comuna, anio]).transform("mean").to_numpy()
    return {
        "codigo": "src/evaluacion_robusta.py::tasa_comunal_fuera_de_fold, llamada en src/corrida_unificada.py "
                  "(etapa_candidatas para la Tabla 3.8 y etapa_ablacion para la Tabla 4.6) con las mismas 5 particiones por hogar.",
        "calculo": "Para cada partición k, la tasa de hacinamiento de cada comuna se calcula con las personas de las otras "
                   "4 particiones, juntando 2017, 2022 y 2024, y se asigna a todas las personas de la partición k (si la "
                   "comuna no tuviera personas fuera de k, se usa la tasa global de esas 4 particiones). Es fuera de "
                   "partición: ningún hogar contribuye a su propia predicción. El AUC-ROC (0,627) es el de esa "
                   "puntuación por persona. Para el ajuste comunal se promedia por comuna y año y se compara con la "
                   "tasa observada del año (metricas_comunales). No se calibra: ya es una tasa.",
        "verificacion": {
            "fuera_de_particion": {"auc": float(roc_auc_score(y, ref)), "comunal": metricas_comunales(d.meta, y, ref)},
            "en_muestra_tres_anios_juntos": {"auc": float(roc_auc_score(y, en_muestra)),
                                             "comunal": metricas_comunales(d.meta, y, en_muestra)},
            "en_muestra_por_anio": {"auc": float(roc_auc_score(y, por_anio)), "comunal": metricas_comunales(d.meta, y, por_anio)},
        },
        "lectura": "Si la tasa se calculara con las mismas personas y por año, la correlación sería 1 y el error 0. "
                   "La versión usada no llega a eso por dos razones: es fuera de partición y junta los tres años, "
                   "así que en cada año arrastra la diferencia de nivel entre rondas.",
    }


def etapa_d14(ctx: Contexto) -> Dict:
    c = ctx.corrida()
    replicas = {
        "Tabla 3.8 / candidatas (diferencias de AUC)": c["candidatas"]["bootstrap_auc"]["n_rep"],
        "Tabla 4.1 / final (IC de AUC y PP, RF frente a RL)": c["final"]["bootstrap"]["n_rep"],
        "Tabla 4.2 / temporal 2024": c["temporal"]["bootstrap"]["n_rep"],
        "Tabla 4.3 / captura y concentración (captura_con_ic)": 500,
        "Tabla 4.4 / modelo por hogar": c["hogar"]["bootstrap_persona"]["n_rep"],
        "Tabla 4.5 / sensibilidad ponderada": c["final"]["ponderado"]["auc_ap_ponderados"]["n_rep"],
        "Tabla 4.6 / ablación (validación cruzada y 2024)": c["ablacion"]["bootstrap"]["n_rep"],
    }
    # Equivalencia aproximada del umbral crudo en la escala calibrada (predicciones fuera de muestra guardadas).
    equivalencia = None
    if Path(RUTA_PREDICCIONES_OOF).exists():
        pred = pd.read_csv(RUTA_PREDICCIONES_OOF, usecols=["proba_modelo", "proba_ajustada"])
        u = c["final"]["rf"]["resumen_umbral_validacion"]["umbral"]["media"]
        cerca = pred[(pred["proba_modelo"] - u).abs() <= 0.005]
        equivalencia = {"umbral_crudo_medio": u, "personas_a_0_005": int(len(cerca)),
                        "calibrada_mediana": float(cerca["proba_ajustada"].median()),
                        "calibrada_min": float(cerca["proba_ajustada"].min()),
                        "calibrada_max": float(cerca["proba_ajustada"].max()),
                        "personas_sobre_umbral_pct": float((pred["proba_modelo"] >= u).mean() * 100)}
    return {
        "correlacion_comunal": "Pearson sin ponderar entre comunas (pandas Series.corr, método por defecto): cada una de "
                               "las 52 comunas pesa lo mismo. Se correlaciona, por año, la tasa observada de la comuna "
                               "con la media de la probabilidad calibrada (isotónica cruzada) de sus personas "
                               "(src/evaluacion_robusta.py::metricas_comunales).",
        "error_medio": "Media de |tasa observada - riesgo predicho| de las comunas del año, ponderada por el número de "
                       "personas encuestadas de cada comuna en ese año (np.average con weights = n), por 100 (puntos "
                       "porcentuales).",
        "temporal_2024": "En la etapa temporal, comunal_2024 (0,69 y 2,9 puntos de la sección 4.11.2) usa la misma "
                         "función con una isotónica ajustada en el 15 % de hogares de 2017 y 2022 reservado; "
                         "correlacion_comunal_2024_rf (0,628) usa la probabilidad cruda, sin calibrar.",
        "replicas_bootstrap": replicas,
        "replicas_nota": "N_BOOT = 1000 en src/corrida_unificada.py para todos los bootstrap_por_hogar; captura_con_ic "
                         "(Tabla 4.3) y sensibilidad_ponderada (Tabla 4.5) usan n_rep=500 fijo en etapa_final.",
        "umbral_f1": "Sobre la probabilidad cruda: metricas_umbral_validacion entrena con el 85 % de los hogares de "
                     "entrenamiento de cada partición, aplica umbral_por_f1 a predict_proba del modelo sin calibrar en "
                     "el 15 % reservado y usa ese umbral en la partición de prueba (lo mismo en la etapa temporal). La "
                     "calibración isotónica solo se usa para el riesgo comunal, la calibración y el tablero.",
        "equivalencia_umbral": equivalencia,
    }


# --- G11: verificación de materiales ---------------------------------------------------------------------

def etapa_g11(ctx: Contexto) -> Dict:
    from src.censo_variables import verificar_materiales
    t = verificar_materiales()
    salida = {"tabla": t.to_dict("records")}
    for col in ("MAT_TECHO", "MAT_PAREDES"):
        s = t[t["columna"] == col].set_index("categoria")["correlacion_con_v2"]
        salida[col] = {"min": float(s.min()), "max": float(s.max()),
                       "min_1_a_5": float(s.loc[[k for k in range(1, 6) if k in s.index]].min()),
                       "max_1_a_5": float(s.loc[[k for k in range(1, 6) if k in s.index]].max()),
                       "categorias_sobre_0_85": [int(k) for k in s.index if s[k] > 0.85]}
    return salida


# --- D10: zona baja de C para la Regresión Logística actual ------------------------------------------------

def etapa_d10(ctx: Contexto) -> Dict:
    d = ctx.datos
    por_c, probas = {}, {}
    for C in GRILLA_C_D10:
        res = ctx.oof(f"lr_C{C}", cu.fabrica_lr(C))
        probas[C] = res["proba"]
        por_c[str(C)] = {"C": C, "auc_global": float(roc_auc_score(d.y, res["proba"])),
                         "ap_global": float(average_precision_score(d.y, res["proba"])),
                         "auc_por_fold": [f["auc"] for f in res["por_fold"]],
                         "resumen": resumen_folds(res["por_fold"], ["auc", "ap"])}
    mejor = max(GRILLA_C_D10, key=lambda C: por_c[str(C)]["auc_global"])
    pares = [(str(C), "0.01") for C in GRILLA_C_D10 if C != 0.01]
    boot = bootstrap_por_hogar(d.y.to_numpy(), {str(C): p for C, p in probas.items()}, d.grupos, n_rep=ctx.n_boot,
                               pares=pares, metricas=("auc",))
    X_tr, _, _, y_tr, _, _, g_tr = ctx.particion_busqueda()
    busqueda = ctx.memo("busqueda_c_lr_codigos", lambda: _auc_por_c(cu.fabrica_lr, GRILLA_C, X_tr, y_tr, g_tr))
    zona_baja = [por_c[str(C)]["auc_global"] for C in GRILLA_C_D10 if C <= 0.03]
    return {"metodo": "Regresión Logística actual (códigos, StandardScaler, pesos de clase) con las mismas 5 particiones "
                      "por hogar de la corrida unificada, para cada C; AUC global fuera de muestra y media ± DE (ddof = 0). "
                      "Además se repite la búsqueda de src.tuning (70 % de entrenamiento, 5 particiones por hogar) con la "
                      "grilla del proyecto más 0,001 y 0,003.",
            "cv_completa": por_c, "mejor_C_cv_completa": mejor,
            "rango_auc_C_hasta_0_03": float(max(zona_baja) - min(zona_baja)),
            "desv_entre_folds_C_0_01": por_c["0.01"]["resumen"]["auc"]["desv"],
            "bootstrap_vs_C_0_01": boot["diferencias"], "busqueda_particion_tuning": busqueda}


# --- D1: Regresión Logística con indicadoras ----------------------------------------------------------------

def etapa_d1(ctx: Contexto) -> Dict:
    d = ctx.datos
    y = d.y.to_numpy()
    X_tr, _, _, y_tr, _, _, g_tr = ctx.particion_busqueda()
    busqueda = ctx.memo("busqueda_c_lr_indicadoras",
                        lambda: _auc_por_c(lambda C: fabrica_lr_indicadoras(C), GRILLA_C, X_tr, y_tr, g_tr))
    C = busqueda["C_elegido"]
    valores_c = [C] + ([LR_C] if C != LR_C else [])
    salida = {"nominales": NOMINALES,
              "justificacion_nominales": "ten_viv (4 categorías de tenencia), v1 (10 tipos de vivienda), v2 (material de "
                                         "muros; incluye el código 9 'no sabe', que no es un nivel) y r1a (3 categorías de "
                                         "nacionalidad) no tienen orden ni distancia entre códigos. allega_int, allega_ext "
                                         "y esc_no_aplica son 0/1 (la indicadora es la propia variable), quintil_ingreso "
                                         "es ordinal con pasos iguales, edad y esc son cuantitativas y las 58 del Censo "
                                         "son proporciones o estadísticos.",
              "pipeline": "ColumnTransformer(OneHotEncoder(handle_unknown='ignore') para las nominales, resto sin cambio) "
                          "-> StandardScaler -> LogisticRegression(C, class_weight='balanced', max_iter=1000), "
                          "ajustado dentro de cada partición de entrenamiento.",
              "busqueda_C": busqueda, "C_usado": C}
    # Validación cruzada completa (Tablas 4.1 y 3.8).
    p_rf, p_lr = ctx.rf(), ctx.lr()
    cv, probas = {}, {"rf": p_rf, "lr": p_lr}
    for c_val in valores_c:
        clave = "lr_indicadoras" if c_val == C else f"lr_indicadoras_C{c_val}"
        fab = fabrica_lr_indicadoras(c_val)
        res = ctx.oof(f"lr_ind_C{c_val}", fab)
        probas[clave] = res["proba"]
        resumen = _resumen_oof(res, d)
        umb = ctx.memo(f"umbral_lr_ind_C{c_val}", lambda f=fab: cu.metricas_umbral_validacion(f, d, nombre="LR indicadoras"))
        resumen["umbral_validacion_por_fold"] = umb
        resumen["resumen_umbral_validacion"] = resumen_folds(umb, ["umbral", "f1", "precision", "recall"])
        cv[clave] = {"C": c_val, **resumen}
    cv["rf"] = {"auc_global": float(roc_auc_score(y, p_rf)), "ap_global": float(average_precision_score(y, p_rf))}
    cv["lr"] = {"auc_global": float(roc_auc_score(y, p_lr)), "ap_global": float(average_precision_score(y, p_lr))}
    pares = [("rf", "lr_indicadoras"), ("lr_indicadoras", "lr"), ("rf", "lr")]
    pares += [(k, "lr_indicadoras") for k in probas if k.startswith("lr_indicadoras_C")]
    salida["cv"] = cv
    salida["bootstrap"] = ctx.memo(f"boot_d1_C{C}", lambda: bootstrap_por_hogar(y, probas, d.grupos, n_rep=ctx.n_boot, pares=pares))
    salida["delong_rf_vs_lr_indicadoras"] = delong(y, p_rf, probas["lr_indicadoras"])
    salida["captura_lr_indicadoras"] = captura_con_ic(y, probas["lr_indicadoras"], d.grupos, n_rep=500)
    salida["por_c_cv_completa"] = {}
    for c_val in GRILLA_C:
        res = ctx.oof(f"lr_ind_C{c_val}", fabrica_lr_indicadoras(c_val))
        salida["por_c_cv_completa"][str(c_val)] = {"auc_global": float(roc_auc_score(y, res["proba"])),
                                                   "resumen_auc": resumen_folds(res["por_fold"], ["auc"])["auc"]}
    # Ablación (Tabla 4.6): solo CASEN y sin las 21.
    variantes = cu.variantes_variables(d)
    abl, p_abl = {}, {"lr_ind_casen_censo": probas["lr_indicadoras"]}
    for v in ("solo_casen", "casen_censo_sin21"):
        res = ctx.oof(f"lr_ind_C{C}_{v}", fabrica_lr_indicadoras(C, variantes[v]), variantes[v])
        p_abl[f"lr_ind_{v}"] = res["proba"]
        abl[v] = _resumen_oof(res, d)
    abl["bootstrap"] = bootstrap_por_hogar(y, p_abl, d.grupos, n_rep=ctx.n_boot, metricas=("auc",),
                                           pares=[("lr_ind_casen_censo", "lr_ind_solo_casen"),
                                                  ("lr_ind_casen_censo", "lr_ind_casen_censo_sin21")])
    salida["ablacion"] = abl
    # Temporal (Tabla 4.2): entrenar con 2017 y 2022, predecir 2024.
    anio = d.meta["anio"].to_numpy()
    prueba = np.flatnonzero(anio == 2024)
    yt, gt = d.y.iloc[prueba].to_numpy(), d.grupos.iloc[prueba]
    t_ind = ctx.memo(f"temporal_lr_ind_C{C}", lambda: temporal_un_modelo(fabrica_lr_indicadoras(C), d))
    t_rf = ctx.memo("temporal_rf_final", lambda: temporal_un_modelo(cu.fabrica_rf(n_jobs=ctx.n_jobs), d, completo=False))
    t_lr = ctx.memo("temporal_lr_final", lambda: temporal_un_modelo(cu.fabrica_lr(), d, completo=False))
    t_solo = ctx.memo(f"temporal_lr_ind_C{C}_solo_casen",
                      lambda: temporal_un_modelo(fabrica_lr_indicadoras(C, variantes["solo_casen"]), d, variantes["solo_casen"], completo=False))
    p24 = {"rf": t_rf["proba"], "lr": t_lr["proba"], "lr_indicadoras": t_ind["proba"], "lr_ind_solo_casen": t_solo["proba"]}
    salida["temporal"] = {
        "lr_indicadoras": _sin_proba(t_ind),
        "rf_completo": t_rf["completo"], "lr_completo": t_lr["completo"], "lr_ind_solo_casen_completo": t_solo["completo"],
        "bootstrap": bootstrap_por_hogar(yt, p24, gt, n_rep=ctx.n_boot,
                                         pares=[("rf", "lr_indicadoras"), ("lr_indicadoras", "lr"), ("rf", "lr"),
                                                ("lr_indicadoras", "lr_ind_solo_casen")]),
    }
    # Razones de chances (modelo de interpretación, sin penalizar).
    X = d.X
    salida["razones_de_chances"] = {
        "metodo": "Regresión logística sin penalización ni pesos de clase, ajustada una vez con las 121.523 personas: "
                  "las 10 variables de CASEN (nominales como indicadoras, referencia = categoría más frecuente; "
                  "categorías con menos de 100 personas agrupadas) y efectos fijos de las 52 comunas en lugar del Censo "
                  "(las 58 proporciones del Censo son colineales entre sí). IC 95 % de Wald con errores robustos por "
                  "conglomerado (hogar). Es un modelo de interpretación, no el de la Tabla 4.1.",
        "con_comuna": razones_de_chances(X, d.y, d.grupos, d.meta["comuna"]),
        "solo_casen": razones_de_chances(X, d.y, d.grupos, None),
    }
    return salida


# --- E5: captura pareada -------------------------------------------------------------------------------------

def etapa_e5(ctx: Contexto) -> Dict:
    d = ctx.datos
    y = d.y.to_numpy()
    p_rf, p_lr = ctx.rf(), ctx.lr()
    verif = {"archivo": str(RUTA_PREDICCIONES_OOF.name), "existe": Path(RUTA_PREDICCIONES_OOF).exists()}
    if verif["existe"]:
        pred = pd.read_csv(RUTA_PREDICCIONES_OOF)
        mismas_filas = (len(pred) == len(y) and (pred["observado"].to_numpy() == y).all()
                        and (pred["comuna"].to_numpy() == d.meta["comuna"].to_numpy()).all()
                        and (pred["anio"].to_numpy() == d.meta["anio"].to_numpy()).all())
        verif.update({"mismas_filas_y_orden": bool(mismas_filas),
                      "max_dif_abs_proba_rf": float(np.abs(pred["proba_modelo"].to_numpy() - p_rf).max()) if mismas_filas else None,
                      "auc_archivo": float(roc_auc_score(pred["observado"], pred["proba_modelo"])),
                      "auc_corrida_unificada": ctx.corrida()["final"]["rf"]["auc_global"]})
    probas = {"rf": p_rf, "lr": p_lr}
    pares = [("rf", "lr")]
    C = ctx.resultados.get("D1", {}).get("C_usado")
    if C is not None and (f"oof_lr_ind_C{C}" in ctx._memo
                          or (ctx.cache.dir and (ctx.cache.dir / f"oof_lr_ind_C{C}.joblib").exists())):
        probas["lr_indicadoras"] = ctx.oof(f"lr_ind_C{C}", fabrica_lr_indicadoras(C))["proba"]
        pares.append(("rf", "lr_indicadoras"))
    return {"metodo": "Predicciones fuera de muestra de las 5 particiones por hogar (RF final y RL actual, recalculadas "
                      "y comparadas con data/output/predicciones_oof.csv). Captura = proporción de los casos que quedan "
                      "en el 10, 20 y 30 % de personas de mayor riesgo; diferencia RF - RL con las mismas réplicas de "
                      "hogares (bootstrap pareado, percentiles 2,5 y 97,5).",
            "verificacion_predicciones": verif,
            "captura": diferencia_captura_pareada(y, probas, d.grupos, pares, n_rep=ctx.n_boot)}


# --- E7: AUC univariado ------------------------------------------------------------------------------------

def etapa_e7(ctx: Contexto) -> Dict:
    d = ctx.datos
    y = d.y.to_numpy()
    filas = {}
    for v in list(d.X.columns):
        fab = fabrica_lr_indicadoras(LR_C, [v]) if v in NOMINALES else cu.fabrica_lr()
        res = ctx.oof(f"uni_{v}", fab, [v])
        directo = float(roc_auc_score(y, d.X[v]))
        filas[v] = {"fuente": "CASEN" if v in d.casen else "Censo", "nominal": v in NOMINALES,
                    "auc_oof": float(roc_auc_score(y, res["proba"])),
                    "resumen_auc": resumen_folds(res["por_fold"], ["auc"])["auc"],
                    "auc_directo_sin_modelo": None if v in NOMINALES else max(directo, 1 - directo)}
    censo = sorted((v for v in filas if filas[v]["fuente"] == "Censo"), key=lambda v: -filas[v]["auc_oof"])
    return {"metodo": "Regresión Logística de una sola variable (Pipeline del proyecto, C = 0,01, pesos de clase; "
                      "indicadoras si la variable es nominal) con las mismas 5 particiones por hogar; AUC-ROC global "
                      "de las predicciones fuera de muestra. auc_directo_sin_modelo = max(AUC, 1 - AUC) de la variable cruda.",
            "variables": filas, "censo_ordenadas": censo,
            "auc_modelo_rf": ctx.corrida()["final"]["rf"]["auc_global"]}


# --- E8: el Censo reemplazado por la comuna ------------------------------------------------------------------

def _oof_tasa_comunal(fabrica: Callable, d: cu.Datos, base: List[str]) -> Dict:
    comuna, y, g = d.meta["comuna"].to_numpy(), d.y.to_numpy(), d.grupos.to_numpy()
    proba, por_fold = np.zeros(len(y)), []
    for k, (tr, te) in enumerate(d.folds, start=1):
        t0 = time.time()
        enc_tr, enc_te = tasa_comunal_codificada(comuna, y, g, tr, te)
        Xtr = d.X.iloc[tr][base].assign(tasa_comunal=enc_tr)
        Xte = d.X.iloc[te][base].assign(tasa_comunal=enc_te)
        proba[te] = fabrica().fit(Xtr, d.y.iloc[tr]).predict_proba(Xte)[:, 1]
        m = cu._metricas_basicas(d.y.iloc[te], proba[te])
        por_fold.append({"fold": k, "n": int(len(te)), "positivos": int(d.y.iloc[te].sum()), **m})
        print(f"[OK] tasa comunal fold {k}: AUC {m['auc']:.4f} ({time.time() - t0:.0f} s)", flush=True)
    return {"proba": proba, "por_fold": por_fold}


def etapa_e8(ctx: Contexto) -> Dict:
    d = ctx.datos
    y = d.y.to_numpy()
    fab = cu.fabrica_rf(n_jobs=ctx.n_jobs)
    dummies = pd.get_dummies(d.meta["comuna"], prefix="comuna", dtype=int)
    X_comuna = pd.concat([d.X[d.casen], dummies], axis=1)
    d_comuna = cu.Datos(X_comuna, d.y, d.meta, d.grupos, d.fold, d.folds)
    res_dum = ctx.memo("oof_rf_casen_comuna_indicadoras", lambda: cu.oof(fab, d_comuna, nombre="RF CASEN + comuna"))
    res_tasa = ctx.memo("oof_rf_casen_tasa_comunal", lambda: _oof_tasa_comunal(fab, d, d.casen))
    res_solo = ctx.oof("rf_solo_casen", fab, d.casen)
    probas = {"casen_censo": ctx.rf(), "solo_casen": res_solo["proba"], "casen_comuna_indicadoras": res_dum["proba"],
              "casen_tasa_comunal": res_tasa["proba"]}
    salida = {"metodo": "RF final (mismos hiperparámetros y particiones). Variantes: las 10 de CASEN con 52 indicadoras de "
                        "comuna en lugar de las 58 del Censo; y las 10 de CASEN con la tasa observada de la comuna "
                        "calculada fuera de partición (en la prueba, la tasa del entrenamiento; en el entrenamiento, la "
                        "de las otras 4 subparticiones internas por hogar, para no usar la propia etiqueta).",
              "variables": {"casen_comuna_indicadoras": int(X_comuna.shape[1]), "casen_tasa_comunal": len(d.casen) + 1}}
    for n, res in (("casen_comuna_indicadoras", res_dum), ("casen_tasa_comunal", res_tasa), ("solo_casen", res_solo)):
        salida[n] = _resumen_oof(res, d)
    salida["casen_censo"] = {"auc_global": float(roc_auc_score(y, probas["casen_censo"])),
                             "comunal": metricas_comunales(d.meta, d.y, cu.calibrar_cruzado(probas["casen_censo"], d.y, d.fold))}
    salida["bootstrap"] = bootstrap_por_hogar(
        y, probas, d.grupos, n_rep=ctx.n_boot, metricas=("auc", "ap"),
        pares=[("casen_comuna_indicadoras", "casen_censo"), ("casen_tasa_comunal", "casen_censo"),
               ("casen_comuna_indicadoras", "solo_casen"), ("casen_tasa_comunal", "solo_casen"),
               ("casen_censo", "solo_casen")])
    return salida


# --- E1: bosque sin límite con partición por hogar ------------------------------------------------------------

def etapa_e1(ctx: Contexto) -> Dict:
    from src.features import _construir_dataframe_unido, _separar_X_y
    X_tr, X_val, X_te, y_tr, y_val, y_te, _ = ctx.particion_busqueda()
    params = cu.RF_SIN_AGRUPAR
    t0 = time.time()
    memoriza = cu.fabrica_rf(params, n_jobs=ctx.n_jobs)().fit(X_tr, y_tr)
    ev_hogar = cu.evaluar(memoriza, X_val, y_val, X_te, y_te)
    auc_hogar = float(roc_auc_score(y_te, memoriza.predict_proba(X_te)[:, 1]))
    del memoriza
    print(f"[OK] E1 sin límite, partición por hogar: AUC {auc_hogar:.4f} ({time.time() - t0:.0f} s)", flush=True)
    final = cu.fabrica_rf(n_jobs=ctx.n_jobs)().fit(X_tr, y_tr)
    auc_final_hogar = float(roc_auc_score(y_te, final.predict_proba(X_te)[:, 1]))
    del final
    # Partición por persona de cu.etapa_sin_agrupar (verifica 0,888).
    df = _construir_dataframe_unido()
    X, y = _separar_X_y(df)
    Xp_tr, Xp_tmp, yp_tr, yp_tmp = train_test_split(X, y, test_size=0.30, stratify=y, random_state=RANDOM_STATE)
    Xp_val, Xp_te, yp_val, yp_te = train_test_split(Xp_tmp, yp_tmp, test_size=0.5, stratify=yp_tmp, random_state=RANDOM_STATE)
    memoriza = cu.fabrica_rf(params, n_jobs=ctx.n_jobs)().fit(Xp_tr, yp_tr)
    ev_persona = cu.evaluar(memoriza, Xp_val, yp_val, Xp_te, yp_te)
    auc_persona = float(roc_auc_score(yp_te, memoriza.predict_proba(Xp_te)[:, 1]))
    del memoriza
    print(f"[OK] E1 sin límite, partición por persona: AUC {auc_persona:.4f}", flush=True)
    # Validación cruzada de 5 particiones por hogar (todas las personas).
    res_cv = ctx.oof("rf_sin_limite", cu.fabrica_rf(params, n_jobs=ctx.n_jobs))
    d = ctx.datos
    # ¿Evaluó la búsqueda agrupada (Tabla 3.7) alguna configuración sin límite de profundidad?
    t = json.loads(Path(RUTA_TUNING_POR_HOGAR).read_text(encoding="utf-8"))
    sin_limite = {esq: [c for c in t[esq]["modelos"]["random_forest"]["candidatas"] if c["hiperparametros"].get("max_depth") is None]
                  for esq in ("aleatorio", "temporal")}
    sa = json.loads(Path(RUTA_TUNING_SIN_AGRUPAR).read_text(encoding="utf-8"))
    return {
        "metodo": "RF de la búsqueda sin agrupar (cu.RF_SIN_AGRUPAR: 300 árboles, sin límite de profundidad, hoja 1, "
                  "división 10, max_features 'sqrt', pesos de clase), entrenado y evaluado como las otras filas de la "
                  "Tabla 4.7: partición aleatoria por hogar 70/15/15 de src.features.construir_matriz_ml (la de "
                  "src.tuning) y AUC-ROC en el 15 % de prueba con src.tuning.evaluar. Se verifica la partición con el "
                  "RF final (0,7876 en tuning_resultados.json) y se recalcula la partición por persona de la etapa "
                  "sin_agrupar (0,8877).",
        "hiperparametros": params,
        "auc_persona": auc_persona, "auc_hogar": auc_hogar,
        "evaluar_hogar": ev_hogar, "evaluar_persona": ev_persona,
        "control_rf_final_misma_particion_hogar": {"auc": auc_final_hogar,
                                                   "tuning_resultados": t["aleatorio"]["modelos"]["random_forest"]["evaluacion"]["auc_roc"]},
        "control_auc_persona_archivo": sa["aleatorio"]["recalculado_fase6"]["rf_sin_agrupar"]["auc_roc"],
        "caida": auc_persona - auc_hogar,
        "cv_hogar_5_particiones": {"auc_global": float(roc_auc_score(d.y, res_cv["proba"])),
                                   "resumen": resumen_folds(res_cv["por_fold"], ["auc", "ap"])},
        "busqueda_agrupada_sin_limite": sin_limite,
    }


# --- D16: agrupación por vivienda -------------------------------------------------------------------------------

def _leer_crudo(anio: int, columnas: Sequence[str]) -> pd.DataFrame:
    ruta = Path(DIR_CASEN_CRUDOS) / str(anio) / f"casen_{anio}.csv"
    cabecera = pd.read_csv(ruta, nrows=0).columns
    usar = [c for c in cabecera if c in set(columnas)]
    t0 = time.time()
    df = pd.read_csv(ruta, usecols=usar, low_memory=False)
    print(f"[OK] CASEN {anio} crudo: {df.shape} ({time.time() - t0:.0f} s)", flush=True)
    return df


def _columnas_crudas() -> List[str]:
    from src.data_cleaning import COLUMNAS_UTILES, ESQUEMA_ESTANDAR
    return list(dict.fromkeys(list(COLUMNAS_UTILES) + list(ESQUEMA_ESTANDAR) + ["id_vivienda"]))


def _crudo(ctx: Contexto, anio: int) -> pd.DataFrame:
    return ctx.memo(f"crudo_{anio}", lambda: _leer_crudo(anio, _columnas_crudas()), disco=False)


def etapa_d16(ctx: Contexto) -> Dict:
    d = ctx.datos
    mapas, resumen_cruce = {}, {}
    for anio in cu.ANIOS:
        cr = _crudo(ctx, anio)
        if "id_vivienda" not in cr.columns:
            return {"existe_id_vivienda": False, "nota": f"CASEN {anio} crudo no trae id_vivienda"}
        hv = cr[["folio", "id_vivienda"]].dropna().astype("float64").astype("int64").drop_duplicates()
        resumen_cruce[anio] = {"folios": int(hv["folio"].nunique()), "viviendas_por_folio_max": int(hv.groupby("folio")["id_vivienda"].nunique().max())}
        mapas.update({f"{anio}-{f}": f"{anio}-{v}" for f, v in zip(hv["folio"], hv["id_vivienda"])})
    viv = d.grupos.map(mapas)
    sin_mapa = int(viv.isna().sum())
    if sin_mapa:
        return {"existe_id_vivienda": True, "nota": f"{sin_mapa} personas sin id_vivienda al cruzar por folio"}
    hogares = pd.DataFrame({"grupo": d.grupos, "viv": viv, "fold": d.fold}).drop_duplicates("grupo")
    hog_por_viv = hogares.groupby("viv")["grupo"].nunique()
    compartidas = hog_por_viv[hog_por_viv > 1].index
    repartidas = hogares[hogares["viv"].isin(compartidas)].groupby("viv")["fold"].nunique()
    personas_compartidas = int(viv.isin(compartidas).sum())
    cv = StratifiedGroupKFold(n_splits=cu.N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    folds_v = list(cv.split(d.X, d.y, groups=viv))
    fold_v = np.zeros(len(d.y), dtype=int)
    for k, (_, te) in enumerate(folds_v, start=1):
        fold_v[te] = k
    d_viv = cu.Datos(d.X, d.y, d.meta, viv, fold_v, folds_v)
    res = ctx.memo("oof_rf_final_por_vivienda", lambda: cu.oof(cu.fabrica_rf(n_jobs=ctx.n_jobs), d_viv, nombre="RF por vivienda"))
    y = d.y.to_numpy()
    boot = bootstrap_por_hogar(y, {"vivienda": res["proba"], "hogar": ctx.rf()}, viv, n_rep=ctx.n_boot,
                               pares=[("vivienda", "hogar")], metricas=("auc",))
    return {"existe_id_vivienda": True,
            "metodo": "id_vivienda de los CSV crudos de CASEN, cruzado por año y folio con la matriz final. RF final con "
                      "StratifiedGroupKFold (5, semilla 42) agrupado por año-id_vivienda; bootstrap por vivienda.",
            "cruce": resumen_cruce,
            "viviendas": int(hog_por_viv.shape[0]), "hogares": int(hogares.shape[0]),
            "viviendas_con_mas_de_un_hogar": int(len(compartidas)),
            "hogares_en_viviendas_compartidas": int(hogares["viv"].isin(compartidas).sum()),
            "personas_en_viviendas_compartidas": personas_compartidas,
            "viviendas_compartidas_repartidas_entre_particiones_por_hogar": int((repartidas > 1).sum()),
            "auc_global_vivienda": float(roc_auc_score(y, res["proba"])),
            "resumen_vivienda": resumen_folds(res["por_fold"], ["auc", "ap"]),
            "auc_global_hogar": float(roc_auc_score(y, ctx.rf())),
            "bootstrap": boot}


# --- D5: datos faltantes antes de imputar --------------------------------------------------------------------

def faltantes_antes_de_imputar(df: pd.DataFrame, anio: int) -> Dict:
    """Aplica los pasos de ``data_cleaning.procesar_casen`` previos a la imputación y cuenta los faltantes."""
    from src import data_cleaning as dc
    df = df.drop(columns=[c for c in ("id_vivienda",) if c in df.columns])
    n_carga = len(df)
    df = dc.aplicar_schema_evolution(df, anio)
    df = dc.seleccionar_features(df)
    df = dc.limpiar_tipos_datos(df)
    df = dc.normalizar_categorias(df)
    df = dc.validar_rangos(df)
    sin_objetivo_nacional = int(df["hh_d_hacina"].isna().sum())
    sin_objetivo_rm = int((df["hh_d_hacina"].isna() & (df["region"] == dc.REGION_METROPOLITANA)).sum())
    df = dc.excluir_objetivo_faltante(df)
    menores = (df["edad"] < dc.EDAD_MINIMA_ESCOLARIDAD).fillna(False).astype(bool)
    variables = dc.CASEN_VARS_CATEGORICAS + dc.CASEN_VARS_CONTINUAS
    rm = (df["region"] == dc.REGION_METROPOLITANA).fillna(False).astype(bool)
    salida = {"registros_carga": n_carga, "sin_objetivo_excluidos": {"nacional": sin_objetivo_nacional, "rm": sin_objetivo_rm},
              "personas": {"nacional": int(len(df)), "rm": int(rm.sum())}, "variables": {}}
    for v in variables:
        fila = {}
        for ambito, mascara in (("nacional", np.ones(len(df), bool)), ("rm", rm.to_numpy())):
            s = df.loc[mascara, v]
            fila[ambito] = {"faltantes": int(s.isna().sum()), "pct": float(s.isna().mean() * 100)}
        if v == "esc":
            for ambito, mascara in (("nacional", np.ones(len(df), bool)), ("rm", rm.to_numpy())):
                adultos = mascara & ~menores.to_numpy()
                s = df.loc[adultos, v]
                fila[ambito]["menores_de_15_sin_dato"] = int(df.loc[mascara & menores.to_numpy(), v].isna().sum())
                fila[ambito]["adultos_sin_dato"] = int(s.isna().sum())
                fila[ambito]["adultos_pct"] = float(s.isna().mean() * 100)
        if v in dc.CASEN_VARS_CATEGORICAS and v != "region":
            s = df.loc[rm, v]
            fila["rm"]["codigos_9_98_99"] = {int(k): int(n) for k, n in s[s.isin([9, 98, 99])].value_counts().items()}
        salida["variables"][v] = fila
    return salida


def etapa_d5(ctx: Contexto) -> Dict:
    por_anio = {anio: faltantes_antes_de_imputar(_crudo(ctx, anio).copy(), anio) for anio in cu.ANIOS}
    return {
        "metodo": "CSV crudos de data/raw/CASEN/<año>/ con los pasos de src.data_cleaning.procesar_casen previos a la "
                  "imputación (renombre, selección de columnas, tipos, rangos: ingreso y allegamiento negativos a NaN, y "
                  "exclusión de personas sin variable objetivo). Porcentaje sobre personas con variable objetivo, en la "
                  "muestra nacional (ámbito de la imputación) y en la Región Metropolitana.",
        "por_anio": por_anio,
        "donde_se_ajusta": {
            "imputacion": "src/data_cleaning.py::procesar_casen, por año y sobre la muestra nacional, antes de filtrar la "
                          "Región Metropolitana y antes de cualquier partición. KNNImputer (k = 5, pesos por distancia) "
                          "para region, ten_viv, r1a, v1 y v2, usando solo esas cinco columnas y ajustado en una muestra "
                          "de hasta 20.000 filas completas (semilla 42); mediana nacional del año para ytotcorh, esc "
                          "(solo 15 años o más: mediana de ese grupo), edad, allega_int y allega_ext. No usa la variable "
                          "objetivo. El quintil de ingreso se calcula después, sobre los hogares de la región en cada año.",
            "codigos_especiales": "En CASEN los códigos 9, 98 y 99 no se convierten en faltantes (detectar_codigos_casen "
                                  "solo informa); quedan como una categoría más (por ejemplo v2 = 9 'no sabe').",
            "estandarizacion": "Dentro del Pipeline de la Regresión Logística (src/models.py::construir_pipeline_lr): el "
                               "StandardScaler se ajusta con cada partición de entrenamiento.",
            "censo": "El microdato de viviendas del Censo 2017 se imputa (KNN para las categóricas, mediana para P04) "
                     "sobre las viviendas de la región antes de agregar por comuna (src/data_cleaning.py::procesar_censo2017).",
        },
    }


# --- Informe en Markdown ----------------------------------------------------------------------------------

def num(x, d: int = 3) -> str:
    """Número con coma decimal y punto de miles (formato de la memoria)."""
    if x is None:
        return "n. d."
    s = f"{x:,.{d}f}"
    return s.replace(",", "§").replace(".", ",").replace("§", ".")


def fc(C) -> str:
    """Valor de C sin ceros sobrantes (0,001; 0,01; 10)."""
    return num(float(C), 3).rstrip("0").rstrip(",")


def ic(r: Dict, d: int = 3) -> str:
    return f"[{num(r['ic_inf'], d)}; {num(r['ic_sup'], d)}]"


def pct(x, d: int = 1) -> str:
    return f"{num(x * 100, d)} %"


def _md_i3(r):
    g = r["global"]
    c = r["comuna_anio_raiz"]
    return [f"- Suma de m² sobre suma de m = **{num(g['suma_m2_sobre_suma_m'], 2)}** (tamaño medio {num(g['tamano_medio'], 2)} "
            f"personas por hogar; {num(g['hogares'], 0)} hogares, {num(g['personas'], 0)} personas). Su raíz es "
            f"**{num(g['raiz'], 2)}**, frente a √2,98 = {num(r['raiz_2_98'], 2)}.",
            "- Por año: " + "; ".join(f"{a}: {num(v['suma_m2_sobre_suma_m'], 2)} (raíz {num(v['raiz'], 2)})" for a, v in r["por_anio"].items()) + ".",
            f"- Por comuna y año ({c['celdas']} celdas del tablero), la raíz va de {num(c['min'], 2)} a {num(c['max'], 2)} "
            f"(mediana {num(c['mediana'], 2)}; percentiles 10 y 90: {num(c['p10'], 2)} y {num(c['p90'], 2)}).",
            f"- Significado: si todos los integrantes comparten la condición, los intervalos de Wilson por persona son "
            f"unas {num(g['raiz'], 1)} veces más estrechos de lo que corresponde (no 1,7). Texto sugerido: \"al menos "
            f"{num(np.floor(g['raiz'] * 10) / 10, 1)} veces\".",
            f"- Cálculo: {r['metodo']}"]


def _md_f3(r):
    f = r["por_anio"]
    return ["- Prevalencia por personas con dos decimales: " + "; ".join(
        f"{a}: {num(v['prevalencia_personas_pct'], 2)} %" for a, v in f.items()) + ".",
            "- Por hogares: " + "; ".join(f"{a}: {num(v['prevalencia_hogares_pct'], 2)} %" for a, v in f.items()) + ".",
            f"- {r['metodo']}"]


def _md_g12(r):
    return [f"- Esquema temporal de la búsqueda sin agrupar: AUC-ROC en validación cruzada por persona "
            f"**{num(r['auc_cv_por_persona']['media'], 4)}** ± {num(r['auc_cv_por_persona']['desv'], 4)} y "
            f"**{num(r['auc_prueba_2024'], 4)}** al predecir 2024 (PP {num(r['ap_prueba_2024'], 4)}). Se confirma 0,937 y 0,741.",
            f"- Configuración: {r['hiperparametros']}, balanceo {r['balanceo']}.",
            f"- Versión de los datos: el archivo tiene {num(r['n_archivo']['train'] + r['n_archivo']['val'], 0)} personas de "
            f"entrenamiento y {num(r['n_archivo']['test'], 0)} de prueba; la corrida final tiene "
            f"{num(r['n_corrida_final']['entrenamiento'], 0)} y {num(r['n_corrida_final']['prueba'], 0)}. Es la versión "
            f"anterior de los datos (misma versión: {'sí' if r['misma_version_de_datos'] else 'no'}).",
            f"- Fecha: {r['fecha']}",
            f"- Aviso: {r['aviso']} En el esquema aleatorio histórico la misma búsqueda dio "
            f"{num(r['esquema_aleatorio_historico']['auc_cv_por_persona']['media'], 4)} en validación cruzada por persona y "
            f"{num(r['esquema_aleatorio_historico']['auc_prueba'], 4)} en prueba por persona.",
            "- Ojo: 0,741 coincide por azar con el AUC-ROC por hogar de la configuración inicial de la Tabla 4.7 "
            "(0,7411); son cifras distintas."]


def _md_d3(r):
    a, b = r["ddof0"], r["ddof1"]
    return [f"- Particiones del RF final: {', '.join(num(x, 4) for x in r['auc_por_fold_rf_final'])}. DE poblacional "
            f"(ddof = 0) **{num(r['desv_ddof0'], 4)}**; DE muestral (ddof = 1) **{num(r['desv_ddof1'], 4)}**.",
            f"- Con ddof = 0 la regla elige **{a['elegida']}** (equivalentes: {', '.join(a['equivalentes'])}). La "
            f"profundidad 12 con hoja 5 queda {num(a['brecha_auc']['d12_h5'], 4)} bajo la mejor y se descarta por "
            f"{num(-a['margen']['d12_h5'], 4)}.",
            f"- Con ddof = 1 la regla elige **{b['elegida']}** (equivalentes: {', '.join(b['equivalentes'])}): la profundidad "
            f"12 con hoja 5 entra con un margen de {num(b['margen']['d12_h5'], 4)} y gana por error comunal 2017-2022 "
            f"({num(b['puntaje_2017_2022']['d12_h5']['error_medio_pts'], 3)} frente a "
            f"{num(b['puntaje_2017_2022']['tuning']['error_medio_pts'], 3)} puntos). La hoja 1 sigue fuera (margen "
            f"{num(b['margen']['d12_h1'], 4)}).",
            "- Cálculo: cu.elegir_configuracion con los datos de la etapa candidatas de reports/corrida_unificada.json, "
            "cambiando solo la desviación de cada candidata por la de sus 5 particiones con ddof = 1."]


def _md_d2(r):
    t = r["tabla"]
    nombres = {"tuning": "RF final (profundidad 6)", "d12_h5": "Profundidad 12, hoja 5", "d12_h1": "Profundidad 12, hoja 1",
               "lr_c0_01": "RL actual (C = 0,01)", "lr_indicadoras": "RL con indicadoras", "tasa_comunal": "Tasa comunal observada"}
    lineas = ["| Configuración | Error 2017 | Error 2022 | Media 2017-2022 | Error 2024 |", "|---|---|---|---|---|"]
    for n, v in t.items():
        lineas.append(f"| {nombres.get(n, n)} | {num(v['error_2017'])} | {num(v['error_2022'])} | "
                      f"**{num(v['error_medio_2017_2022'])}** | {num(v['error_2024'])} |")
    e = r["escenarios_rl_candidata"]
    lineas += ["", f"- La RL (AUC global {num(t['lr_c0_01']['auc_global'], 4)}) queda dentro de la banda de una desviación "
               f"(límite {num(r['limite_banda_ddof0'], 4)}). Si fuera candidata, la regla elegiría **{e['con_rl_ddof0']['elegida']}** "
               f"con ddof = 0 y **{e['con_rl_ddof1']['elegida']}** con ddof = 1.",
               "- Las dos variantes de profundidad 12 no empatan con tres decimales: hoja 5 = "
               f"{num(t['d12_h5']['error_medio_2017_2022'])} y hoja 1 = {num(t['d12_h1']['error_medio_2017_2022'])} puntos.",
               f"- Cálculo: {r['metodo']}"]
    return lineas


def _md_d13(r):
    v = r["verificacion"]
    f = v["fuera_de_particion"]
    return [f"- {r['calculo']}",
            f"- Verificación: AUC-ROC {num(f['auc'], 4)}; correlación / error 2017 {num(f['comunal'][2017]['correlacion'], 2)} / "
            f"{num(f['comunal'][2017]['error_medio_pts'], 2)}, 2022 {num(f['comunal'][2022]['correlacion'], 2)} / "
            f"{num(f['comunal'][2022]['error_medio_pts'], 2)}, 2024 {num(f['comunal'][2024]['correlacion'], 2)} / "
            f"{num(f['comunal'][2024]['error_medio_pts'], 2)} (las cifras de las Tablas 3.8 y 4.6).",
            f"- Contraste: calculada con las mismas personas y por año, la correlación es "
            f"{num(v['en_muestra_por_anio']['comunal'][2017]['correlacion'], 2)} y el error "
            f"{num(v['en_muestra_por_anio']['comunal'][2017]['error_medio_pts'], 2)}; con las mismas personas pero juntando "
            f"los años, error 2017 {num(v['en_muestra_tres_anios_juntos']['comunal'][2017]['error_medio_pts'], 2)} puntos.",
            f"- {r['lectura']}", f"- Código: {r['codigo']}"]


def _md_d14(r):
    lineas = [f"- Correlación del ajuste comunal: {r['correlacion_comunal']}", f"- Error medio: {r['error_medio']}",
              f"- {r['temporal_2024']}", "- Réplicas bootstrap: " + "; ".join(f"{k}: {num(v, 0)}" for k, v in r["replicas_bootstrap"].items()) + ".",
              f"- {r['replicas_nota']}", f"- Umbral de máximo F1: {r['umbral_f1']}"]
    e = r.get("equivalencia_umbral")
    if e:
        lineas.append(f"- El umbral medio del RF ({num(e['umbral_crudo_medio'], 2)} en probabilidad cruda) corresponde a "
                      f"una probabilidad calibrada de alrededor de {pct(e['calibrada_mediana'])} (mediana de las "
                      f"{num(e['personas_a_0_005'], 0)} personas a ±0,005 de ese valor); {num(e['personas_sobre_umbral_pct'], 1)} % "
                      f"de las personas queda sobre el umbral.")
    return lineas


def _md_g11(r):
    a, b = r["MAT_TECHO"], r["MAT_PAREDES"]
    filas = ", ".join(f"{x['columna']} {x['categoria']}: {num(x['correlacion_con_v2'], 2)}" for x in r["tabla"])
    return [f"- MAT_TECHO (P03A, muros) frente a v2 de CASEN: de {num(a['min'], 2)} a {num(a['max'], 2)} en todas sus "
            f"categorías; de {num(a['min_1_a_5'], 2)} a {num(a['max_1_a_5'], 2)} en las categorías 1 a 5; sobre 0,85 en "
            f"las categorías {', '.join(map(str, a['categorias_sobre_0_85']))}.",
            f"- MAT_PAREDES (P03B, techo): de {num(b['min'], 2)} a {num(b['max'], 2)}.",
            f"- Detalle: {filas}.", "- Cálculo: src.censo_variables.verificar_materiales (correlación de Pearson entre "
            "comunas de la proporción censal de la categoría k y la proporción de personas CASEN con v2 = k, 3 años juntos)."]


def _md_d10(r):
    cv = r["cv_completa"]
    b = r["busqueda_particion_tuning"]
    lineas = ["| C | AUC global | AUC por partición (media ± DE) | PP global |", "|---|---|---|---|"]
    for v in cv.values():
        lineas.append(f"| {fc(v['C'])} | {num(v['auc_global'], 4)} | {num(v['resumen']['auc']['media'], 4)} ± "
                      f"{num(v['resumen']['auc']['desv'], 4)} | {num(v['ap_global'], 4)} |")
    dif = r["bootstrap_vs_C_0_01"]
    lineas += ["", f"- Entre C = 0,001 y C = 0,03 el AUC global varía {num(r['rango_auc_C_hasta_0_03'], 4)}, frente a una DE "
               f"entre particiones de {num(r['desv_entre_folds_C_0_01'], 4)}: la zona baja es plana.",
               "- Diferencias pareadas con C = 0,01 (bootstrap por hogar): " + "; ".join(
                   f"C = {fc(k.split(' - ')[0])}: {num(v['auc']['estimado'], 4)} {ic(v['auc'], 4)}" for k, v in dif.items()) + ".",
               f"- Búsqueda de src.tuning con la grilla extendida (70 % de entrenamiento): elige C = {fc(b['C_elegido'])} "
               f"(AUC {num(b['auc_elegido'], 4)}); " + "; ".join(f"{fc(f['C'])}: {num(f['auc_media'], 4)}" for f in b["por_c"]) + ".",
               f"- Cálculo: {r['metodo']}"]
    return lineas


def _md_d1(r):
    cv = r["cv"]
    ind = cv["lr_indicadoras"]
    bo = r["bootstrap"]["diferencias"]
    t = r["temporal"]
    tb = t["bootstrap"]
    au = ind["resumen"]["auc"]
    ap = ind["resumen"]["ap"]
    u = ind["resumen_umbral_validacion"]
    rf_ind = bo["rf - lr_indicadoras"]
    lineas = [
        f"- Nominales con indicadoras: {', '.join(r['nominales'])}. {r['justificacion_nominales']}",
        f"- C elegido con la búsqueda de src.tuning (grilla del proyecto más 0,001 y 0,003): **{fc(r['C_usado'])}** "
        f"(AUC {num(r['busqueda_C']['auc_elegido'], 4)} en la partición de búsqueda).",
        f"- Validación cruzada (Tabla 4.1): AUC por partición {', '.join(num(f['auc'], 4) for f in ind['por_fold'])}; "
        f"media ± DE **{num(au['media'], 3)} ± {num(au['desv'], 3)}**; AUC global **{num(ind['auc_global'], 4)}** "
        f"{ic(r['bootstrap']['modelos']['lr_indicadoras']['auc'])}; PP por partición {num(ap['media'], 3)} ± {num(ap['desv'], 3)}; "
        f"PP global {num(ind['ap_global'], 3)} {ic(r['bootstrap']['modelos']['lr_indicadoras']['ap'])}; F1 con umbral 0,5 "
        f"{num(ind['resumen']['f1']['media'], 3)} ± {num(ind['resumen']['f1']['desv'], 3)}; umbral de validación "
        f"{num(u['umbral']['media'], 2)} ± {num(u['umbral']['desv'], 2)}; F1 / precisión / exhaustividad "
        f"{num(u['f1']['media'], 3)} / {num(u['precision']['media'], 3)} / {num(u['recall']['media'], 3)}.",
        f"- RF − RL con indicadoras: **{num(rf_ind['auc']['estimado'], 4)}** {ic(rf_ind['auc'], 4)}, p = {num(rf_ind['auc']['p_bootstrap'], 3)} "
        f"(PP: {num(rf_ind['ap']['estimado'], 4)} {ic(rf_ind['ap'], 4)}, p = {num(rf_ind['ap']['p_bootstrap'], 3)}).",
        f"- RL con indicadoras − RL actual: **{num(bo['lr_indicadoras - lr']['auc']['estimado'], 4)}** "
        f"{ic(bo['lr_indicadoras - lr']['auc'], 4)}, p = {num(bo['lr_indicadoras - lr']['auc']['p_bootstrap'], 3)}.",
        f"- Control: RF − RL actual = {num(bo['rf - lr']['auc']['estimado'], 4)} {ic(bo['rf - lr']['auc'], 4)}, p = "
        f"{num(bo['rf - lr']['auc']['p_bootstrap'], 3)} (reproduce la Tabla 4.1).",
    ]
    for k, v in cv.items():
        if k.startswith("lr_indicadoras_C"):
            lineas.append(f"- Con C = {fc(v['C'])}: AUC global {num(v['auc_global'], 4)}, por partición "
                          f"{num(v['resumen']['auc']['media'], 3)} ± {num(v['resumen']['auc']['desv'], 3)}.")
    com = {int(a): v for a, v in ind["comunal"].items()}
    lineas.append("- Ajuste comunal (Tabla 3.8), correlación / error: " + "; ".join(
        f"{a}: {num(com[a]['correlacion'], 2)} / {num(com[a]['error_medio_pts'], 2)}" for a in cu.ANIOS) + ".")
    ti = t["lr_indicadoras"]
    lineas += [
        f"- Predicción de 2024 entrenando con 2017 y 2022 (Tabla 4.2): AUC **{num(ti['completo']['auc'], 3)}** "
        f"{ic(tb['modelos']['lr_indicadoras']['auc'])}; PP {num(ti['completo']['ap'], 3)} {ic(tb['modelos']['lr_indicadoras']['ap'])}; "
        f"cinco submuestras {num(ti['resumen_submuestras']['auc']['media'], 3)} ± {num(ti['resumen_submuestras']['auc']['desv'], 3)}; "
        f"umbral {num(ti['umbral_validacion']['umbral'], 2)} con F1 / precisión / exhaustividad "
        f"{num(ti['umbral_validacion']['f1'], 3)} / {num(ti['umbral_validacion']['precision'], 3)} / {num(ti['umbral_validacion']['recall'], 3)}; "
        f"ajuste comunal 2024 {num(ti['comunal_2024']['correlacion'], 2)} / {num(ti['comunal_2024']['error_medio_pts'], 2)}.",
        f"- En 2024: RF − RL con indicadoras {num(tb['diferencias']['rf - lr_indicadoras']['auc']['estimado'], 4)} "
        f"{ic(tb['diferencias']['rf - lr_indicadoras']['auc'], 4)}, p = {num(tb['diferencias']['rf - lr_indicadoras']['auc']['p_bootstrap'], 3)}; "
        f"RL con indicadoras − RL actual {num(tb['diferencias']['lr_indicadoras - lr']['auc']['estimado'], 4)} "
        f"{ic(tb['diferencias']['lr_indicadoras - lr']['auc'], 4)}, p = {num(tb['diferencias']['lr_indicadoras - lr']['auc']['p_bootstrap'], 3)} "
        f"(control RF − RL: {num(tb['diferencias']['rf - lr']['auc']['estimado'], 4)} {ic(tb['diferencias']['rf - lr']['auc'], 4)}).",
    ]
    a = r["ablacion"]
    ab = a["bootstrap"]["diferencias"]
    for v, texto in (("solo_casen", "Solo CASEN (10)"), ("casen_censo_sin21", "CASEN y Censo sin las 21 (47)")):
        c = {int(k): x for k, x in a[v]["comunal"].items()}
        lineas.append(f"- Ablación (Tabla 4.6), RL con indicadoras, {texto}: {num(a[v]['resumen']['auc']['media'], 3)} ± "
                      f"{num(a[v]['resumen']['auc']['desv'], 3)}; PP {num(a[v]['ap_global'], 3)}; error comunal "
                      + " / ".join(num(c[x]['error_medio_pts'], 1) for x in cu.ANIOS) + ".")
    lineas.append(f"- Aporte del Censo con indicadoras (CASEN y Censo − solo CASEN): "
                  f"{num(ab['lr_ind_casen_censo - lr_ind_solo_casen']['auc']['estimado'], 4)} "
                  f"{ic(ab['lr_ind_casen_censo - lr_ind_solo_casen']['auc'], 4)}; en 2024: "
                  f"{num(tb['diferencias']['lr_indicadoras - lr_ind_solo_casen']['auc']['estimado'], 4)} "
                  f"{ic(tb['diferencias']['lr_indicadoras - lr_ind_solo_casen']['auc'], 4)}.")
    orc = r["razones_de_chances"]
    lineas += ["", f"Razones de chances (OR) con IC 95 %. {orc['metodo']}", "",
               "| Variable | Categoría o unidad | Referencia | OR [IC 95 %] (con comuna) | OR (solo CASEN) | Personas |",
               "|---|---|---|---|---|---|"]
    cc, sc = orc["con_comuna"]["razones"], orc["solo_casen"]["razones"]
    for k, v in cc.items():
        s = sc.get(k)
        lineas.append(f"| {v['variable']} | {v['categoria']} | {v['referencia'] or ''} | {num(v['or'], 2)} "
                      f"[{num(v['ic_inf'], 2)}; {num(v['ic_sup'], 2)}] | {num(s['or'], 2) if s else ''} | {num(v['personas'], 0)} |")
    return lineas


def _md_e5(r):
    v = r["verificacion_predicciones"]
    c = r["captura"]
    lineas = []
    if v.get("existe"):
        lineas.append(f"- predicciones_oof.csv: mismas filas y orden que la matriz final: {'sí' if v['mismas_filas_y_orden'] else 'no'}; "
                      f"diferencia máxima con el RF final recalculado {num(v['max_dif_abs_proba_rf'], 12) if v['max_dif_abs_proba_rf'] is not None else 'n. d.'}; "
                      f"AUC del archivo {num(v['auc_archivo'], 4)} frente a {num(v['auc_corrida_unificada'], 4)} de la corrida unificada.")
    lineas += ["", "| Personas de mayor riesgo | Captura RF | Captura RL | RF − RL [IC 95 %] | p |", "|---|---|---|---|---|"]
    d = c["diferencias"]["rf - lr"]
    for q in ("10", "20", "30"):
        lineas.append(f"| {q} % | {pct(c['modelos']['rf'][q]['estimado'])} | {pct(c['modelos']['lr'][q]['estimado'])} | "
                      f"{num(d[q]['estimado'] * 100, 1)} pts [{num(d[q]['ic_inf'] * 100, 1)}; {num(d[q]['ic_sup'] * 100, 1)}] | "
                      f"{num(d[q]['p_bootstrap'], 3)} |")
    if "rf - lr_indicadoras" in c["diferencias"]:
        d2 = c["diferencias"]["rf - lr_indicadoras"]
        lineas.append("- RF − RL con indicadoras: " + "; ".join(
            f"{q} %: {num(d2[q]['estimado'] * 100, 1)} pts [{num(d2[q]['ic_inf'] * 100, 1)}; {num(d2[q]['ic_sup'] * 100, 1)}], p = "
            f"{num(d2[q]['p_bootstrap'], 3)}" for q in ("10", "20", "30")) + ".")
    lineas.append(f"- Cálculo: {r['metodo']} ({num(c['n_rep'], 0)} réplicas).")
    return lineas


def _md_e7(r):
    v = r["variables"]
    casen = [k for k in v if v[k]["fuente"] == "CASEN"]
    lineas = ["| Variable (CASEN) | AUC fuera de muestra | Por partición (media ± DE) |", "|---|---|---|"]
    for k in sorted(casen, key=lambda k: -v[k]["auc_oof"]):
        lineas.append(f"| {k}{' (indicadoras)' if v[k]['nominal'] else ''} | {num(v[k]['auc_oof'], 3)} | "
                      f"{num(v[k]['resumen_auc']['media'], 3)} ± {num(v[k]['resumen_auc']['desv'], 3)} |")
    lineas += ["", "- Censo, las diez de mayor AUC univariado: " + "; ".join(f"{k} {num(v[k]['auc_oof'], 3)}" for k in r["censo_ordenadas"][:10]) + ".",
               "- Censo, las de mayor importancia SHAP: " + "; ".join(
                   f"{k} {num(v[k]['auc_oof'], 3)}" for k in ("TIPO_VIVIENDA_PROP_4", "MAT_PAREDES_PROP_6", "MAT_PISO_PROP_1",
                                                                 "MAT_PAREDES_PROP_4", "MAT_PISO_PROP_5") if k in v) + ".",
               f"- Rango de las 58 del Censo: {num(min(v[k]['auc_oof'] for k in r['censo_ordenadas']), 3)} a "
               f"{num(max(v[k]['auc_oof'] for k in r['censo_ordenadas']), 3)}; el modelo completo llega a {num(r['auc_modelo_rf'], 3)}.",
               f"- Cálculo: {r['metodo']}"]
    return lineas


def _md_e8(r):
    b = r["bootstrap"]
    m, dif = b["modelos"], b["diferencias"]
    nombres = {"casen_censo": "CASEN y Censo (68)", "solo_casen": "Solo CASEN (10)",
               "casen_comuna_indicadoras": f"CASEN y comuna como indicadoras ({r['variables']['casen_comuna_indicadoras']})",
               "casen_tasa_comunal": "CASEN y tasa comunal fuera de partición (11)"}
    lineas = ["| Variables (RF final) | AUC global [IC 95 %] | AUC por partición | PP | Error comunal 2017 / 2022 / 2024 |",
              "|---|---|---|---|---|"]
    for n, t in nombres.items():
        res = r[n]
        com = {int(a): x for a, x in res["comunal"].items()}
        fold = f"{num(res['resumen']['auc']['media'], 3)} ± {num(res['resumen']['auc']['desv'], 3)}" if "resumen" in res else "0,804 ± 0,006"
        lineas.append(f"| {t} | {num(m[n]['auc']['estimado'], 4)} {ic(m[n]['auc'])} | {fold} | {num(m[n]['ap']['estimado'], 3)} | "
                      + " / ".join(num(com[a]['error_medio_pts'], 2) for a in cu.ANIOS) + " |")
    lineas += [""] + [f"- {k}: {num(v['auc']['estimado'], 4)} {ic(v['auc'], 4)}, p = {num(v['auc']['p_bootstrap'], 3)}"
                      for k, v in dif.items()]
    lineas.append(f"- Cálculo: {r['metodo']}")
    return lineas


def _md_e1(r):
    ctrl = r["control_rf_final_misma_particion_hogar"]
    cvh = r["cv_hogar_5_particiones"]
    busq = r["busqueda_agrupada_sin_limite"]
    lineas = [f"- Bosque sin límite de profundidad: partición por persona **{num(r['auc_persona'], 4)}** (archivo: "
              f"{num(r['control_auc_persona_archivo'], 4)}); partición aleatoria por hogar **{num(r['auc_hogar'], 4)}** "
              f"(evaluar: {num(r['evaluar_hogar']['auc_roc'], 4)}). Caída por filtración: {num(r['caida'], 3)}.",
              f"- Control de la partición: el RF final en la misma partición por hogar da {num(ctrl['auc'], 4)} "
              f"(tuning_resultados.json: {num(ctrl['tuning_resultados'], 4)}).",
              f"- Validación cruzada de 5 particiones por hogar (todas las personas): AUC global {num(cvh['auc_global'], 4)}; "
              f"por partición {num(cvh['resumen']['auc']['media'], 3)} ± {num(cvh['resumen']['auc']['desv'], 3)}.",
              "- Búsqueda agrupada (Tabla 3.7), combinaciones sin límite de profundidad evaluadas: " + "; ".join(
                  f"{esq}: " + (", ".join(f"{c['balanceo']} {c['hiperparametros']} AUC {num(c['auc_media'], 4)} ± {num(c['auc_desv'], 4)}"
                                          for c in cs) if cs else "ninguna") for esq, cs in busq.items()) + ".",
              f"- Para la Figura 4.3: auc_persona = {r['auc_persona']:.4f}, auc_hogar = {r['auc_hogar']:.4f}.",
              f"- Cálculo: {r['metodo']}"]
    return lineas


def _md_d16(r):
    if not r.get("existe_id_vivienda") or "auc_global_vivienda" not in r:
        return [f"- {r.get('nota', 'No se pudo calcular.')}"]
    dif = r["bootstrap"]["diferencias"]["vivienda - hogar"]["auc"]
    return [f"- Sí existe id_vivienda en los CSV crudos de 2017, 2022 y 2024 (un folio, una vivienda: máximo "
            f"{max(v['viviendas_por_folio_max'] for v in r['cruce'].values())}).",
            f"- {num(r['viviendas'], 0)} viviendas y {num(r['hogares'], 0)} hogares; {num(r['viviendas_con_mas_de_un_hogar'], 0)} "
            f"viviendas tienen más de un hogar ({num(r['hogares_en_viviendas_compartidas'], 0)} hogares, "
            f"{num(r['personas_en_viviendas_compartidas'], 0)} personas). Con las particiones por hogar, "
            f"{num(r['viviendas_compartidas_repartidas_entre_particiones_por_hogar'], 0)} de esas viviendas quedan repartidas.",
            f"- RF final con particiones por vivienda: AUC global **{num(r['auc_global_vivienda'], 4)}** (por partición "
            f"{num(r['resumen_vivienda']['auc']['media'], 3)} ± {num(r['resumen_vivienda']['auc']['desv'], 3)}), frente a "
            f"{num(r['auc_global_hogar'], 4)} por hogar; diferencia {num(dif['estimado'], 4)} {ic(dif, 4)}, p = {num(dif['p_bootstrap'], 3)}.",
            f"- Cálculo: {r['metodo']}"]


def _md_d5(r):
    vars_ = ["ten_viv", "allega_int", "allega_ext", "ytotcorh", "r1a", "esc", "edad", "v1", "v2", "region"]
    lineas = ["| Variable | " + " | ".join(f"{a} nacional | {a} RM" for a in r["por_anio"]) + " |",
              "|---|" + "---|" * (2 * len(r["por_anio"]))]
    for v in vars_:
        celdas = []
        for a, x in r["por_anio"].items():
            f = x["variables"][v]
            if v == "esc":
                celdas += [f"{num(f['nacional']['adultos_pct'], 2)} % (15+)", f"{num(f['rm']['adultos_pct'], 2)} % (15+)"]
            else:
                celdas += [f"{num(f['nacional']['pct'], 2)} %", f"{num(f['rm']['pct'], 2)} %"]
        lineas.append(f"| {v} | " + " | ".join(celdas) + " |")
    lineas.append("")
    for a, x in r["por_anio"].items():
        esc = x["variables"]["esc"]["rm"]
        cods = {v: x["variables"][v]["rm"].get("codigos_9_98_99") for v in ("ten_viv", "r1a", "v1", "v2")}
        lineas.append(f"- {a}: {num(x['personas']['nacional'], 0)} personas con variable objetivo en la muestra nacional y "
                      f"{num(x['personas']['rm'], 0)} en la RM; sin variable objetivo excluidas: {x['sin_objetivo_excluidos']['nacional']} "
                      f"(RM {x['sin_objetivo_excluidos']['rm']}). Escolaridad sin dato en la RM: {num(esc['menores_de_15_sin_dato'], 0)} "
                      f"menores de 15 (por diseño) y {num(esc['adultos_sin_dato'], 0)} de 15 o más. Códigos 9/98/99 en la RM: {cods}.")
    w = r["donde_se_ajusta"]
    lineas += [f"- Imputación: {w['imputacion']}", f"- {w['codigos_especiales']}", f"- Estandarización: {w['estandarizacion']}",
               f"- Censo: {w['censo']}", f"- Cálculo: {r['metodo']}"]
    return lineas


TITULOS = {
    "I3": ("I3 · Factor de los intervalos de Wilson", _md_i3),
    "F3": ("F3 · Tabla 3.3 con dos decimales", _md_f3),
    "D1": ("D1 · Regresión Logística con variables indicadoras", _md_d1),
    "D2": ("D2 · Error comunal medio de 2017 y 2022 con tres decimales", _md_d2),
    "D3": ("D3 · La regla con desviación muestral (ddof = 1)", _md_d3),
    "D5": ("D5 · Datos faltantes antes de imputar y ámbito de cada ajuste", _md_d5),
    "D10": ("D10 · Zona baja de C de la Regresión Logística actual", _md_d10),
    "D13": ("D13 · Tasa comunal observada (sin modelo)", _md_d13),
    "D14": ("D14 · Correlación comunal, réplicas y umbral", _md_d14),
    "D16": ("D16 · Particiones agrupadas por vivienda", _md_d16),
    "E1": ("E1 · Bosque sin límite de profundidad con partición por hogar", _md_e1),
    "E5": ("E5 · Diferencia pareada de captura", _md_e5),
    "E7": ("E7 · AUC-ROC univariado", _md_e7),
    "E8": ("E8 · El Censo reemplazado por la comuna", _md_e8),
    "G11": ("G11 · Verificación de materiales", _md_g11),
    "G12": ("G12 · Búsqueda temporal sin agrupar (histórica)", _md_g12),
}


def escribir_md(resultados: Dict, ruta: Path = RUTA_MD) -> None:
    lineas = ["# Análisis complementarios de la revisión final", "",
              "Generado por `python -m src.analisis_complementarios`. Cifras en `reports/fase6/complementarios.json`. "
              "Salvo que se diga otra cosa: matriz final (121.523 personas, 40.832 hogares, 68 variables), 5 particiones "
              "StratifiedGroupKFold por hogar (año-folio), semilla 42, RF final (profundidad 6, 400 árboles, hoja 5, "
              "división 5, max_features 0,5, pesos de clase), RL actual (Pipeline con StandardScaler, C = 0,01, pesos de "
              "clase), IC 95 % por bootstrap de hogares (percentiles), DE entre particiones con ddof = 0.", ""]
    for clave in ("I3", "F3", "D1", "D2", "D3", "D5", "D10", "D13", "D14", "D16", "E1", "E5", "E7", "E8", "G11", "G12"):
        if clave not in resultados:
            continue
        titulo, funcion = TITULOS[clave]
        lineas += [f"## {titulo}", ""]
        try:
            lineas += funcion(cu.a_json(resultados[clave]) if clave not in ("D13", "D2") else _claves_int(resultados[clave]))
        except (KeyError, TypeError, ValueError) as error:
            lineas.append(f"- (No se pudo resumir: {error!r}; ver el JSON.)")
        lineas.append("")
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text("\n".join(lineas), encoding="utf-8")


def _claves_int(o):
    """Convierte claves de año ('2017') a enteros para el resumen (el JSON las guarda como texto)."""
    if isinstance(o, dict):
        return {(int(k) if isinstance(k, str) and k.isdigit() and len(k) == 4 else k): _claves_int(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_claves_int(v) for v in o]
    return o


# --- Orquestación ---------------------------------------------------------------------------------------

ETAPAS = {"I3": etapa_i3, "F3": etapa_f3, "G12": etapa_g12, "D3": etapa_d3, "D13": etapa_d13, "D14": etapa_d14,
          "G11": etapa_g11, "D10": etapa_d10, "D1": etapa_d1, "D2": etapa_d2, "E5": etapa_e5, "E7": etapa_e7,
          "E8": etapa_e8, "E1": etapa_e1, "D16": etapa_d16, "D5": etapa_d5}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--etapa", default="todo", type=lambda s: s if s == "todo" else s.upper(),
                        choices=list(ETAPAS) + ["todo"])
    parser.add_argument("--salida", type=Path, default=RUTA_SALIDA)
    parser.add_argument("--cache", type=Path, default=None, help="Carpeta para guardar ajustes intermedios.")
    parser.add_argument("--n-jobs", type=int, default=N_JOBS_DEFECTO)
    parser.add_argument("--n-boot", type=int, default=N_BOOT)
    args = parser.parse_args()

    resultados = json.loads(args.salida.read_text(encoding="utf-8")) if args.salida.exists() else {}
    ctx = Contexto(args.cache, args.n_jobs, args.n_boot, resultados)
    etapas = list(ETAPAS) if args.etapa == "todo" else [args.etapa]
    with threadpool_limits(limits=args.n_jobs):
        for etapa in etapas:
            t0 = time.time()
            print(f"\n===== {etapa} =====", flush=True)
            resultados[etapa] = cu.a_json(ETAPAS[etapa](ctx))
            resultados[etapa]["segundos"] = round(time.time() - t0)
            args.salida.parent.mkdir(parents=True, exist_ok=True)
            args.salida.write_text(json.dumps(resultados, ensure_ascii=False, indent=1), encoding="utf-8")
            escribir_md(resultados, args.salida.with_suffix(".md"))
            print(f"[OK] {etapa} guardada en {args.salida} ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
