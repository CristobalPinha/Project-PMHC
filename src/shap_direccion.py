"""Dirección de los efectos SHAP del Random Forest final (revisión de la memoria: E2, M5, D15 y G9).

La etapa ``shap`` de :mod:`src.corrida_unificada` informa solo la magnitud (media de |ϕ|). Este módulo
reproduce exactamente esa etapa (mismo modelo, misma muestra de 3.000 personas con semilla 42, mismo
``TreeExplainer``) y agrega:

- **E2**: en qué sentido empuja cada variable. Gráfico de resumen tipo *beeswarm*, gráficos de
  dependencia de las cuatro variables más importantes (las nominales, por categoría y con su etiqueta
  del libro de códigos), dos explicaciones locales (cascada) de perfiles típicos y, en el JSON, la media
  de SHAP por categoría o tramo de cada variable principal.
- **M5**: modo de TreeSHAP usado, salida que se explica y unidades, verificados con los datos (aditividad
  y valor base). Como sensibilidad, compara con TreeSHAP intervencional con datos de fondo.
- **D15**: estabilidad entre modelos. Importancia SHAP de los cinco modelos de la validación cruzada
  agrupada por hogar (mismas particiones e hiperparámetros de la corrida unificada) sobre una muestra
  común, con la correlación de Spearman entre rankings.
- **G9**: categorías de P01 (tipo de vivienda) del Censo 2017 en el microdato de la Región
  Metropolitana: qué registra cada código y cuántos registros entran a ``N_VIVIENDAS``.

Las cifras son asociaciones del modelo, no efectos causales.

Uso: python -m src.shap_direccion [--n-jobs 4] [--copiar-a DIR] [--sin-cv] [--sin-intervencional] [--sin-censo]
"""

import argparse
import json
import shutil
import textwrap
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd

from src.config import DIR_FASE6, DIR_REPORTES, N_MUESTRA_SHAP, RANDOM_STATE, RAIZ

RUTA_JSON = DIR_FASE6 / "shap_direccion.json"
RUTA_MD = DIR_FASE6 / "shap_direccion.md"
DIR_FIGURAS = DIR_REPORTES / "figures"
RUTA_CORRIDA = DIR_REPORTES / "corrida_unificada.json"
RUTA_MICRODATO_CENSO = RAIZ / "data" / "raw" / "2017" / "Censo" / "Microdato_Censo2017-Viviendas.csv"

# Figuras: nombre en reports/figures -> nombre de la copia para la memoria.
FIGURAS = {
    "shap_beeswarm.png": "fig_shap_beeswarm.png",
    "shap_dependencia.png": "fig_shap_dependencia.png",
    "shap_local.png": "fig_shap_local.png",
    "shap_dependencia_quintil_nacionalidad.png": "fig_shap_dependencia_quintil_nacionalidad.png",
}

VARIABLES_CASEN = ["ten_viv", "allega_int", "allega_ext", "quintil_ingreso", "r1a", "esc", "esc_no_aplica", "edad", "v1", "v2"]
NOMINALES = ["ten_viv", "r1a", "v1", "v2"]          # sin orden: se muestran por categoría y no por color
NOMBRES_CORTOS = {
    "ten_viv": "Tenencia de la vivienda", "allega_int": "Allegamiento interno", "allega_ext": "Allegamiento externo",
    "quintil_ingreso": "Quintil de ingreso", "r1a": "Nacionalidad", "esc": "Años de escolaridad",
    "esc_no_aplica": "Escolaridad no aplica (menor de 15)", "edad": "Edad", "v1": "Tipo de vivienda",
    "v2": "Material de los muros", "censo": "Censo 2017 (58 variables, suma)",
    "TIPO_VIVIENDA_PROP_4": "Censo: proporción comunal de piezas en casa antigua o conventillo",
}

# --- Censo 2017, P01 (tipo de vivienda) ---------------------------------------------------------------
# Códigos 1 a 8: cuestionario censal 2017 del INE, pregunta 1 de observación ("Indique el tipo de vivienda"),
# A. Vivienda particular (1 a 7) y B. Vivienda colectiva (8). Los códigos 9 y 10 no están en el cuestionario:
# corresponden a los dos operativos especiales que el INE suma a las viviendas particulares y colectivas
# ("operativo especial tránsito" y "operativo especial calle", INE, Conceptos usados en cuadros estadísticos,
# Censo 2017). Qué código es cuál se infiere del microdato (ver :func:`verificar_p01`): el 9 tiene pocos
# registros con cientos de personas en comunas con terminales y el aeropuerto; el 10, un registro por comuna.
ETIQUETAS_P01 = {
    1: "Casa",
    2: "Departamento en edificio",
    3: "Vivienda tradicional indígena (ruka, pae pae u otras)",
    4: "Pieza en casa antigua o en conventillo",
    5: "Mediagua, mejora, rancho o choza",
    6: "Móvil (carpa, casa rodante o similar)",
    7: "Otro tipo de vivienda particular",
    8: "Vivienda colectiva (residencial, pensión, hogar de ancianos, etc.)",
    9: "Operativo especial de personas en tránsito (no es una vivienda; inferido del microdato)",
    10: "Operativo especial calle (no es una vivienda; inferido del microdato)",
}
FUENTES_P01 = [
    "INE (2017). Censo de Población y Vivienda 2017, cuestionario censal, pregunta 1 de observación "
    "(copia en IPUMS International, enum_form_cl2017a.pdf).",
    "INE (2018). Censo 2017: conceptos usados en cuadros estadísticos (tabulado 7.2 y población por tipo de operativo).",
]

# Paleta y tipografía de las figuras de la memoria.
NAVY, AZUL, VERDE, GRIS, ROJO = "#1F3864", "#2E5FA3", "#4A7C3F", "#5B6370", "#C8301F"
AZUL_CL, GRIS_CL = "#DDE4F0", "#F1F2F4"
DPI = 300
ANCHO_TEXTO_PULG = 429.35 / 72          # \textwidth de la memoria (15,1 cm)
TAM = 9                                  # tamaño base del texto (pt) a tamaño final


# --- Utilidades ----------------------------------------------------------------------------------------

def coma(v: float, d: int = 3, signo: bool = False) -> str:
    """Número con coma decimal (y signo + opcional)."""
    texto = f"{v:+.{d}f}" if signo else f"{v:.{d}f}"
    return texto.replace(".", ",").replace("-", "−")


def miles(n: int) -> str:
    return f"{int(n):,}".replace(",", ".")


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


def etiqueta_codigo(variable: str, codigo: int) -> str:
    """Etiqueta del libro de códigos CASEN (la del año más reciente; si el código cambia de significado, con años)."""
    from src.exportar_modelo import ETIQUETAS_CASEN, _texto_anios, grupos_de_codigo
    if variable == "quintil_ingreso":
        return {1: "Quintil 1 (menor ingreso)", 5: "Quintil 5 (mayor ingreso)"}.get(int(codigo), f"Quintil {int(codigo)}")
    if variable == "esc_no_aplica":
        return {0: "15 años o más", 1: "Menor de 15 años"}[int(codigo)]
    codigos = {c for e in ETIQUETAS_CASEN.get(variable, {}).values() for c in e}
    if int(codigo) not in codigos:
        return f"Código {int(codigo)} (sin etiqueta en el libro de códigos)"
    grupos = grupos_de_codigo(variable, int(codigo))
    if len(grupos) == 1:
        return grupos[0]["etiqueta"]
    return " / ".join(f"{g['etiqueta']} ({_texto_anios(g['anios'])})" for g in grupos)


# --- 1. Modelo final y muestra (idénticos a la etapa shap de la corrida unificada) ----------------------

def modelo_final(n_jobs: int = 4):
    """Random Forest final entrenado en la partición aleatoria por hogar, como ``corrida_unificada.etapa_shap``."""
    from src.corrida_unificada import fabrica_rf
    from src.features import construir_matriz_ml
    X_train, X_val, X_test, y_train, y_val, y_test = construir_matriz_ml(aplicar_smote=False)
    t0 = time.time()
    modelo = fabrica_rf(n_jobs=n_jobs)().fit(X_train, y_train)     # n_jobs no cambia el bosque (random_state fijo)
    print(f"[OK] Random Forest final entrenado ({time.time() - t0:.0f} s)", flush=True)
    return modelo, (X_train, X_val, X_test, y_train, y_val, y_test)


def shap_de(modelo, X: pd.DataFrame) -> Tuple[np.ndarray, object]:
    """SHAP de la clase positiva con la misma configuración que la etapa ``shap`` (``src.explainability``)."""
    from src.explainability import calcular_shap
    return calcular_shap(modelo, X)


def verificar_tabla(importancia: pd.Series, ruta: Path = RUTA_CORRIDA, tolerancia: float = 1e-6) -> Dict:
    """Compara la importancia media |ϕ| con la de ``corrida_unificada.json`` (Tabla 4.8, semilla 42)."""
    if not Path(ruta).exists():
        return {"disponible": False}
    shap_cu = json.loads(Path(ruta).read_text(encoding="utf-8"))["shap"]
    ref = dict(shap_cu["ranking_a"])
    grupos = shap_cu["importancia_grupos_a"]
    ref.update({k: v for k, v in grupos.items() if k != "censo_total"})
    censo = importancia.drop([c for c in VARIABLES_CASEN if c in importancia.index]).sum()
    difs = {k: abs(importancia[k] - v) for k, v in ref.items()}
    difs["censo_total"] = abs(censo - grupos["censo_total"])
    return {"disponible": True, "variables_comparadas": len(difs), "max_diferencia_absoluta": max(difs.values()),
            "reproduce": max(difs.values()) < tolerancia, "tolerancia": tolerancia,
            "orden_top10_igual": importancia.sort_values(ascending=False).head(10).index.tolist() == list(shap_cu["semilla_a_vs_b"]["top_a"]),
            "censo_total": float(censo), "censo_total_tabla": grupos["censo_total"]}


# --- 2. M5: modo de TreeSHAP, salida explicada y unidades ---------------------------------------------------

def describir_modo(explainer, modelo, X_muestra: pd.DataFrame, valores: np.ndarray, X_train: pd.DataFrame,
                   y_train: pd.Series, y_muestra: pd.Series) -> Dict:
    """Configuración efectiva de ``TreeExplainer`` y verificación de qué salida se explica."""
    import shap
    esperado = np.atleast_1d(explainer.expected_value)
    base = float(esperado[1] if esperado.size > 1 else esperado[0])
    proba = modelo.predict_proba(X_muestra)[:, 1]
    reconstruida = base + valores.sum(axis=1)
    # Valor base esperado en modo tree_path_dependent: media de las hojas ponderada por su cobertura en el
    # entrenamiento (weighted_n_node_samples incluye el bootstrap y los pesos de clase "balanced").
    raices = [float(t.tree_.value[0, 0, 1] / t.tree_.value[0, 0].sum()) for t in modelo.estimators_]
    p_train = modelo.predict_proba(X_train)[:, 1]
    return {
        "version_shap": shap.__version__,
        "explicador": "shap.TreeExplainer(modelo) sin datos de fondo (src.explainability.calcular_shap)",
        "feature_perturbation": getattr(explainer, "feature_perturbation", None),
        "model_output": getattr(explainer, "model_output", None),
        "datos_de_fondo": None if getattr(explainer, "data", None) is None else "sí",
        "salida_explicada": "probabilidad cruda de la clase 1 del bosque entrenado con class_weight='balanced' "
                            "(predict_proba, sin calibrar y sin transformar a log-odds)",
        "valor_base": base,
        "valor_base_media_raices": float(np.mean(raices)),
        "max_error_aditividad": float(np.max(np.abs(reconstruida - proba))),
        "media_proba_cruda_muestra": float(proba.mean()),
        "media_proba_cruda_train": float(p_train.mean()),
        "prevalencia_train": float(y_train.mean()),
        "prevalencia_muestra": float(y_muestra.mean()),
        "media_suma_shap_muestra": float(valores.sum(axis=1).mean()),
        "unidades": "Probabilidad cruda (0 a 1) del bosque con pesos de clase. La importancia de la Tabla 4.8 y "
                    "de la Figura 4.4 es la media de |ϕ| en esas unidades: 0,1018 equivale a unos 10 puntos "
                    "porcentuales de probabilidad sin calibrar.",
    }


def sensibilidad_intervencional(modelo, X_muestra: pd.DataFrame, X_fondo: pd.DataFrame, imp_ruta: pd.Series,
                                n: int = 1000, n_fondo: int = 100, semilla: int = RANDOM_STATE) -> Dict:
    """TreeSHAP intervencional (esperanza marginal, con datos de fondo) frente al modo dependiente de la ruta."""
    import shap
    sub = X_muestra.iloc[:n]
    fondo = X_fondo.sample(n=n_fondo, random_state=semilla)
    t0 = time.time()
    exp = shap.TreeExplainer(modelo, data=fondo, feature_perturbation="interventional", model_output="raw")
    v = exp.shap_values(sub, check_additivity=False)
    v = v[1] if isinstance(v, list) else (v[:, :, 1] if np.ndim(v) == 3 else v)
    imp_int = pd.Series(np.abs(v).mean(axis=0), index=sub.columns)
    # Misma submuestra en modo dependiente de la ruta.
    v_ruta, _ = shap_de(modelo, sub)
    imp_ruta_sub = pd.Series(np.abs(v_ruta).mean(axis=0), index=sub.columns)
    casen = [c for c in VARIABLES_CASEN if c in imp_int.index]
    top = lambda s: s.sort_values(ascending=False).head(10).index.tolist()
    direccion = {}
    for var in ("ten_viv", "allega_int", "r1a", "quintil_ingreso"):
        j = list(sub.columns).index(var)
        a = pd.Series(v[:, j]).groupby(sub[var].to_numpy()).mean()
        b = pd.Series(v_ruta[:, j]).groupby(sub[var].to_numpy()).mean()
        direccion[var] = {"mismo_signo_por_categoria": bool((np.sign(a) == np.sign(b)).all()),
                          "intervencional": {int(k): float(x) for k, x in a.items()},
                          "ruta": {int(k): float(x) for k, x in b.items()}}
    return {"n": int(len(sub)), "n_fondo": int(n_fondo), "fondo": "muestra aleatoria del entrenamiento (semilla 42)",
            "segundos": round(time.time() - t0), "valor_base_intervencional": float(np.atleast_1d(exp.expected_value)[-1]),
            "spearman_68_variables": float(imp_int.corr(imp_ruta_sub, method="spearman")),
            "top10_intervencional": top(imp_int), "top10_ruta": top(imp_ruta_sub),
            "coinciden_top10": len(set(top(imp_int)) & set(top(imp_ruta_sub))),
            "importancia_casen_intervencional": {c: float(imp_int[c]) for c in casen},
            "importancia_casen_ruta": {c: float(imp_ruta_sub[c]) for c in casen},
            "censo_total_intervencional": float(imp_int.drop(casen).sum()),
            "censo_total_ruta": float(imp_ruta_sub.drop(casen).sum()),
            "direccion": direccion}


# --- 3. E2: dirección por categoría o tramo -------------------------------------------------------------------

TRAMOS_EDAD = [(0, 14, "0 a 14 años"), (15, 29, "15 a 29 años"), (30, 44, "30 a 44 años"),
               (45, 59, "45 a 59 años"), (60, 200, "60 años o más")]
TRAMOS_ESC = [(0, 8, "0 a 8 años"), (9, 12, "9 a 12 años"), (13, 16, "13 a 16 años"), (17, 99, "17 años o más")]
ETIQUETA_MENORES = "Menores de 15 años (escolaridad no aplica)"


def _tramo(v: float, tramos) -> Optional[str]:
    for desde, hasta, etiqueta in tramos:
        if desde <= v <= hasta:
            return etiqueta
    return None


def grupos_de(variable: str, X: pd.DataFrame) -> Tuple[pd.Series, List[str]]:
    """Etiqueta de categoría o tramo por persona y orden de presentación."""
    if variable == "edad":
        return X["edad"].map(lambda v: _tramo(v, TRAMOS_EDAD)), [t[2] for t in TRAMOS_EDAD]
    if variable == "esc":
        e = X["esc"].map(lambda v: _tramo(v, TRAMOS_ESC)).where(X["edad"] >= 15, ETIQUETA_MENORES)
        return e, [t[2] for t in TRAMOS_ESC] + [ETIQUETA_MENORES]
    if variable.startswith(("TIPO_VIVIENDA_", "MAT_", "N_", "OCUPACION_", "ORIGEN_")):
        # Variable comunal: cuartiles de personas según el valor de su comuna.
        q = pd.qcut(X[variable].rank(method="dense"), 4, labels=False, duplicates="drop")
        etiquetas = {}
        for k in sorted(q.unique()):
            v = X.loc[q == k, variable]
            etiquetas[k] = f"Cuartil {k + 1}: {coma(v.min() * 100, 1)} % a {coma(v.max() * 100, 1)} %"
        return q.map(etiquetas), [etiquetas[k] for k in sorted(etiquetas)]
    codigos = sorted(int(c) for c in X[variable].dropna().unique())
    etiquetas = {c: etiqueta_codigo(variable, c) for c in codigos}
    return X[variable].map(lambda c: etiquetas[int(c)]), [etiquetas[c] for c in codigos]


def media_por_grupo(valores: pd.Series, grupos: pd.Series, orden: Sequence[str], n_min: int = 30) -> List[Dict]:
    """Media, mediana, percentiles 10 y 90 y fracción positiva de SHAP por grupo (grupos chicos: 'Otras')."""
    filas, chicas = [], []
    for g in orden:
        m = (grupos == g).to_numpy()
        if not m.any():
            continue
        (filas if m.sum() >= n_min else chicas).append((g, m))
    if chicas:
        m = np.any([c[1] for c in chicas], axis=0)
        filas.append((f"Otras categorías (menos de {n_min} personas cada una)", m))
    salida = []
    for g, m in filas:
        v = valores.to_numpy()[m]
        salida.append({"grupo": g, "n": int(m.sum()), "media": float(v.mean()), "mediana": float(np.median(v)),
                       "p10": float(np.percentile(v, 10)), "p90": float(np.percentile(v, 90)),
                       "fraccion_positiva": float((v > 0).mean())})
        if g.startswith("Otras categorías"):
            salida[-1]["detalle"] = [c[0] for c in chicas]
            salida[-1]["n_por_categoria"] = [int(c[1].sum()) for c in chicas]
    return salida


def direccion(valores: pd.DataFrame, X: pd.DataFrame, variables: Sequence[str]) -> Dict[str, Dict]:
    """Media de SHAP por categoría o tramo de cada variable (en unidades de probabilidad cruda)."""
    salida = {}
    for v in variables:
        grupos, orden = grupos_de(v, X)
        filas = media_por_grupo(valores[v], grupos, orden)
        sube = max(filas, key=lambda f: f["media"])
        baja = min(filas, key=lambda f: f["media"])
        salida[v] = {"nombre": NOMBRES_CORTOS.get(v, v), "importancia": float(valores[v].abs().mean()),
                     "por_grupo": filas, "grupo_que_mas_sube": sube["grupo"], "grupo_que_mas_baja": baja["grupo"],
                     "rango_medias": float(sube["media"] - baja["media"])}
    return salida


# --- 4. E2: explicaciones locales de perfiles típicos ------------------------------------------------------------

CLAVE_PERFIL = ["ten_viv", "allega_int", "allega_ext", "r1a", "v1", "quintil_ingreso"]


def perfil_tipico(X: pd.DataFrame, mascara: np.ndarray, clave: Sequence[str] = CLAVE_PERFIL) -> int:
    """Posición de la persona típica de un grupo.

    Se toma la combinación más frecuente de las variables del hogar (tenencia, allegamiento, nacionalidad,
    tipo de vivienda y quintil) y, entre quienes la tienen, la persona más cercana a la mediana de edad y
    escolaridad del grupo. Devuelve la posición (``iloc``) en ``X``.
    """
    sub = X[mascara]
    modal = sub.groupby(list(clave)).size().idxmax()
    modal = modal if isinstance(modal, tuple) else (modal,)
    en_modal = sub[np.all([sub[c] == v for c, v in zip(clave, modal)], axis=0)]
    med = sub[["edad", "esc"]].median()
    dist = ((en_modal["edad"] - med["edad"]) / 10) ** 2 + ((en_modal["esc"] - med["esc"]) / 3) ** 2
    etiqueta = dist.sort_values(kind="mergesort").index[0]
    return int(X.index.get_loc(etiqueta))


def valor_legible(variable: str, valor: float, fila: Optional[pd.Series] = None) -> str:
    if variable == "esc" and fila is not None and fila.get("edad", 99) < 15:
        return "0 (no aplica)"
    if variable in ("edad", "esc"):
        return f"{int(round(valor))} años"
    if variable == "esc_no_aplica":
        return "sí" if int(valor) == 1 else "no"
    return etiqueta_codigo(variable, int(valor))


def explicacion_local(pos: int, X: pd.DataFrame, valores: np.ndarray, base: float, proba: np.ndarray,
                      calibrada: Optional[np.ndarray] = None) -> Dict:
    """Contribuciones de una persona: 10 variables CASEN y el Censo sumado (sin datos que identifiquen la comuna)."""
    fila = X.iloc[pos]
    cols = list(X.columns)
    nombres = {**NOMBRES_CORTOS, "esc_no_aplica": "Menor de 15 (escolaridad no aplica)"}
    contrib = [{"variable": c, "nombre": nombres[c], "valor": float(fila[c]), "valor_texto": valor_legible(c, fila[c], fila),
                "shap": float(valores[pos, cols.index(c)])} for c in VARIABLES_CASEN]
    censo = float(sum(valores[pos, j] for j, c in enumerate(cols) if c not in VARIABLES_CASEN))
    contrib.append({"variable": "censo", "nombre": "Contexto comunal (Censo 2017, 58 variables)", "valor": None,
                    "valor_texto": "valores de su comuna (no se muestran)", "shap": censo})
    salida = {"valor_base": base, "proba_cruda": float(proba[pos]), "contribuciones": contrib,
              "suma_contribuciones": float(sum(c["shap"] for c in contrib))}
    if calibrada is not None:
        salida["proba_calibrada_aprox"] = float(calibrada[pos])
    return salida


# --- 5. D15: estabilidad entre los cinco modelos de la validación cruzada ------------------------------------------

def comparar_importancias(imps: Dict[str, pd.Series], referencia: str, top: int = 5) -> Dict:
    """Spearman entre rankings (pares y frente a ``referencia``) y estabilidad del top ``top``."""
    nombres = [n for n in imps if n != referencia]
    df = pd.DataFrame(imps)
    rho = df.corr(method="spearman")
    pares = {f"{a} vs {b}": float(rho.loc[a, b]) for i, a in enumerate(nombres) for b in nombres[i + 1:]}
    frente = {n: float(rho.loc[n, referencia]) for n in nombres}
    tops = {n: s.sort_values(ascending=False).head(top).index.tolist() for n, s in imps.items()}
    ref = tops[referencia]
    return {"spearman_pares": pares, "spearman_pares_min": min(pares.values()) if pares else None,
            "spearman_pares_media": float(np.mean(list(pares.values()))) if pares else None,
            "spearman_vs_referencia": frente, "spearman_vs_referencia_min": min(frente.values()),
            f"top{top}": tops, f"top{top}_mismo_conjunto": all(set(t) == set(ref) for t in tops.values()),
            f"top{top}_mismo_orden": all(t == ref for t in tops.values())}


def _importancia(modelo, X: pd.DataFrame) -> pd.Series:
    v, _ = shap_de(modelo, X)
    return pd.Series(np.abs(v).mean(axis=0), index=X.columns)


def estabilidad_cv(X_comun: pd.DataFrame, imp_final: pd.Series, n_jobs: int = 4, n_propia: int = 3000) -> Dict:
    """Importancia SHAP de los 5 modelos de la validación cruzada agrupada por hogar sobre una muestra común.

    Las particiones y los hiperparámetros son los de ``corrida_unificada`` (``cargar_datos`` y ``fabrica_rf``).
    La muestra común son las mismas 3.000 personas de la etapa ``shap`` (prueba de la partición aleatoria): cada
    persona está fuera del entrenamiento en uno de los cinco modelos y dentro en los otros cuatro. Como control,
    cada modelo se explica además con 3.000 personas de su propia partición de prueba.
    """
    from sklearn.metrics import roc_auc_score
    from src.corrida_unificada import cargar_datos, fabrica_rf
    from src.features import _construir_dataframe_unido, _separar_X_y
    datos = cargar_datos()
    X_orig, _ = _separar_X_y(_construir_dataframe_unido())
    posicion = pd.Series(np.arange(len(X_orig)), index=X_orig.index)
    pos_comun = posicion.loc[X_comun.index].to_numpy()
    assert (datos.X.iloc[pos_comun].to_numpy() == X_comun.to_numpy()).all(), "la muestra común no coincide"
    ref_auc = None
    if RUTA_CORRIDA.exists():
        ref_auc = [f["auc"] for f in json.loads(RUTA_CORRIDA.read_text(encoding="utf-8"))["final"]["rf"]["por_fold"]]
    modelos, por_modelo = [], []
    for k, (tr, te) in enumerate(datos.folds, start=1):
        t0 = time.time()
        m = fabrica_rf(n_jobs=n_jobs)().fit(datos.X.iloc[tr], datos.y.iloc[tr])
        auc = roc_auc_score(datos.y.iloc[te], m.predict_proba(datos.X.iloc[te])[:, 1])
        modelos.append(m)
        en_entrenamiento = np.isin(pos_comun, tr)
        por_modelo.append({"modelo": f"cv{k}", "n_entrenamiento": int(len(tr)), "auc_fold": float(auc),
                           "auc_fold_corrida": ref_auc[k - 1] if ref_auc else None,
                           "muestra_comun_en_entrenamiento": int(en_entrenamiento.sum())})
        print(f"[OK] Modelo cv{k}: AUC {auc:.4f} ({time.time() - t0:.0f} s)", flush=True)
    propias = [datos.X.iloc[te].sample(n=min(n_propia, len(te)), random_state=RANDOM_STATE) for _, te in datos.folds]
    tareas = [(m, X_comun) for m in modelos] + list(zip(modelos, propias))
    imps = joblib.Parallel(n_jobs=min(n_jobs, 4))(joblib.delayed(_importancia)(m, X) for m, X in tareas)
    comun = {f"cv{k}": imps[k - 1] for k in range(1, 6)}
    propia = {f"cv{k}": imps[4 + k] for k in range(1, 6)}
    for k, fila in enumerate(por_modelo, start=1):
        fila["spearman_comun_vs_propia"] = float(comun[f"cv{k}"].corr(propia[f"cv{k}"], method="spearman"))
        fila["top10_comun"] = comun[f"cv{k}"].sort_values(ascending=False).head(10).index.tolist()
    casen = [c for c in VARIABLES_CASEN if c in imp_final.index]
    agrupar = lambda s: pd.concat([s[casen], pd.Series({"censo": s.drop(casen).sum()})])
    todos = {**comun, "final": imp_final}
    return {
        "muestra_comun": "las 3.000 personas de la etapa shap (semilla 42, prueba de la partición aleatoria por hogar)",
        "por_modelo": por_modelo,
        "importancia_comun": {n: {c: float(v) for c, v in s.sort_values(ascending=False).items()} for n, s in comun.items()},
        "variables_68": comparar_importancias(todos, "final", top=5),
        "variables_68_top10": comparar_importancias(todos, "final", top=10),
        "grupos_11": comparar_importancias({n: agrupar(s) for n, s in todos.items()}, "final", top=5),
        "importancia_media_cv": {c: float(np.mean([comun[n][c] for n in comun])) for c in casen},
        "importancia_desv_cv": {c: float(np.std([comun[n][c] for n in comun], ddof=1)) for c in casen},
        "censo_total_por_modelo": {n: float(s.drop(casen).sum()) for n, s in todos.items()},
    }


# --- 6. G9: categorías de P01 en el microdato del Censo 2017 ----------------------------------------------------------

def verificar_p01(ruta: Path = RUTA_MICRODATO_CENSO) -> Dict:
    """Registros por código de P01 en la Región Metropolitana y rasgos de los códigos 8 a 10."""
    if not Path(ruta).exists():
        return {"disponible": False}
    try:
        from src.data_cleaning import COMUNAS_RM
    except Exception:                                   # el módulo puede estar en edición: sin nombres
        COMUNAS_RM = {}
    d = pd.read_csv(ruta, sep=";", usecols=["REGION", "COMUNA", "P01", "P02", "P03A", "P04", "CANT_HOG", "CANT_PER"])
    rm = d[d["REGION"] == 13]
    conteo = rm["P01"].value_counts().sort_index()
    especiales = {}
    for c in (8, 9, 10):
        s = rm[rm["P01"] == c]
        especiales[str(c)] = {
            "registros": int(len(s)), "comunas": int(s["COMUNA"].nunique()),
            "personas": int(s["CANT_PER"].sum()), "personas_por_registro": float(s["CANT_PER"].mean()) if len(s) else None,
            "P02_valores": {int(k): int(v) for k, v in s["P02"].value_counts().items()},
            "P03A_P04_CANT_HOG_98": bool(((s["P03A"] == 98) & (s["P04"] == 98) & (s["CANT_HOG"] == 98)).all()),
            "max_registros_por_comuna": int(s.groupby("COMUNA").size().max()) if len(s) else 0,
            "comunas_nombres": sorted(COMUNAS_RM.get(int(k), str(k)) for k in s["COMUNA"].unique()) if c == 9 else None,
        }
    particulares = rm[rm["P01"].between(1, 7)]
    hog = rm.groupby("COMUNA")["CANT_HOG"]
    efecto_98 = (rm.assign(h=rm["CANT_HOG"].where(rm["CANT_HOG"] != 98)).groupby("COMUNA")["h"].mean())
    return {
        "disponible": True, "fuentes": FUENTES_P01,
        "etiquetas": {str(k): v for k, v in ETIQUETAS_P01.items()},
        "registros_rm": int(len(rm)), "por_codigo": {str(int(k)): int(v) for k, v in conteo.items()},
        "particulares_1_7": int(len(particulares)),
        "particulares_ocupadas_P02_1": int((particulares["P02"] == 1).sum()),
        "particulares_no_ocupadas_P02_2_4": int(particulares["P02"].between(2, 4).sum()),
        "codigos_8_10": int(rm["P01"].between(8, 10).sum()),
        "especiales": especiales,
        "categoria_4": {"registros": int(conteo.get(4, 0)), "proporcion_rm": float(conteo.get(4, 0) / len(rm))},
        "n_viviendas_incluye": "todos los registros del microdato de la comuna: viviendas particulares ocupadas y "
                               "desocupadas (P01 = 1 a 7), viviendas colectivas (8) y los dos operativos especiales (9 y 10)",
        "nota_cant_hog_98": "En los códigos 8 a 10, CANT_HOG vale 98 (no aplica). La limpieza convierte 98 a NaN solo en "
                            "P01 a P05 y P04, no en CANT_HOG, así que esos 98 entran a las estadísticas comunales de N_HOGARES.",
        "n_hogares_media_con_98_max_diferencia": float((hog.mean() - efecto_98).abs().max()),
        "n_hogares_media_con_98_comuna_mas_afectada": COMUNAS_RM.get(int((hog.mean() - efecto_98).abs().idxmax()), ""),
    }


# --- 7. Figuras ------------------------------------------------------------------------------------------------------

def _estilo():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": ["Calibri", "DejaVu Sans"], "axes.unicode_minus": False, "font.size": TAM,
                         "axes.titlesize": TAM + 0.5, "axes.labelsize": TAM, "xtick.labelsize": TAM - 0.5,
                         "ytick.labelsize": TAM - 0.5, "legend.fontsize": TAM - 0.5})
    return plt


def _ejes(ax, grilla="x"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#9AA1AD")
    if "x" in grilla:
        ax.xaxis.grid(True, color="#E4E6EA", zorder=0)
    if "y" in grilla:
        ax.yaxis.grid(True, color="#E4E6EA", zorder=0)
    ax.tick_params(colors="#333")
    from matplotlib.ticker import FuncFormatter
    f = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",").replace("-", "−"))
    ax.xaxis.set_major_formatter(f) if "x" in grilla else None
    ax.yaxis.set_major_formatter(f) if "y" in grilla else None


def tamano_minimo_texto(fig, ancho_final_pulg: float) -> float:
    """Tamaño (pt) del texto más pequeño de la figura cuando se imprime con ``ancho_final_pulg`` de ancho."""
    escala = ancho_final_pulg / fig.get_figwidth()
    import matplotlib.text as mtext
    tam = [t.get_fontsize() for t in fig.findobj(mtext.Text) if t.get_visible() and t.get_text().strip()]
    return min(tam) * escala if tam else float("inf")


def _guardar(fig, ruta: Path, ancho_final_pulg: float, plt) -> Dict:
    minimo = tamano_minimo_texto(fig, ancho_final_pulg)
    fig.savefig(ruta, dpi=DPI, facecolor="white")
    plt.close(fig)
    print(f"[OK] {ruta.name} (texto mínimo {minimo:.1f} pt a {ancho_final_pulg / ANCHO_TEXTO_PULG:.2f} del ancho de texto)")
    return {"archivo": str(ruta.relative_to(RAIZ)).replace("\\", "/"), "texto_minimo_pt": round(minimo, 1),
            "ancho_latex": f"{ancho_final_pulg / ANCHO_TEXTO_PULG:.2f}\\textwidth".replace("1.00\\", "\\")}


def enjambre(x: np.ndarray, alto: float = 0.4, n_bins: int = 100, semilla: int = 0) -> np.ndarray:
    """Desplazamiento vertical de cada punto para un gráfico tipo beeswarm (mismo esquema que shap)."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n == 0:
        return np.zeros(0)
    rango = x.max() - x.min()
    q = np.round(n_bins * (x - x.min()) / (rango if rango > 0 else 1.0))
    rng = np.random.default_rng(semilla)
    orden = np.argsort(q + rng.normal(scale=1e-6, size=n), kind="mergesort")
    capa, ultimo, y = 0, None, np.zeros(n)
    for i in orden:
        if q[i] != ultimo:
            capa = 0
        y[i] = np.ceil(capa / 2) * ((capa % 2) * 2 - 1)
        capa += 1
        ultimo = q[i]
    m = np.max(np.abs(y)) or 1.0
    return y * (alto / m)


def figura_beeswarm(valores: pd.DataFrame, X: pd.DataFrame, ruta: Path) -> Dict:
    plt = _estilo()
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("bajo_alto", [AZUL, "#C9CED8", ROJO])
    casen = [c for c in VARIABLES_CASEN if c in valores.columns]
    filas = {c: valores[c].to_numpy() for c in casen}
    filas["censo"] = valores.drop(columns=casen).sum(axis=1).to_numpy()
    orden = sorted(filas, key=lambda c: np.abs(filas[c]).mean())          # de menor a mayor (abajo hacia arriba)
    fig, ax = plt.subplots(figsize=(ANCHO_TEXTO_PULG, 4.7))
    for i, c in enumerate(orden):
        x = filas[c]
        y = i + enjambre(x, alto=0.38, semilla=i)
        if c in NOMINALES or c == "censo":
            ax.scatter(x, y, s=2.2, color="#8E96A3", alpha=0.55, lw=0, zorder=3, rasterized=True)
        else:
            val = X[c].to_numpy(dtype=float)
            col = pd.Series(val).rank(pct=True).to_numpy() if np.unique(val).size > 2 else (val - val.min()) / max(np.ptp(val), 1)
            ax.scatter(x, y, s=2.2, c=col, cmap=cmap, vmin=0, vmax=1, alpha=0.75, lw=0, zorder=3, rasterized=True)
    etiquetas = []
    for c in orden:
        if c == "censo":
            etiquetas.append(f"Censo 2017 (58 variables sumadas)\n|ϕ sumado| medio {coma(np.abs(filas[c]).mean(), 3)}")
            continue
        nombre = NOMBRES_CORTOS[c] + (" (nominal)" if c in NOMINALES else "")
        etiquetas.append(f"{nombre}\n|ϕ| medio {coma(np.abs(filas[c]).mean(), 3)}")
    ax.set_yticks(range(len(orden)))
    ax.set_yticklabels(etiquetas, fontsize=TAM - 0.5, linespacing=1.05)
    ax.axvline(0, color="#777", lw=0.8, zorder=2)
    ax.set_xlabel("Valor SHAP (aporte a la probabilidad cruda del bosque, sin calibrar)")
    ax.set_ylim(-0.6, len(orden) - 0.4)
    _ejes(ax, "x")
    sm = plt.cm.ScalarMappable(cmap=cmap)
    cb = fig.colorbar(sm, ax=ax, fraction=0.025, pad=0.015, aspect=30)
    cb.set_ticks([0, 1])
    cb.set_ticklabels(["Bajo", "Alto"])
    cb.set_label("Valor de la variable", fontsize=TAM - 0.5)
    cb.ax.tick_params(labelsize=TAM - 0.5)
    cb.outline.set_visible(False)
    suma_medias = valores.drop(columns=casen).abs().mean().sum()
    fig.text(0.01, 0.01, "En gris, las variables nominales (sus códigos no tienen orden; ver los gráficos por categoría) y el\n"
             "Censo, con sus 58 valores SHAP sumados por persona. La Tabla 4.8 suma en cambio las medias de |ϕ|\n"
             f"de las 58 variables ({coma(suma_medias, 3)}).", fontsize=TAM - 0.5, color=GRIS, linespacing=1.1)
    fig.tight_layout(rect=(0, 0.085, 1, 1))
    return _guardar(fig, ruta, ANCHO_TEXTO_PULG, plt)


def _panel_categorias(ax, valores: np.ndarray, grupos: pd.Series, orden: List[str], titulo: str, ancho_envoltura=16,
                      semilla=0):
    rng = np.random.default_rng(semilla)
    presentes = [g for g in orden if (grupos == g).any()]
    for i, g in enumerate(presentes):
        m = (grupos == g).to_numpy()
        v = valores[m]
        ax.scatter(i + rng.uniform(-0.28, 0.28, m.sum()), v, s=2, color=AZUL, alpha=0.22, lw=0, zorder=3, rasterized=True)
        media = v.mean()
        ax.plot([i - 0.34, i + 0.34], [media, media], color=NAVY, lw=2.2, zorder=5)
        ax.annotate(coma(media, 3, signo=True), (i, media), xytext=(0, 3.5), textcoords="offset points", va="bottom",
                    ha="center", fontsize=TAM - 0.5, color=NAVY, zorder=6,
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))
    ax.set_xticks(range(len(presentes)))
    envolver = lambda g: "\n".join(textwrap.wrap(g.replace("/", "/ "), ancho_envoltura, break_long_words=False)).replace("/ ", "/")
    ax.set_xticklabels([envolver(g) + f"\n(n = {miles((grupos == g).sum())})" for g in presentes],
                       fontsize=TAM - 0.5, linespacing=1.0)
    ax.set_xlim(-0.55, len(presentes) - 0.45)
    ax.axhline(0, color="#777", lw=0.8, zorder=2)
    ax.set_title(titulo, loc="left", fontsize=TAM + 0.5, color=NAVY, fontweight="bold")
    _ejes(ax, "y")


def _panel_continuo(ax, x: np.ndarray, v: np.ndarray, titulo: str, xlabel: str, paso: int):
    ax.scatter(x + np.random.default_rng(1).uniform(-0.3, 0.3, len(x)), v, s=2, color=AZUL, alpha=0.2, lw=0, zorder=3,
               rasterized=True)
    bordes = np.arange(np.floor(x.min()), x.max() + paso, paso)
    centro, media = [], []
    for a, b in zip(bordes[:-1], bordes[1:]):
        m = (x >= a) & (x < b)
        if m.sum() >= 15:
            centro.append(x[m].mean())
            media.append(v[m].mean())
    ax.plot(centro, media, "-o", color=NAVY, lw=1.8, ms=3, zorder=5, label=f"Media por tramo de {paso} años")
    ax.axhline(0, color="#777", lw=0.8, zorder=2)
    ax.set_title(titulo, loc="left", fontsize=TAM + 0.5, color=NAVY, fontweight="bold")
    ax.set_xlabel(xlabel)
    _ejes(ax, "xy")


def figura_dependencia(valores: pd.DataFrame, X: pd.DataFrame, variables: List[str], ruta: Path) -> Dict:
    """Cuatro paneles: nominales y binarias por categoría (con etiqueta); edad y escolaridad como curva."""
    plt = _estilo()
    fig, ejes = plt.subplots(2, 2, figsize=(ANCHO_TEXTO_PULG, 5.6))
    letras = "abcd"
    for k, (ax, v) in enumerate(zip(ejes.ravel(), variables)):
        titulo = f"{letras[k]}) {NOMBRES_CORTOS[v]}"
        if v == "edad":
            _panel_continuo(ax, X["edad"].to_numpy(float), valores["edad"].to_numpy(), titulo, "Edad (años)", 5)
        elif v == "esc":
            adultos = (X["edad"] >= 15).to_numpy()
            _panel_continuo(ax, X["esc"].to_numpy(float)[adultos], valores["esc"].to_numpy()[adultos], titulo,
                            "Años de escolaridad (15 años o más)", 2)
            vm = valores["esc"].to_numpy()[~adultos]
            ax.scatter(-4 + np.random.default_rng(2).uniform(-0.8, 0.8, len(vm)), vm, s=2, color=VERDE, alpha=0.25,
                       lw=0, zorder=3, rasterized=True)
            ax.plot([-5, -3], [vm.mean()] * 2, color=VERDE, lw=2.2, zorder=5)
            ticks = [t for t in range(0, int(X["esc"].max()) + 1, 4)]
            ax.set_xticks([-4] + ticks)
            ax.set_xticklabels(["<15\naños"] + [str(t) for t in ticks])
            ax.annotate(coma(vm.mean(), 3, signo=True), (-4, vm.mean()), xytext=(0, 3.5), textcoords="offset points",
                        ha="center", va="bottom", fontsize=TAM - 0.5, color=VERDE, zorder=6,
                        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))
        else:
            grupos, orden = grupos_de(v, X)
            _panel_categorias(ax, valores[v].to_numpy(), grupos, orden, titulo, ancho_envoltura=12, semilla=k)
        ax.set_ylabel("Valor SHAP" if k % 2 == 0 else "")
    fig.text(0.01, 0.005, "Valor SHAP en probabilidad cruda del bosque (sin calibrar). Líneas: media por categoría o tramo; "
             "puntos: las 3.000 personas\nde la muestra. En c), los menores de 15 años (escolaridad no aplica) se "
             "muestran aparte, en verde.", fontsize=TAM - 0.5, color=GRIS, linespacing=1.1)
    fig.tight_layout(rect=(0, 0.045, 1, 1), h_pad=1.2, w_pad=1.0)
    return _guardar(fig, ruta, ANCHO_TEXTO_PULG, plt)


def figura_local(perfiles: List[Tuple[str, Dict]], ruta: Path, n_mostrar: int = 6) -> Dict:
    """Cascadas: desde el valor base hasta la probabilidad cruda de cada perfil."""
    plt = _estilo()
    fig, ejes = plt.subplots(len(perfiles), 1, figsize=(ANCHO_TEXTO_PULG, 3.05 * len(perfiles)))
    ejes = np.atleast_1d(ejes)
    for ax, (titulo, p) in zip(ejes, perfiles):
        contrib = sorted(p["contribuciones"], key=lambda c: -abs(c["shap"]))
        casen = [c for c in contrib if c["variable"] != "censo"]
        censo = [c for c in contrib if c["variable"] == "censo"][0]
        mostrar, resto = casen[:n_mostrar], casen[n_mostrar:]
        items = [(f"{c['nombre']}: {c['valor_texto']}", c["shap"]) for c in mostrar]
        items.append(("Contexto comunal (Censo 2017, 58 variables)", censo["shap"]))
        items.sort(key=lambda t: -abs(t[1]))
        items.append((f"Otras {len(resto)} variables de CASEN", sum(c["shap"] for c in resto)))
        acumulado, n = p["valor_base"], len(items)
        puntos = [acumulado]
        for i, (nombre, v) in enumerate(items):
            y = n - 1 - i
            ax.barh(y, v, left=acumulado, height=0.62, color=ROJO if v > 0 else AZUL, zorder=3)
            ax.annotate(coma(v, 3, signo=True), (acumulado + v, y), xytext=(3 if v >= 0 else -3, 0),
                        textcoords="offset points", va="center", ha="left" if v >= 0 else "right",
                        fontsize=TAM - 0.5, color="#222", zorder=6,
                        bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.85))
            if i < n - 1:
                ax.plot([acumulado + v] * 2, [y - 0.31, y - 0.69], color="#999", lw=0.7, zorder=2)
            acumulado += v
            puntos.append(acumulado)
        ax.set_yticks(range(n))
        ax.set_yticklabels(["\n".join(textwrap.wrap(t[0], 40)) for t in items][::-1], fontsize=TAM - 0.5, linespacing=1.0)
        izq, der = min(puntos), max(puntos)
        margen = 0.3 * (der - izq)
        ax.set_xlim(izq - margen, der + margen)
        ax.axvline(p["valor_base"], color=GRIS, lw=1, ls=(0, (3, 2)), zorder=2)
        ax.axvline(p["proba_cruda"], color=NAVY, lw=1.2, zorder=2)
        sub = f"Valor base {coma(p['valor_base'], 3)} (línea discontinua) → predicción cruda {coma(p['proba_cruda'], 3)} (continua)"
        if "proba_calibrada_aprox" in p:
            sub += f"\nequivale a ≈ {coma(p['proba_calibrada_aprox'] * 100, 1)} % de probabilidad calibrada"
        ax.text(0, 1.015, sub, transform=ax.transAxes, fontsize=TAM - 0.5, color=GRIS, va="bottom", ha="left",
                linespacing=1.1)
        ax.set_ylim(-0.6, n - 0.4)
        ax.set_title(titulo, loc="left", fontsize=TAM + 0.5, color=NAVY, fontweight="bold", pad=27)
        _ejes(ax, "x")
    ejes[-1].set_xlabel("Probabilidad cruda del bosque (sin calibrar)")
    fig.tight_layout(h_pad=1.2)
    return _guardar(fig, ruta, ANCHO_TEXTO_PULG, plt)


def figura_dependencia_extra(valores: pd.DataFrame, X: pd.DataFrame, ruta: Path) -> Dict:
    """Quintil de ingreso y nacionalidad (quinta y sexta variables), por categoría."""
    plt = _estilo()
    fig, ejes = plt.subplots(1, 2, figsize=(ANCHO_TEXTO_PULG, 3.0), gridspec_kw={"width_ratios": [1.45, 1]})
    for k, (ax, v) in enumerate(zip(ejes, ("quintil_ingreso", "r1a"))):
        grupos, orden = grupos_de(v, X)
        _panel_categorias(ax, valores[v].to_numpy(), grupos, orden, f"{'ab'[k]}) {NOMBRES_CORTOS[v]}",
                          ancho_envoltura=10 if v == "quintil_ingreso" else 13, semilla=k + 7)
        ax.set_ylabel("Valor SHAP" if k == 0 else "")
    fig.tight_layout()
    return _guardar(fig, ruta, ANCHO_TEXTO_PULG, plt)


# --- 8. Resumen en Markdown --------------------------------------------------------------------------------------------

def _fila_dir(f: Dict) -> str:
    return (f"| {f['grupo']} | {miles(f['n'])} | {coma(f['media'], 4, True)} | {coma(f['p10'], 3, True)} a "
            f"{coma(f['p90'], 3, True)} | {coma(f['fraccion_positiva'] * 100, 0)} % |")


def escribir_md(r: Dict, ruta: Path) -> None:
    m5, ver = r["M5"], r["verificacion_tabla_4_8"]
    L = ["# Dirección de los efectos SHAP del Random Forest final", "",
         f"Generado por `python -m src.shap_direccion` ({r['generado']}). Observaciones E2, M5, D15 y G9 de la revisión. "
         "Las cifras describen asociaciones que usa el modelo, no efectos causales.", "",
         "## Reproducción de la Tabla 4.8", "",
         f"Mismo modelo (partición aleatoria por hogar, profundidad 6, `class_weight='balanced'`), misma muestra "
         f"({miles(r['muestra']['n'])} personas de prueba, semilla {r['muestra']['semilla']}) y mismo `TreeExplainer`. "
         f"Diferencia máxima con `corrida_unificada.json`: {ver.get('max_diferencia_absoluta', float('nan')):.2e} "
         f"(reproduce: {'sí' if ver.get('reproduce') else 'no'}).", "",
         "## M5 · Modo de TreeSHAP, salida y unidades", "",
         f"- Modo: `feature_perturbation = \"{m5['feature_perturbation']}\"`, sin datos de fondo (shap {m5['version_shap']}). "
         "Es el modo dependiente de la ruta del árbol: la esperanza condicional se aproxima con la cobertura de cada "
         "nodo en el entrenamiento.",
         f"- Salida explicada: `model_output = \"{m5['model_output']}\"`, que en un `RandomForestClassifier` es la "
         f"probabilidad de `predict_proba`. Es la probabilidad **cruda** del bosque con pesos de clase, no la calibrada "
         f"ni log-odds. La suma de los SHAP más el valor base reproduce `predict_proba` con error máximo "
         f"{m5['max_error_aditividad']:.1e}.",
         f"- Valor base: {coma(m5['valor_base'], 4)}. Es la media de las hojas ponderada por su cobertura en el "
         f"entrenamiento con los pesos `balanced` (media de las raíces de los árboles: {coma(m5['valor_base_media_raices'], 4)}), "
         f"no la prevalencia ({coma(m5['prevalencia_train'] * 100, 2)} %) ni la media de la probabilidad cruda en la muestra "
         f"({coma(m5['media_proba_cruda_muestra'], 4)}). Por eso los SHAP de una persona típica suman "
         f"{coma(m5['media_suma_shap_muestra'], 3, True)} en promedio.",
         f"- Unidades de la Tabla 4.8 y la Figura 4.4: media de |ϕ| en probabilidad cruda. 0,1018 (tenencia) son unos "
         f"10 puntos porcentuales de probabilidad sin calibrar.", ""]
    si = r.get("M5_sensibilidad_intervencional")
    if si:
        L += [f"Sensibilidad con TreeSHAP intervencional (esperanza marginal, {si['n_fondo']} personas de fondo del "
              f"entrenamiento, {miles(si['n'])} personas explicadas): Spearman entre rankings de las 68 variables "
              f"{coma(si['spearman_68_variables'], 3)}; coinciden {si['coinciden_top10']} de las 10 primeras; el Censo "
              f"suma {coma(si['censo_total_intervencional'], 4)} frente a {coma(si['censo_total_ruta'], 4)} en el modo "
              f"por ruta. El signo de la media por categoría coincide en "
              + ", ".join(f"{NOMBRES_CORTOS[k].lower()} ({'sí' if d['mismo_signo_por_categoria'] else 'no'})"
                          for k, d in si["direccion"].items()) + ".", ""]
    L += ["## E2 · Dirección de los efectos", "",
          "Media de SHAP por categoría o tramo (probabilidad cruda; positivo = la categoría eleva la probabilidad "
          "predicha respecto del valor base). Muestra de 3.000 personas.", ""]
    for v, d in r["E2"]["direccion"].items():
        L += [f"### {d['nombre']} (`{v}`, media |ϕ| {coma(d['importancia'], 4)})", "",
              "| Categoría o tramo | n | SHAP medio | p10 a p90 | Positivos |", "|---|---:|---:|---:|---:|"]
        L += [_fila_dir(f) for f in d["por_grupo"]]
        L += ["", r["E2"]["interpretacion"].get(v, ""), ""]
    L += ["### Explicaciones locales (Figura `fig_shap_local.png`)", ""]
    for nombre, p in r["E2"]["perfiles"].items():
        cal = f", calibrada ≈ {coma(p['proba_calibrada_aprox'] * 100, 1)} %" if "proba_calibrada_aprox" in p else ""
        L += [f"**{p['titulo']}** ({p['criterio']}). Probabilidad cruda {coma(p['proba_cruda'], 3)}{cal}; valor base "
              f"{coma(p['valor_base'], 3)}.", ""]
        L += [f"- {c['nombre']}: {c['valor_texto']} → {coma(c['shap'], 3, True)}"
              for c in sorted(p["contribuciones"], key=lambda c: -abs(c["shap"]))]
        L += [""]
    L += ["### Lectura para la política habitacional", "", r["E2"]["lectura_politica"], ""]
    d15 = r.get("D15")
    if d15:
        v68, g11 = d15["variables_68"], d15["grupos_11"]
        L += ["## D15 · Estabilidad entre los modelos de la validación cruzada", "",
              f"Cinco Random Forest con las particiones agrupadas por hogar de la corrida unificada y los mismos "
              f"hiperparámetros, explicados sobre {d15['muestra_comun']}.", "",
              "| Modelo | AUC de su partición (corrida) | Spearman con el final (68 var.) | Top 5 |", "|---|---:|---:|---|"]
        for f in d15["por_modelo"]:
            L.append(f"| {f['modelo']} | {coma(f['auc_fold'], 4)} ({coma(f['auc_fold_corrida'], 4) if f['auc_fold_corrida'] else 's/d'}) | "
                     f"{coma(v68['spearman_vs_referencia'][f['modelo']], 3)} | {', '.join(v68['top5'][f['modelo']])} |")
        L += ["", f"- Spearman entre pares de modelos (68 variables): mínimo {coma(v68['spearman_pares_min'], 3)}, "
                  f"media {coma(v68['spearman_pares_media'], 3)}. Frente al modelo final: mínimo "
                  f"{coma(v68['spearman_vs_referencia_min'], 3)}.",
              f"- Con las 10 variables de CASEN más el Censo sumado (11 grupos): mínimo entre pares "
              f"{coma(g11['spearman_pares_min'], 3)}; frente al final, mínimo {coma(g11['spearman_vs_referencia_min'], 3)}.",
              f"- Top 5 (68 variables): mismo conjunto en los seis modelos: {'sí' if v68['top5_mismo_conjunto'] else 'no'}; "
              f"mismo orden: {'sí' if v68['top5_mismo_orden'] else 'no'}. Top 10 mismo conjunto: "
              f"{'sí' if d15['variables_68_top10']['top10_mismo_conjunto'] else 'no'}.",
              f"- Control: cada modelo explicado con 3.000 personas de su propia partición de prueba da Spearman entre "
              + ", ".join(coma(f["spearman_comun_vs_propia"], 3) for f in d15["por_modelo"])
              + " con su ranking en la muestra común.", ""]
    g9 = r.get("G9")
    if g9 and g9.get("disponible"):
        e = g9["especiales"]
        L += ["## G9 · Categorías de P01 del Censo 2017", "",
              "| Código | Etiqueta | Registros en la RM |", "|---:|---|---:|"]
        L += [f"| {k} | {v} | {miles(g9['por_codigo'].get(k, 0))} |" for k, v in g9["etiquetas"].items()]
        L += ["", f"- Categoría 4: \"{g9['etiquetas']['4']}\", según el cuestionario censal 2017 del INE (el tabulado del INE "
                  "la abrevia \"Pieza en casa antigua o conventillo\").",
              f"- Códigos 8 a 10: {miles(g9['codigos_8_10'])} de {miles(g9['registros_rm'])} registros de la RM. El 8 "
              f"(vivienda colectiva) está en el cuestionario. El 9 tiene {e['9']['registros']} registros en "
              f"{e['9']['comunas']} comunas ({', '.join(e['9']['comunas_nombres'] or [])}) con "
              f"{coma(e['9']['personas_por_registro'], 0)} personas por registro; el 10, {e['10']['registros']} registros, a lo "
              f"más {e['10']['max_registros_por_comuna']} por comuna, con {coma(e['10']['personas_por_registro'], 0)} personas por "
              "registro. Ese patrón calza con el operativo especial de tránsito (terminales y aeropuerto) y el operativo "
              "calle que describe el INE; la asignación 9 = tránsito y 10 = calle es una inferencia del microdato y no "
              "se verificó en un libro de códigos.",
              f"- `N_VIVIENDAS` cuenta {g9['n_viviendas_incluye']}. Hay {miles(g9['particulares_no_ocupadas_P02_2_4'])} "
              "viviendas particulares no ocupadas (P02 = 2 a 4) dentro del conteo.",
              f"- {g9['nota_cant_hog_98']} Diferencia máxima en la media comunal de hogares por vivienda: "
              f"{coma(g9['n_hogares_media_con_98_max_diferencia'], 3)} ({g9['n_hogares_media_con_98_comuna_mas_afectada']}).",
              "", "Fuentes: " + " ".join(g9["fuentes"]), ""]
    L += ["## Figuras", ""] + [f"- `{f['archivo']}`: texto mínimo {coma(f['texto_minimo_pt'], 1)} pt con "
                               f"`width={f['ancho_latex']}`." for f in r["figuras"].values()]
    ruta.write_text("\n".join(L) + "\n", encoding="utf-8")


# --- 9. Interpretación automática (signo de las medias) --------------------------------------------------------------------

def _interpretar(direccion_vars: Dict[str, Dict]) -> Dict[str, str]:
    """Una oración por variable con las categorías que suben y bajan la probabilidad predicha."""
    textos = {}
    for v, d in direccion_vars.items():
        filas = sorted(d["por_grupo"], key=lambda f: -f["media"])
        lista = lambda fs: "; ".join(f"{f['grupo']} ({coma(f['media'] * 100, 1, True)})" for f in fs)
        sube = [f for f in filas if f["media"] > 0]
        baja = [f for f in filas if f["media"] < 0][::-1]
        partes = ([f"Elevan la probabilidad predicha: {lista(sube)}."] if sube else []) + \
                 ([f"La reducen: {lista(baja)}."] if baja else [])
        textos[v] = " ".join(partes) + " Media de SHAP en puntos porcentuales de probabilidad cruda, respecto del valor base."
    return textos


# --- Orquestación -------------------------------------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n-jobs", type=int, default=4, help="Hilos para entrenar (máximo recomendado 4).")
    parser.add_argument("--copiar-a", type=Path, default=None, help="Carpeta donde copiar las figuras con nombre fig_*.png.")
    parser.add_argument("--sin-cv", action="store_true", help="No calcula la estabilidad entre modelos (D15).")
    parser.add_argument("--sin-intervencional", action="store_true", help="No calcula la sensibilidad intervencional (M5).")
    parser.add_argument("--sin-censo", action="store_true", help="No lee el microdato del Censo 2017 (G9).")
    parser.add_argument("--salida", type=Path, default=RUTA_JSON)
    args = parser.parse_args()
    t_inicio = time.time()
    from datetime import datetime
    from sklearn.isotonic import IsotonicRegression
    from src.features import _construir_dataframe_unido

    modelo, (X_train, X_val, X_test, y_train, y_val, y_test) = modelo_final(args.n_jobs)
    from src.explainability import muestra_shap
    muestra = muestra_shap(X_test, n=N_MUESTRA_SHAP, random_state=RANDOM_STATE)
    t0 = time.time()
    valores, explainer = shap_de(modelo, muestra)
    print(f"[OK] SHAP de la muestra ({time.time() - t0:.0f} s)", flush=True)
    V = pd.DataFrame(valores, columns=muestra.columns, index=muestra.index)
    importancia = V.abs().mean()
    r = {"generado": datetime.now().isoformat(timespec="seconds"),
         "muestra": {"n": int(len(muestra)), "semilla": RANDOM_STATE, "n_test": int(len(X_test)),
                     "origen": "conjunto de prueba de la partición aleatoria por hogar (construir_matriz_ml)"},
         "verificacion_tabla_4_8": verificar_tabla(importancia)}
    print(f"[OK] Reproducción de la Tabla 4.8: {r['verificacion_tabla_4_8']}", flush=True)
    r["M5"] = describir_modo(explainer, modelo, muestra, valores, X_train, y_train, y_test.loc[muestra.index])
    r["importancia"] = {c: float(v) for c, v in importancia.sort_values(ascending=False).items()}

    # E2: dirección por categoría y figuras.
    top10 = importancia.sort_values(ascending=False).head(10).index.tolist()
    r_dir = direccion(V, muestra, top10)
    textos = _interpretar(r_dir)
    proba = modelo.predict_proba(muestra)[:, 1]
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(modelo.predict_proba(X_val)[:, 1], y_val)
    calibrada = iso.predict(proba)
    alto = proba >= np.quantile(proba, 0.9)
    medio = (proba >= np.quantile(proba, 0.4)) & (proba <= np.quantile(proba, 0.6))
    base = r["M5"]["valor_base"]
    perfiles = {}
    for clave, titulo, mascara, criterio in (
            ("alto", "a) Perfil típico del 10 % de mayor riesgo predicho", alto,
             "combinación más frecuente de tenencia, allegamiento, nacionalidad, tipo de vivienda y quintil en el decil "
             "de mayor probabilidad cruda; persona más cercana a la mediana de edad y escolaridad del grupo"),
            ("medio", "b) Perfil típico de riesgo intermedio (percentiles 40 a 60)", medio,
             "misma regla en las personas entre los percentiles 40 y 60 de la probabilidad cruda")):
        pos = perfil_tipico(muestra, mascara)
        perfiles[clave] = {"titulo": titulo, "criterio": criterio,
                           **explicacion_local(pos, muestra, valores, base, proba, calibrada)}
    r["E2"] = {"direccion": r_dir, "interpretacion": textos, "perfiles": perfiles,
               "calibracion_local": "isotónica ajustada con el conjunto de validación de la misma partición (aproximada)",
               "lectura_politica": ""}

    DIR_FIGURAS.mkdir(parents=True, exist_ok=True)
    figs = {}
    figs["shap_beeswarm.png"] = figura_beeswarm(V, muestra, DIR_FIGURAS / "shap_beeswarm.png")
    cuatro = [c for c in top10 if c in VARIABLES_CASEN and c != "esc_no_aplica"][:4]
    figs["shap_dependencia.png"] = figura_dependencia(V, muestra, cuatro, DIR_FIGURAS / "shap_dependencia.png")
    figs["shap_local.png"] = figura_local([(p["titulo"], p) for p in perfiles.values()], DIR_FIGURAS / "shap_local.png")
    figs["shap_dependencia_quintil_nacionalidad.png"] = figura_dependencia_extra(
        V, muestra, DIR_FIGURAS / "shap_dependencia_quintil_nacionalidad.png")
    r["figuras"] = figs
    r["E2"]["variables_dependencia"] = cuatro

    if not args.sin_intervencional:
        print("[..] Sensibilidad intervencional", flush=True)
        r["M5_sensibilidad_intervencional"] = sensibilidad_intervencional(modelo, muestra, X_train, importancia)
    if not args.sin_cv:
        print("[..] Estabilidad entre los modelos de la validación cruzada (D15)", flush=True)
        r["D15"] = estabilidad_cv(muestra, importancia, n_jobs=args.n_jobs)
    if not args.sin_censo:
        print("[..] Categorías de P01 en el microdato del Censo 2017 (G9)", flush=True)
        r["G9"] = verificar_p01()

    r["E2"]["lectura_politica"] = lectura_politica(r)
    r["segundos"] = round(time.time() - t_inicio)
    args.salida.parent.mkdir(parents=True, exist_ok=True)
    args.salida.write_text(json.dumps(a_json(r), ensure_ascii=False, indent=1), encoding="utf-8")
    escribir_md(r, args.salida.with_suffix(".md"))
    print(f"[OK] {args.salida} y {args.salida.with_suffix('.md').name} ({r['segundos']} s)")
    if args.copiar_a:
        args.copiar_a.mkdir(parents=True, exist_ok=True)
        for origen, destino in FIGURAS.items():
            shutil.copyfile(DIR_FIGURAS / origen, args.copiar_a / destino)
            print(f"[COPIA] {args.copiar_a / destino}")


def lectura_politica(r: Dict) -> str:
    """Párrafo de lectura en clave de política habitacional, armado con las cifras (sin lenguaje causal)."""
    d = r["E2"]["direccion"]

    def media(v, pred):
        filas = [f for f in d[v]["por_grupo"] if pred(f["grupo"])]
        return filas[0]["media"] if filas else float("nan")

    def pts(x):
        return coma(x * 100, 1, True)

    partes = []
    if "ten_viv" in d:
        partes.append(f"Entre las personas de la muestra, vivir en una vivienda arrendada se asocia con {pts(media('ten_viv', lambda g: g == 'Arrendada'))} "
                      f"puntos de probabilidad predicha y en una cedida con {pts(media('ten_viv', lambda g: g == 'Cedida'))}, frente a "
                      f"{pts(media('ten_viv', lambda g: g == 'Propia'))} en una propia")
    if "allega_int" in d:
        partes.append(f"el allegamiento interno suma en promedio {pts(media('allega_int', lambda g: g.lower().startswith('con')))} puntos "
                      f"y su ausencia {pts(media('allega_int', lambda g: g.lower().startswith('sin')))}")
    if "edad" in d:
        partes.append(f"los menores de 15 años reciben {pts(media('edad', lambda g: g.startswith('0 a 14')))} puntos y las personas de "
                      f"60 años o más {pts(media('edad', lambda g: g.startswith('60')))}")
    if "quintil_ingreso" in d:
        partes.append(f"el quintil 1 de ingreso suma {pts(media('quintil_ingreso', lambda g: g.startswith('Quintil 1')))} y el quintil 5 "
                      f"{pts(media('quintil_ingreso', lambda g: g.startswith('Quintil 5')))}")
    if "r1a" in d:
        partes.append(f"tener otra nacionalidad suma {pts(media('r1a', lambda g: g.lower().startswith('otro')))} puntos")
    texto = "; ".join(partes) + ". "
    texto += ("Son asociaciones que el modelo usa para predecir, no efectos de intervenir cada variable: la tenencia, "
              "el allegamiento y la nacionalidad pueden actuar como indicadores de otras condiciones del hogar. Leídas así, "
              "orientan la focalización hacia hogares arrendatarios o cedidos, con allegamiento interno, con personas menores de 15 años "
              "y de menores ingresos, que es donde el modelo concentra el riesgo; la nacionalidad sirve para priorizar apoyo y no "
              "para excluir.")
    return texto


if __name__ == "__main__":
    main()
