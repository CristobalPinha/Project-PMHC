"""Exporta la sección "modelo" del dashboard (clave opcional ``modelo`` del contrato ``pmhc.dashboard/1``).

Reúne en un JSON (``data/output/modelo_dashboard.json``) todo lo que la pestaña
"Modelo y explicación" necesita: desempeño del modelo final en los dos esquemas
de validación (aleatorio por hogar y temporal, prediciendo 2024), la historia de
la filtración por hogar, curva ROC, tabla de umbrales, importancia y dependencia
SHAP, tasas observadas por categoría, correlaciones y el diccionario de
variables. ``src.exportar_dashboard`` lo incrusta en el contrato si existe.

Etiquetas de categorías
-----------------------
Las etiquetas salen de los libros de códigos oficiales de CASEN (Observatorio
Social, Ministerio de Desarrollo Social y Familia), transcritas en
``ETIQUETAS_CASEN`` año por año. :func:`revisar_codigos` compara las etiquetas de
cada código entre 2017, 2022 y 2024: si un código cambia de significado, el
descriptivo muestra esa categoría separada por año (no se recodifican los datos
del modelo) y se agrega un aviso.

Uso: python -m src.exportar_modelo [--salida ruta.json]
"""

import argparse
import json
import re
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.config import (
    DIR_CASEN_CRUDOS,
    N_MUESTRA_SHAP,
    RANDOM_STATE,
    RUTA_LR_MODELO,
    RUTA_MODELO_DASHBOARD,
    RUTA_RF_MODELO,
    RUTA_TUNING_POR_HOGAR,
    RUTA_TUNING_SIN_AGRUPAR,
)
from src.features import (
    TARGET,
    _construir_dataframe_unido,
    _separar_X_y,
    construir_matriz_ml,
    construir_matriz_ml_temporal,
    grupos_hogar,
)
from src.evaluacion_robusta import v_cramer
from src.models import LR_C, RF_PARAMS, construir_pipeline_lr, construir_random_forest
from src.tuning import umbral_por_f1

DECIMALES = 4
N_PUNTOS_ROC = 100
PASO_UMBRAL = 0.01
N_MIN_CATEGORIA = 100       # categorías con menos personas se agrupan en "Otras" en el descriptivo
N_TOP_DEPENDENCIA = 5
N_TOP_CENSO = 5

VARIABLES_CASEN = ["ten_viv", "allega_int", "allega_ext", "quintil_ingreso", "r1a", "esc", "esc_no_aplica", "edad", "v1", "v2"]
# Variables construidas en la limpieza (no vienen de un libro de códigos): no se
# grafican por categoría; el efecto de esc_no_aplica se ve en el tramo
# "Menores de 15" de la escolaridad.
DERIVADAS = ["esc_no_aplica"]
CATEGORICAS = ["ten_viv", "allega_int", "allega_ext", "r1a", "v1", "v2"]
# Variables sin orden natural (tenencia, tipo de vivienda y nacionalidad): su correlación de Spearman
# depende del orden de los códigos, así que los pares donde participan usan la V de Cramér.
NOMINALES = ["ten_viv", "r1a", "v1"]

MODELOS = {"random_forest": "Random Forest", "regresion_logistica": "Regresión Logística"}
ESQUEMAS = {"aleatorio": "Mezclando años (por hogar)", "temporal": "Prediciendo 2024"}

FUENTES_LIBROS = {
    2017: "https://observatorio.ministeriodesarrollosocial.gob.cl/storage/docs/casen/2017/Libro_de_codigos_Casen_2017.xlsx",
    2022: "https://observatorio.ministeriodesarrollosocial.gob.cl/storage/docs/casen/2022/Libro_de_codigos_Casen_2022.xlsx",
    2024: "https://observatorio.ministeriodesarrollosocial.gob.cl/storage/docs/casen/2024/Libro_de_codigos_Casen_2024.xlsx",
}

# --- Libros de códigos CASEN ------------------------------------------------------
# Transcripción literal (hojas V, R, Var MDSF y PM). En 2017 dos etiquetas vienen
# truncadas en el propio libro (v1 = 10 y v2 = 6); la comparación las acepta como
# prefijo de la etiqueta completa de 2022/2024.
_V1_2022 = {
    1: "1. Casa aislada (no pareada)",
    2: "2. Casa pareada por un lado",
    3: "3. Casa pareada por ambos lados",
    4: "4. Departamento en edificio con ascensor",
    5: "5. Departamento en edificio sin ascensor",
    6: "6. Pieza en casa antigua, en conventillo, en galpón o espacio subdividido",
    7: "7. Mediagua, mejora o vivienda de emergencia",
    8: "8. Vivienda tradicional indígena",
    9: "9. Rancho o choza",
    10: "10. Vivienda precaria de materiales reutilizados (latas, plásticos, cartones, etc.)",
}
_V2_2022 = {
    1: "1. Hormigón armado",
    2: "2. Albañilería (bloque de cemento, piedra o ladrillo)",
    3: "3. Tabique forrado por ambas caras (madera, acero, lata u otro)",
    4: "4. Tabique sin forro interior (madera u otro)",
    5: "5. Adobe, barro, quincha, pirca u otro artesanal tradicional",
    6: "6. Materiales precarios o de desecho (cartón, latas, sacos, plásticos, etc.)",
}
_R1A_2022 = {1: "1. Chile (exclusivamente)", 2: "2. Chile y otro país", 3: "3. Otro país (extranjeros)"}

ETIQUETAS_CASEN: Dict[str, Dict[int, Dict[int, str]]] = {
    "ten_viv": {
        2017: {1: "Propia", 2: "Arrendada", 3: "Cedida", 4: "Poseedor / ocupante irregular, usufructo u otro"},
        2022: {1: "Propia", 2: "Arrendada", 3: "Cedida", 4: "Poseedor / ocupante irregular, usufructo u otro"},
        2024: {1: "Propia", 2: "Arrendada", 3: "Cedida", 4: "Poseedor/ocupante irregular, usufructo u otro"},
    },
    "v1": {
        2017: {
            1: "Casa aislada (no pareada)",
            2: "Casa pareada por un lado",
            3: "Casa pareada por ambos lados",
            4: "Departamento en edificio con ascensor",
            5: "Departamento en edificio sin ascensor",
            6: "Pieza en casa antigua o conventillo",
            7: "Mediagua, mejora o vivienda de emergencia",
            8: "Vivienda tradicional indígena",
            9: "Rancho o choza",
            10: "Vivienda precaria de materiales reutilizados (latas, plástic",
        },
        2022: _V1_2022,
        2024: _V1_2022,
    },
    "v2": {
        2017: {
            1: "Hormigón armado",
            2: "Albañilería (bloque de cemento, piedra o ladrillo)",
            3: "Tabique forrado por ambas caras (madera, acero, lata u otro)",
            4: "Tabique sin forro interior (madera u otro)",
            5: "Adobe, barro, quincha, pirca u otro artesanal tradicional",
            6: "Materiales precarios o de desecho (cartón, latas, sacos, plá",
            9: "No sabe/no responde",
        },
        2022: _V2_2022,
        2024: _V2_2022,
    },
    "r1a": {
        2017: {1: "Chilena (Exclusiva)", 2: "Chilena y otra (Doble nacionalidad)", 3: "Otra nacionalidad. Especifique país"},
        2022: _R1A_2022,
        2024: _R1A_2022,
    },
    "allega_int": {
        2017: {0: "sin allegamiento interno", 1: "con allegamiento interno"},
        2022: {0: "Sin allegamiento interno", 1: "Con allegamiento interno"},
        2024: {0: "Sin allegamiento interno", 1: "Con allegamiento interno"},
    },
    "allega_ext": {
        2017: {0: "sin allegamiento externo", 1: "con allegamiento externo"},
        2022: {0: "Sin allegamiento externo", 1: "Con allegamiento externo"},
        2024: {0: "Sin allegamiento externo", 1: "Con allegamiento externo"},
    },
    # hh_d_hacina_2015 (hoja PM): "Hogar carente en hacinamiento (metodología 2015)".
    "hh_d_hacina": {
        2017: {0: "No pobre", 1: "Pobre"},
        2022: {0: "No carente", 1: "Carente"},
        2024: {0: "No carente", 1: "Carente"},
    },
}

# Códigos cuya etiqueta cambia de redacción pero no de significado (revisado a mano
# contra los libros de códigos): r1a 2017 "Chilena (Exclusiva)" equivale a 2022/2024
# "Chile (exclusivamente)", etc.; en el indicador de hacinamiento de la pobreza
# multidimensional 2017 rotula "Pobre/No pobre" lo que desde 2022 se llama
# "Carente/No carente" (misma metodología 2015).
REDACCIONES_EQUIVALENTES = {("r1a", 1), ("r1a", 2), ("r1a", 3), ("hh_d_hacina", 0), ("hh_d_hacina", 1)}

NOMBRES = {
    "ten_viv": "Tenencia de la vivienda",
    "allega_int": "Allegamiento interno",
    "allega_ext": "Allegamiento externo",
    "quintil_ingreso": "Quintil de ingreso del hogar dentro de cada año",
    "r1a": "Nacionalidad",
    "esc": "Años de escolaridad",
    "esc_no_aplica": "Escolaridad no aplica (menor de 15)",
    "edad": "Edad",
    "v1": "Tipo de vivienda",
    "v2": "Material de los muros",
    TARGET: "Hacinamiento (variable objetivo)",
}

DICCIONARIO = [
    {"clave": "ten_viv", "fuente": "CASEN", "nivel": "hogar", "tipo": "categórica",
     "descripcion": "Condición bajo la cual el hogar ocupa la vivienda: propia, arrendada, cedida, o poseedor u ocupante "
                    "irregular, usufructo u otro (variable construida por el Ministerio de Desarrollo Social)."},
    {"clave": "allega_int", "fuente": "CASEN", "nivel": "hogar", "tipo": "binaria",
     "descripcion": "Presencia de allegamiento interno: más de un núcleo familiar comparte el hogar."},
    {"clave": "allega_ext", "fuente": "CASEN", "nivel": "hogar", "tipo": "binaria",
     "descripcion": "Presencia de allegamiento externo: más de un hogar comparte la misma vivienda."},
    {"clave": "quintil_ingreso", "fuente": "Construida (CASEN)", "nivel": "hogar", "tipo": "categórica",
     "descripcion": "Quintil (1 el más bajo, 5 el más alto) del ingreso total del hogar (ytotcorh, corregido por la Cepal) "
                    "dentro de su propio año, calculado sobre hogares. Evita que la inflación entre 2017 y 2024 haga "
                    "parecer más ricos a los hogares de los años recientes. El ingreso en pesos queda fuera del modelo."},
    {"clave": "r1a", "fuente": "CASEN", "nivel": "persona", "tipo": "categórica",
     "descripcion": "Nacionalidad de la persona: chilena exclusiva, chilena y otra, u otra nacionalidad."},
    {"clave": "esc", "fuente": "CASEN", "nivel": "persona", "tipo": "numérica",
     "descripcion": "Años de escolaridad de la persona. CASEN solo la mide desde los 15 años: en menores de 15 vale 0 "
                    "y se lee junto al indicador \"escolaridad no aplica\"."},
    {"clave": "esc_no_aplica", "fuente": "Construida (CASEN)", "nivel": "persona", "tipo": "binaria",
     "descripcion": "Indicador construido en la limpieza: 1 si la persona tiene menos de 15 años, edad en que CASEN aún "
                    "no mide la escolaridad. Evita imputar años de estudio que no existen."},
    {"clave": "edad", "fuente": "CASEN", "nivel": "persona", "tipo": "numérica",
     "descripcion": "Edad de la persona en años cumplidos."},
    {"clave": "v1", "fuente": "CASEN", "nivel": "hogar", "tipo": "categórica",
     "descripcion": "Tipo de vivienda que ocupa el hogar: casa aislada o pareada, departamento, pieza, mediagua, etc."},
    {"clave": "v2", "fuente": "CASEN", "nivel": "hogar", "tipo": "categórica",
     "descripcion": "Material que predomina en los muros exteriores de la vivienda."},
    {"clave": "censo", "nombre": "Contexto comunal (Censo 2017)", "fuente": "Censo 2017", "nivel": "comuna",
     "tipo": "58 variables numéricas",
     "descripcion": "Distribución de las viviendas de la comuna según el Censo 2017: tamaño (dormitorios, hogares y "
                    "personas por vivienda), tipo, ocupación, materiales de muros, techo y piso, y origen del agua. "
                    "Todas las personas de una comuna comparten estos valores."},
    {"clave": TARGET, "fuente": "CASEN", "nivel": "hogar", "tipo": "binaria",
     "descripcion": "Hogar carente en hacinamiento según la pobreza multidimensional (metodología 2015): 2,5 o más "
                    "personas por dormitorio de uso exclusivo. Se asigna a cada integrante del hogar."},
]

# Nombres legibles de las variables comunales del Censo (src.data_cleaning.procesar_censo2017).
TEMAS_CENSO = {
    "N_VIVIENDAS": "Número de viviendas",
    "N_DORMITORIOS": "Dormitorios por vivienda",
    "N_HOGARES": "Hogares por vivienda",
    "N_PERSONAS": "Personas por vivienda",
    "TIPO_VIVIENDA": "Tipo de vivienda (P01)",
    "OCUPACION_VIVIENDA": "Ocupación de la vivienda (P02)",
    # Los nombres de columna MAT_TECHO y MAT_PAREDES están invertidos respecto del contenido (ver
    # src.data_cleaning.CENSO2017_RENOMBRE): P03A es el material de los muros exteriores y P03B el del techo.
    # Se conservan para no romper los modelos ni los CSV; las etiquetas visibles dicen lo que miden.
    "MAT_TECHO": "Material de los muros exteriores (P03A, columna MAT_TECHO)",
    "MAT_PAREDES": "Material del techo (P03B, columna MAT_PAREDES)",
    "MAT_PISO": "Material del piso (P03C)",
    "ORIGEN_AGUA": "Origen del agua (P05)",
}
ESTADISTICOS_CENSO = {
    "MEDIA": "promedio", "MEDIANA": "mediana", "STD": "desviación estándar",
    "P10": "percentil 10", "P25": "percentil 25", "P75": "percentil 75", "P90": "percentil 90",
}


def _r(x: float, d: int = DECIMALES) -> float:
    return round(float(x), d)


def _miles(n: int) -> str:
    """Entero con punto de miles (formato chileno): 21834 -> '21.834'."""
    return f"{int(n):,}".replace(",", ".")


def _pct(p: float, decimales: int = 1) -> str:
    """Porcentaje con coma decimal: 0.179 -> '17,9%'."""
    return f"{p * 100:.{decimales}f}%".replace(".", ",")


def nombre_censo(columna: str) -> str:
    """Nombre legible de una variable comunal del Censo 2017 (p. ej. ``TIPO_VIVIENDA_PROP_4``)."""
    m = re.match(r"^(.*)_PROP_(\d+)$", columna)
    if m and m.group(1) in TEMAS_CENSO:
        return f"Censo: {TEMAS_CENSO[m.group(1)]}, proporción de viviendas con código {m.group(2)}"
    for sufijo, texto in ESTADISTICOS_CENSO.items():
        base = columna[: -len(sufijo) - 1]
        if columna.endswith("_" + sufijo) and base in TEMAS_CENSO:
            return f"Censo: {TEMAS_CENSO[base]}, {texto} comunal"
    return f"Censo: {TEMAS_CENSO.get(columna, columna)}"


# --- Revisión de códigos entre años --------------------------------------------------

def _normalizar(texto: str) -> str:
    """Quita numeración inicial, tildes, mayúsculas y espacios alrededor de '/' para comparar etiquetas."""
    texto = re.sub(r"^\s*\d+\.\s*", "", texto)
    texto = unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode("ascii").lower()
    texto = re.sub(r"\s*/\s*", "/", texto)
    return re.sub(r"\s+", " ", texto).strip()


def etiqueta_limpia(texto: str) -> str:
    """Etiqueta para mostrar: sin la numeración '1. ' del libro de códigos y con mayúscula inicial."""
    texto = re.sub(r"^\s*\d+\.\s*", "", texto).strip()
    return texto[:1].upper() + texto[1:]


def _equivalentes(a: str, b: str) -> bool:
    na, nb = _normalizar(a), _normalizar(b)
    if na == nb:
        return True
    # Etiquetas truncadas en el libro 2017: se aceptan como prefijo de la completa.
    corta, larga = sorted((na, nb), key=len)
    return len(corta) >= 20 and larga.startswith(corta)


def grupos_de_codigo(variable: str, codigo: int, etiquetas=None) -> List[Dict]:
    """Agrupa los años en que un código tiene el mismo significado.

    Devuelve una lista de ``{"anios": [...], "etiqueta": str}``: un solo elemento si
    el código significa lo mismo en todos los años donde existe, o varios si cambia.
    La etiqueta mostrada es la del año más reciente del grupo (las truncadas son de 2017).
    """
    etiquetas = etiquetas or ETIQUETAS_CASEN
    por_anio = {a: e[codigo] for a, e in etiquetas[variable].items() if codigo in e}
    grupos: List[Dict] = []
    for anio in sorted(por_anio):
        texto = por_anio[anio]
        for g in grupos:
            if (variable, codigo) in REDACCIONES_EQUIVALENTES or _equivalentes(g["_texto"], texto):
                g["anios"].append(anio)
                g["_texto"] = texto          # prevalece la redacción del año más reciente
                break
        else:
            grupos.append({"anios": [anio], "_texto": texto})
    return [{"anios": g["anios"], "etiqueta": etiqueta_limpia(g["_texto"])} for g in grupos]


def revisar_codigos(etiquetas=None) -> Dict[str, List[Dict]]:
    """Códigos que cambian de significado entre años: ``{variable: [{codigo, grupos}]}``."""
    etiquetas = etiquetas or ETIQUETAS_CASEN
    cambios: Dict[str, List[Dict]] = {}
    for variable, por_anio in etiquetas.items():
        codigos = sorted({c for e in por_anio.values() for c in e})
        for codigo in codigos:
            grupos = grupos_de_codigo(variable, codigo, etiquetas)
            if len(grupos) > 1:
                cambios.setdefault(variable, []).append({"codigo": codigo, "grupos": grupos})
    return cambios


def _texto_anios(anios: Sequence[int]) -> str:
    anios = [str(a) for a in anios]
    return anios[0] if len(anios) == 1 else ", ".join(anios[:-1]) + " y " + anios[-1]


# --- Tramos y categorías ------------------------------------------------------------

TRAMOS_EDAD = [(0, 14, "0 a 14 años"), (15, 29, "15 a 29 años"), (30, 44, "30 a 44 años"),
               (45, 59, "45 a 59 años"), (60, 200, "60 años o más")]
TRAMOS_ESC = [(0, 8, "0 a 8 años"), (9, 12, "9 a 12 años"), (13, 16, "13 a 16 años"), (17, 99, "17 años o más")]
ETIQUETA_ESC_IMPUTADA = "Menores de 15 años (escolaridad no aplica)"
ETIQUETAS_QUINTIL = ["Quintil 1 (menor ingreso)", "Quintil 2", "Quintil 3", "Quintil 4", "Quintil 5 (mayor ingreso)"]


def quintil_ingreso(ingreso: pd.Series, anio: pd.Series, hogar: pd.Series) -> pd.Series:
    """Quintil (1 a 5) del ingreso total del hogar dentro de su año.

    Los quintiles se calculan sobre hogares (no personas) y por año, porque el
    ingreso está en pesos nominales de cada año: mezclar años sin deflactar
    pondría a casi todos los hogares de 2017 en los quintiles bajos.
    """
    tabla = pd.DataFrame({"y": ingreso, "anio": anio, "hogar": hogar})
    hogares = tabla.drop_duplicates(["anio", "hogar"])
    q = hogares.groupby("anio")["y"].transform(
        lambda s: pd.qcut(s.rank(method="first"), 5, labels=False) + 1)
    mapa = dict(zip(zip(hogares["anio"], hogares["hogar"]), q.astype(int)))
    return pd.Series([mapa[k] for k in zip(tabla["anio"], tabla["hogar"])], index=ingreso.index)


def _tramo(valor: float, tramos) -> Optional[str]:
    for desde, hasta, etiqueta in tramos:
        if desde <= valor <= hasta:
            return etiqueta
    return None


def _categorias(variable: str, valores: pd.Series, anios: pd.Series, objetivo: pd.Series,
                n_min: int = N_MIN_CATEGORIA, usar_shap: bool = False) -> List[Dict]:
    """Tasa (o SHAP medio) por categoría del libro de códigos, separando códigos que cambian de significado."""
    filas = []
    for codigo in sorted(int(c) for c in valores.dropna().unique()):
        grupos = grupos_de_codigo(variable, codigo) if codigo in {
            c for e in ETIQUETAS_CASEN[variable].values() for c in e} else []
        if not grupos:
            grupos = [{"anios": sorted(int(a) for a in anios.unique()), "etiqueta": f"Código {codigo} (sin etiqueta en el libro)"}]
        for g in grupos:
            if len(grupos) > 1:
                # El código cambia de significado: una fila por cada versión, solo con sus años.
                mascara = (valores == codigo) & anios.isin(g["anios"])
                etiqueta = f"{g['etiqueta']} ({_texto_anios(g['anios'])})"
            else:
                mascara = valores == codigo
                etiqueta = g["etiqueta"]
            n = int(mascara.sum())
            if n == 0:
                continue
            fila = {"etiqueta": etiqueta, "codigo": codigo, "n": n, "_valor": float(objetivo[mascara].mean())}
            if len(grupos) > 1:
                fila["anios"] = g["anios"]
            filas.append(fila)

    # Categorías con muy pocas personas: se agrupan para no mostrar tasas de puro ruido.
    pequenas = [f for f in filas if f["n"] < n_min]
    if len(pequenas) >= 1 and n_min > 0:
        filas = [f for f in filas if f["n"] >= n_min]
        n = sum(f["n"] for f in pequenas)
        valor = sum(f["_valor"] * f["n"] for f in pequenas) / n
        filas.append({"etiqueta": f"Otras (menos de {n_min} personas cada una)", "codigo": None, "n": n,
                      "_valor": valor, "detalle": [f["etiqueta"] for f in pequenas],
                      "codigos": [f["codigo"] for f in pequenas]})

    clave = "shap_medio" if usar_shap else "tasa"
    salida = []
    for f in filas:
        f = dict(f)
        f[clave] = _r(f.pop("_valor"), 5 if usar_shap else DECIMALES)
        salida.append(f)
    return salida


def _tramos_numericos(etiquetas: pd.Series, orden: Sequence[str], objetivo: pd.Series, usar_shap: bool = False) -> List[Dict]:
    clave = "shap_medio" if usar_shap else "tasa"
    salida = []
    for etiqueta in orden:
        mascara = etiquetas == etiqueta
        n = int(mascara.sum())
        if n:
            salida.append({"etiqueta": etiqueta, clave: _r(objetivo[mascara].mean(), 5 if usar_shap else DECIMALES), "n": n})
    return salida


def _etiquetas_tramo(variable: str, X: pd.DataFrame, contexto: pd.DataFrame) -> Tuple[pd.Series, List[str]]:
    """Etiqueta de tramo por fila para las variables numéricas (ingreso, escolaridad, edad)."""
    if variable == "quintil_ingreso":
        # El quintil del hogar dentro de su año ya viene en la matriz (src.data_cleaning.agregar_ingreso_relativo).
        q = contexto["quintil"] if "quintil" in contexto else X["quintil_ingreso"]
        return q.map(lambda i: ETIQUETAS_QUINTIL[int(i) - 1]), ETIQUETAS_QUINTIL
    if variable == "edad":
        return X["edad"].map(lambda v: _tramo(v, TRAMOS_EDAD)), [t[2] for t in TRAMOS_EDAD]
    if variable == "esc":
        etiquetas = X["esc"].map(lambda v: _tramo(v, TRAMOS_ESC))
        etiquetas[X["edad"] < 15] = ETIQUETA_ESC_IMPUTADA
        return etiquetas, [t[2] for t in TRAMOS_ESC] + [ETIQUETA_ESC_IMPUTADA]
    raise ValueError(f"Variable sin tramos: {variable}")


# --- Secciones ------------------------------------------------------------------------

def construir_descriptivo(X: pd.DataFrame, y: pd.Series, contexto: pd.DataFrame) -> List[Dict]:
    """Tasa observada de hacinamiento (personas, todos los años) por categoría o tramo."""
    salida = []
    for variable in ["ten_viv", "allega_int", "allega_ext", "v1", "v2", "r1a"]:
        salida.append({"clave": variable, "nombre": NOMBRES[variable],
                       "categorias": _categorias(variable, X[variable], contexto["anio"], y)})

    etiquetas, orden = _etiquetas_tramo("quintil_ingreso", X, contexto)
    salida.append({"clave": "ingreso", "nombre": NOMBRES["quintil_ingreso"],
                   "categorias": _tramos_numericos(etiquetas, orden, y)})

    # Escolaridad solo desde los 15 años: bajo esa edad CASEN no la mide (esc_no_aplica = 1).
    adultos = X["edad"] >= 15
    etiquetas, orden = _etiquetas_tramo("esc", X[adultos], contexto[adultos])
    salida.append({"clave": "esc", "nombre": "Años de escolaridad (personas de 15 años o más)",
                   "categorias": _tramos_numericos(etiquetas, orden[:-1], y[adultos])})

    etiquetas, orden = _etiquetas_tramo("edad", X, contexto)
    salida.append({"clave": "edad", "nombre": NOMBRES["edad"], "categorias": _tramos_numericos(etiquetas, orden, y)})
    return salida


def construir_shap(shap_values: np.ndarray, X_muestra: pd.DataFrame, contexto: pd.DataFrame) -> Tuple[List[Dict], List[Dict]]:
    """Importancia media |SHAP| (9 CASEN + Censo agregado) y dependencia por tramo de las 5 CASEN más importantes."""
    shap_df = pd.DataFrame(shap_values, columns=X_muestra.columns, index=X_muestra.index)
    importancia = shap_df.abs().mean()

    casen = [{"clave": c, "nombre": NOMBRES[c], "importancia": _r(importancia[c], 5), "grupo": "casen"}
             for c in VARIABLES_CASEN]
    censo_cols = [c for c in X_muestra.columns if c not in VARIABLES_CASEN]
    top_censo = importancia[censo_cols].sort_values(ascending=False).head(N_TOP_CENSO)
    censo = {"clave": "censo", "nombre": f"Contexto comunal (Censo 2017, {len(censo_cols)} variables)",
             "importancia": _r(importancia[censo_cols].sum(), 5), "grupo": "censo",
             "detalle": [{"clave": c, "nombre": nombre_censo(c), "importancia": _r(v, 5)} for c, v in top_censo.items()]}
    importancias = sorted(casen + [censo], key=lambda d: d["importancia"], reverse=True)

    dependencia = []
    candidatas = [d for d in casen if d["clave"] not in DERIVADAS]
    for d in sorted(candidatas, key=lambda d: d["importancia"], reverse=True)[:N_TOP_DEPENDENCIA]:
        v = d["clave"]
        if v in CATEGORICAS:
            tramos = _categorias(v, X_muestra[v], contexto["anio"], shap_df[v], n_min=30, usar_shap=True)
        else:
            etiquetas, orden = _etiquetas_tramo(v, X_muestra, contexto)
            tramos = _tramos_numericos(etiquetas, orden, shap_df[v], usar_shap=True)
        dependencia.append({"clave": v, "nombre": d["nombre"], "tramos": tramos})
    return importancias, dependencia


def _para_asociacion(clave: str, X: pd.DataFrame) -> pd.Series:
    """Variable lista para la V de Cramér: las numéricas continuas (edad, escolaridad) se agrupan en tramos."""
    if clave == "edad":
        return X["edad"].map(lambda v: _tramo(v, TRAMOS_EDAD))
    if clave == "esc":
        return X["esc"].map(lambda v: _tramo(v, TRAMOS_ESC)).where(X["edad"] >= 15)
    return X[clave]


def construir_correlacion(X: pd.DataFrame, y: pd.Series) -> Dict:
    """Matriz de asociación entre las variables de CASEN y el hacinamiento.

    Pares con alguna variable nominal (tenencia, tipo de vivienda, nacionalidad): V de Cramér
    (0 a 1, sin signo; la edad y la escolaridad se agrupan en tramos). Resto de los pares:
    correlación de Spearman (-1 a 1). ``tipos`` indica el método de cada celda ("s" o "v").
    """
    # Las variables derivadas (esc_no_aplica = edad < 15) quedan fuera: repetirían la edad en el mapa de calor.
    originales = [c for c in VARIABLES_CASEN if c not in DERIVADAS]
    claves = originales + [TARGET]
    datos = X[originales].astype(float).assign(**{TARGET: y.astype(float)})
    # Bajo los 15 años la escolaridad no aplica (el modelo recibe 0 más esc_no_aplica = 1): en la
    # asociación esos ceros se leerían como "cero años de estudio", así que se excluyen. pandas
    # calcula la correlación con los pares completos, por lo que escolaridad usa solo a los 15 o más.
    datos.loc[X["edad"] < 15, "esc"] = np.nan
    spearman = datos.corr(method="spearman").loc[claves, claves].to_numpy()
    categorias = {c: _para_asociacion(c, X) for c in originales}
    categorias[TARGET] = y.astype(int)
    n = len(claves)
    matriz = np.zeros((n, n))
    tipos = [["s"] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i == j:
                matriz[i, j] = 1.0
            elif claves[i] in NOMINALES or claves[j] in NOMINALES:
                tipos[i][j] = "v"
                matriz[i, j] = matriz[j, i] if j < i else v_cramer(categorias[claves[i]], categorias[claves[j]])
            else:
                matriz[i, j] = (spearman[i, j] + spearman[j, i]) / 2
    matriz = np.round(matriz, 3)
    return {"metodo": "mixto", "claves": claves, "nombres": [NOMBRES[c] for c in claves],
            "matriz": matriz.tolist(), "tipos": tipos, "nominales": NOMINALES,
            "metodos": {"s": "Correlación de Spearman (-1 a 1)", "v": "V de Cramér (0 a 1, sin signo)"}}


def curva_roc(y: np.ndarray, proba: np.ndarray, n_puntos: int = N_PUNTOS_ROC) -> Dict:
    """Curva ROC reducida a ~``n_puntos`` puntos reales de la curva (incluye (0,0) y (1,1))."""
    fpr, tpr, _ = roc_curve(y, proba)
    if fpr[0] != 0 or tpr[0] != 0:
        fpr, tpr = np.r_[0.0, fpr], np.r_[0.0, tpr]
    idx = np.unique(np.round(np.linspace(0, len(fpr) - 1, min(n_puntos, len(fpr)))).astype(int))
    return {"fpr": [_r(v) for v in fpr[idx]], "tpr": [_r(v) for v in tpr[idx]], "auc": _r(roc_auc_score(y, proba))}


def tabla_umbrales(y: np.ndarray, proba: np.ndarray, paso: float = PASO_UMBRAL) -> List[Dict]:
    """Matriz de confusión para cada umbral de 0 a 1 (101 filas con paso 0,01)."""
    y = np.asarray(y).astype(int)
    filas = []
    for umbral in np.round(np.arange(0, 1 + paso / 2, paso), 2):
        pred = proba >= umbral
        filas.append({"umbral": float(umbral),
                      "vp": int(np.sum(pred & (y == 1))), "fp": int(np.sum(pred & (y == 0))),
                      "fn": int(np.sum(~pred & (y == 1))), "vn": int(np.sum(~pred & (y == 0)))})
    return filas


def metricas(y: np.ndarray, proba: np.ndarray, umbral: float = 0.5) -> Dict:
    pred = (proba >= umbral).astype(int)
    return {"auc_roc": _r(roc_auc_score(y, proba)), "average_precision": _r(average_precision_score(y, proba)),
            "f1": _r(f1_score(y, pred)), "precision": _r(precision_score(y, pred, zero_division=0)),
            "recall": _r(recall_score(y, pred)), "umbral": umbral}


def construir_validacion(ruta_sin_agrupar: Path = RUTA_TUNING_SIN_AGRUPAR,
                         ruta_por_hogar: Path = RUTA_TUNING_POR_HOGAR) -> Tuple[List[Dict], List[str]]:
    """AUC-ROC en test del Random Forest final (profundidad 6, class_weight) según cómo se separó la muestra.

    La cifra por persona sale de ``src.corrida_unificada`` (etapa ``sin_agrupar``, clave ``rf_final_sin_agrupar``);
    las otras dos, de ``src.tuning`` (modelo ``random_forest``, que es el final).
    """
    entradas = [
        (ruta_sin_agrupar, "aleatorio", "rf_final_sin_agrupar", "Por persona, sin agrupar hogares",
         "Personas de un mismo hogar repartidas entre entrenamiento y prueba: el modelo puede reconocer el hogar."),
        (ruta_por_hogar, "aleatorio", "random_forest", "Por hogar",
         "Todas las personas de un hogar quedan en el mismo conjunto, mezclando 2017, 2022 y 2024."),
        (ruta_por_hogar, "temporal", "random_forest", "Por hogar, prediciendo 2024",
         "Entrenado con 2017 y 2022, evaluado en 2024, un año que el modelo nunca vio."),
    ]
    salida, avisos = [], []
    for ruta, esquema, clave_modelo, evaluacion, nota in entradas:
        try:
            datos = json.loads(Path(ruta).read_text(encoding="utf-8"))
            auc = datos[esquema]["modelos"][clave_modelo]["evaluacion"]["auc_roc"]
        except (FileNotFoundError, KeyError, json.JSONDecodeError) as error:
            avisos.append(f"No se pudo leer el AUC de '{evaluacion}' desde {Path(ruta).name} ({error}); "
                          "corre python -m src.tuning y python -m src.corrida_unificada --etapa sin_agrupar.")
            continue
        salida.append({"evaluacion": evaluacion, "auc_roc": _r(auc), "nota": nota})
    return salida, avisos


def contar_objetivo_imputado(dir_crudos: Path = DIR_CASEN_CRUDOS, anios=(2017, 2022, 2024)) -> Optional[Dict[int, int]]:
    """Personas de la RM sin dato de hacinamiento en el CASEN crudo (la limpieza las excluye). None si no hay crudos."""
    conteo = {}
    for anio in anios:
        ruta = Path(dir_crudos) / str(anio) / f"casen_{anio}.csv"
        if not ruta.exists():
            return None
        d = pd.read_csv(ruta, usecols=["region", "hh_d_hacina_2015"])
        conteo[anio] = int(d.loc[d["region"] == 13, "hh_d_hacina_2015"].isna().sum())
    return conteo


# --- Modelos ----------------------------------------------------------------------------

def _modelo_guardado(ruta: Path, columnas: Sequence[str]):
    """Carga un modelo de ``models/`` si existe y fue entrenado con las mismas columnas."""
    if not Path(ruta).exists():
        return None
    modelo = joblib.load(ruta)
    if list(getattr(modelo, "feature_names_in_", [])) != list(columnas):
        print(f"[ADVERTENCIA] {Path(ruta).name} no coincide con las variables actuales: se reentrena.")
        return None
    return modelo


def _entrenar(X_train, y_train) -> Dict[str, object]:
    t0 = time.time()
    modelos = {"random_forest": construir_random_forest().fit(X_train, y_train),
               "regresion_logistica": construir_pipeline_lr().fit(X_train, y_train)}
    print(f"[OK] Modelos entrenados ({time.time() - t0:.0f} s)")
    return modelos


# --- Exportación --------------------------------------------------------------------------

def construir_modelo(modelos: Optional[Dict[str, object]] = None,
                     shap_precalculado: Optional[Tuple[np.ndarray, pd.DataFrame]] = None,
                     revisar_crudos: bool = True,
                     generado: Optional[str] = None) -> Dict:
    """Arma la sección ``modelo`` completa.

    ``modelos``: modelos ya entrenados sobre el split aleatorio por hogar (claves
    ``random_forest`` y ``logistic_regression`` o ``regresion_logistica``); si no
    se entregan, se cargan de ``models/`` o se entrenan. ``shap_precalculado``:
    ``(shap_values, X_muestra)`` si ya se calculó SHAP sobre la muestra del test.
    """
    t0 = time.time()
    avisos: List[str] = []

    # Datos completos (mismas filas que usa el modelo) con año y hogar de cada persona.
    df = _construir_dataframe_unido()
    X, y = _separar_X_y(df)
    contexto = pd.DataFrame({"anio": df.loc[X.index, "anio"].astype(int), "grupo": grupos_hogar(df).loc[X.index]})
    contexto["quintil"] = X["quintil_ingreso"]

    # Esquema aleatorio por hogar (el de los modelos guardados) y temporal.
    X_train, X_val, X_test, y_train, y_val, y_test = construir_matriz_ml(aplicar_smote=False)
    Xt_train, Xt_val, Xt_test, yt_train, yt_val, yt_test = construir_matriz_ml_temporal(aplicar_smote=False)

    if modelos is not None:
        aleatorio = {"random_forest": modelos["random_forest"],
                     "regresion_logistica": modelos.get("regresion_logistica", modelos.get("logistic_regression"))}
    else:
        aleatorio = {"random_forest": _modelo_guardado(RUTA_RF_MODELO, X_train.columns),
                     "regresion_logistica": _modelo_guardado(RUTA_LR_MODELO, X_train.columns)}
        if any(m is None for m in aleatorio.values()):
            aleatorio = _entrenar(X_train, y_train)
        else:
            print("[OK] Modelos del split aleatorio cargados desde models/")
    temporal = _entrenar(Xt_train, yt_train)

    esquemas = {"aleatorio": (aleatorio, X_val, y_val, X_test, y_test),
                "temporal": (temporal, Xt_val, yt_val, Xt_test, yt_test)}
    proba = {e: {m: mods[m].predict_proba(Xte)[:, 1] for m in MODELOS} for e, (mods, _, _, Xte, _) in esquemas.items()}

    desempeno = []
    for modelo, nombre in MODELOS.items():
        for esquema, etiqueta in ESQUEMAS.items():
            y_esq = np.asarray(esquemas[esquema][4])
            desempeno.append({"modelo": modelo, "nombre": nombre, "esquema": esquema, "etiqueta_esquema": etiqueta,
                              **metricas(y_esq, proba[esquema][modelo]),
                              "n_test": int(len(y_esq)), "positivos_test": int(y_esq.sum())})

    y_test_arr = np.asarray(y_test)
    roc = {m: curva_roc(y_test_arr, proba["aleatorio"][m]) for m in MODELOS}
    umbrales = {m: tabla_umbrales(y_test_arr, proba["aleatorio"][m]) for m in MODELOS}
    umbral_val = {m: _r(umbral_por_f1(y_val, aleatorio[m].predict_proba(X_val)[:, 1])) for m in MODELOS}

    validacion, avisos_val = construir_validacion()
    avisos += avisos_val

    # SHAP del Random Forest en una muestra del test aleatorio.
    if shap_precalculado is None:
        from src.explainability import calcular_shap, muestra_shap
        X_muestra = muestra_shap(X_test)
        t_shap = time.time()
        shap_values, _ = calcular_shap(aleatorio["random_forest"], X_muestra)
        print(f"[OK] SHAP sobre {len(X_muestra)} filas ({time.time() - t_shap:.0f} s)")
    else:
        shap_values, X_muestra = shap_precalculado
    shap_importancia, shap_dependencia = construir_shap(np.asarray(shap_values), X_muestra, contexto.loc[X_muestra.index])

    # Prevalencia por año.
    prevalencia_anio = []
    for anio, g in contexto.groupby("anio"):
        prevalencia_anio.append({"anio": int(anio), "tasa": _r(y.loc[g.index].mean()),
                                 "personas": int(len(g)), "hogares": int(g["grupo"].nunique())})

    avisos += construir_avisos(X, contexto, revisar_crudos=revisar_crudos, n_shap=len(X_muestra), n_test=len(X_test))

    params_rf = {k: v for k, v in RF_PARAMS.items() if k not in ("random_state", "n_jobs")}
    variables = [{**d, "nombre": d.get("nombre", NOMBRES.get(d["clave"]))} for d in DICCIONARIO]
    variables = [{k: d[k] for k in ("clave", "nombre", "fuente", "nivel", "tipo", "descripcion")} for d in variables]

    seccion = {
        "generado": generado or datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "configuracion": {
            "random_forest": params_rf,
            "regresion_logistica": {"C": LR_C, "class_weight": "balanced"},
            "validacion": "Split por hogar 70/15/15; CV StratifiedGroupKFold k=5",
        },
        "datos": {"personas": int(len(X)), "hogares": int(contexto["grupo"].nunique()), "variables": int(X.shape[1]),
                  "prevalencia": _r(y.mean()), "n_test": int(len(y_test)), "positivos_test": int(y_test_arr.sum()),
                  "n_muestra_shap": int(len(X_muestra))},
        "prevalencia_anio": prevalencia_anio,
        "variables": variables,
        "desempeno": desempeno,
        "validacion": validacion,
        "roc": roc,
        "umbrales": umbrales,
        "umbral_validacion": umbral_val,
        "shap_importancia": shap_importancia,
        "shap_dependencia": shap_dependencia,
        "descriptivo": construir_descriptivo(X, y, contexto),
        "correlacion": construir_correlacion(X, y),
        "fuentes_etiquetas": [{"anio": a, "url": u} for a, u in FUENTES_LIBROS.items()],
        "avisos": avisos,
    }
    print(f"[OK] Sección 'modelo' construida ({time.time() - t0:.0f} s)")
    return seccion


def construir_avisos(X: pd.DataFrame, contexto: pd.DataFrame, revisar_crudos: bool = True,
                     n_shap: int = N_MUESTRA_SHAP, n_test: int = 0) -> List[str]:
    """Avisos de datos: consistencia de códigos entre años, imputaciones y advertencias de lectura."""
    avisos = []
    variables = ", ".join(v for v in ETIQUETAS_CASEN)
    cambios = revisar_codigos()
    if not cambios:
        avisos.append(f"Según los libros de códigos CASEN 2017, 2022 y 2024, los códigos de {variables} "
                      "significan lo mismo en los tres años.")
    else:
        detalles = []
        for variable, lista in cambios.items():
            for c in lista:
                versiones = "; en ".join(f"{_texto_anios(g['anios'])} es '{g['etiqueta']}'" for g in c["grupos"])
                detalles.append(f"{variable} = {c['codigo']}: en {versiones}")
        sin_cambio = [v for v in ETIQUETAS_CASEN if v not in cambios]
        avisos.append("Libros de códigos CASEN: los códigos de " + ", ".join(sin_cambio) + " significan lo mismo en "
                      "2017, 2022 y 2024 (solo cambia la redacción). Cambian de significado: " + " | ".join(detalles)
                      + ". El modelo usa el código tal cual; en el descriptivo esas categorías se muestran por año.")

    # Códigos presentes en los datos que solo existen en algunos años o que son "no sabe/no responde".
    for variable in ("v1", "v2"):
        for codigo, n in X[variable].value_counts().sort_index().items():
            por_anio = {a: e.get(int(codigo)) for a, e in ETIQUETAS_CASEN[variable].items()}
            textos = [t for t in por_anio.values() if t]
            if textos and _normalizar(textos[0]).startswith("no sabe"):
                anios = sorted(contexto.loc[X[variable] == codigo, "anio"].unique())
                avisos.append(f"{NOMBRES[variable]} ({variable}) = {int(codigo)} es 'No sabe/no responde' "
                              f"({int(n)} personas, {_texto_anios(anios)}); el modelo lo trata como un valor más de la escala.")

    menores = X["esc_no_aplica"] == 1 if "esc_no_aplica" in X else X["edad"] < 15
    if menores.any():
        avisos.append(f"Escolaridad (esc): CASEN solo la mide desde los 15 años. En las {_miles(menores.sum())} personas "
                      f"menores de 15 ({_pct(menores.mean())} de la muestra) no se imputa: esc vale 0 y el indicador "
                      "esc_no_aplica vale 1. El descriptivo de escolaridad considera solo a personas de 15 años o más.")

    if revisar_crudos:
        conteo = contar_objetivo_imputado()
        if conteo and sum(conteo.values()):
            detalle = ", ".join(f"{n} en {a}" for a, n in conteo.items())
            avisos.append(f"Hacinamiento (variable objetivo): {sum(conteo.values())} personas de la RM no tienen dato en "
                          f"CASEN ({detalle}) y se excluyeron del análisis (la variable objetivo no se imputa).")

    avisos.append("Al modelo entra el quintil del ingreso del hogar (quintil_ingreso) dentro de su año, calculado sobre hogares "
                  "a partir del ingreso total del hogar (ytotcorh): así la inflación entre 2017 y 2024 no distorsiona la "
                  "comparación entre años. El ingreso en pesos nominales no es una variable del modelo.")
    avisos.append("Las tasas son de personas encuestadas, sin factor de expansión: describen la muestra, no la población.")
    avisos.append("En tenencia, tipo de vivienda y nacionalidad los códigos no tienen orden natural, así que la asociación de "
                  "los pares donde participan se mide con la V de Cramér (0 a 1, sin signo; la edad y la escolaridad se agrupan "
                  "en tramos). En los demás pares se usa la correlación de Spearman (-1 a 1). Los dos tipos de valor no son "
                  "directamente comparables.")
    avisos.append("La asociación de la escolaridad se calcula solo con personas de 15 años o más, porque "
                  "bajo esa edad CASEN no la mide.")
    if n_test:
        avisos.append(f"SHAP se calculó sobre una muestra aleatoria de {_miles(n_shap)} de las {_miles(n_test)} personas "
                      "del conjunto de prueba (random_state 42).")
    return avisos


def exportar_modelo(ruta_salida: Path = RUTA_MODELO_DASHBOARD, **kwargs) -> Dict:
    """Construye la sección ``modelo`` y la guarda en ``ruta_salida`` (JSON compacto)."""
    seccion = construir_modelo(**kwargs)
    ruta_salida = Path(ruta_salida)
    ruta_salida.parent.mkdir(parents=True, exist_ok=True)
    ruta_salida.write_text(json.dumps(seccion, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    for aviso in seccion["avisos"]:
        print(f"[AVISO] {aviso}")
    print(f"[OK] Guardado: {ruta_salida} ({ruta_salida.stat().st_size / 1024:.0f} KB)")
    return seccion


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--salida", type=Path, default=RUTA_MODELO_DASHBOARD)
    parser.add_argument("--sin-crudos", action="store_true", help="No lee los CASEN crudos para contar el objetivo imputado.")
    args = parser.parse_args()
    exportar_modelo(args.salida, revisar_crudos=not args.sin_crudos)


if __name__ == "__main__":
    main()
