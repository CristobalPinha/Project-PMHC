"""Configuración central del proyecto PMHC: rutas, años y llave comunal.

Todo el proyecto se indexa por el código comunal CUT (columna ``comuna``),
de modo que una fuente nueva (otro censo, SINIM, MINVU) se integra con solo
entregar una tabla con esa misma llave. Los módulos existentes conservan sus
propias constantes; los módulos nuevos leen desde aquí.
"""

from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent

# --- Datos -----------------------------------------------------------------
DIR_PROCESADOS = RAIZ / "data" / "processed"
DIR_OUTPUT = RAIZ / "data" / "output"
DIR_MODELOS = RAIZ / "models"

RUTA_RIESGO_COMUNAL = DIR_OUTPUT / "riesgo_comunal.csv"
RUTA_PREDICCIONES_OOF = DIR_OUTPUT / "predicciones_oof.csv"

# --- Dominio ---------------------------------------------------------------
ANIOS_CASEN = (2017, 2022, 2024)
LLAVE_COMUNA = "comuna"          # código CUT de 5 dígitos
CODIGO_REGION_RM = 13
N_COMUNAS_RM = 52
RANDOM_STATE = 42

# --- Dashboard -------------------------------------------------------------
DIR_DASHBOARD = RAIZ / "dashboard"
RUTA_GEOMETRIA_COMUNAL = DIR_DASHBOARD / "data" / "comunas_rm.geojson"
RUTA_DASHBOARD_HTML = DIR_DASHBOARD / "dist" / "Dashboard_PMHC.html"

NIVEL_CONFIANZA = 0.95
# Bajo este número de personas encuestadas la cifra comunal se marca como de
# baja precisión en el dashboard (San Pedro y Alhué quedan bajo el umbral).
N_MINIMO_CONFIABLE = 200
