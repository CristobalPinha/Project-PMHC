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
# Sección "modelo" del dashboard (src.exportar_modelo); exportar_dashboard la incrusta si existe.
RUTA_MODELO_DASHBOARD = DIR_OUTPUT / "modelo_dashboard.json"
RUTA_RF_MODELO = DIR_MODELOS / "rf_model.joblib"
RUTA_LR_MODELO = DIR_MODELOS / "lr_model.joblib"
DIR_CASEN_CRUDOS = RAIZ / "data" / "raw" / "CASEN"

# --- Reportes del tuning (src.tuning) ----------------------------------------
DIR_REPORTES = RAIZ / "reports"
RUTA_TUNING_POR_HOGAR = DIR_REPORTES / "tuning_resultados.json"
RUTA_TUNING_SIN_AGRUPAR = DIR_REPORTES / "tuning_resultados_sin_agrupar.json"
# Salidas de los scripts de respaldo de la memoria (tablas 3.2, 3.4, 3.5 y Anexo A).
DIR_FASE6 = DIR_REPORTES / "fase6"

# --- Explicabilidad -----------------------------------------------------------
# SHAP (TreeExplainer) sobre todo el test (~18 mil filas) tarda ~26 min; con una
# muestra aleatoria de 3000 filas la importancia media |SHAP| es estable y tarda
# unos 4 min. La misma muestra se usa en las figuras y en el dashboard.
N_MUESTRA_SHAP = 3000

# --- Variable objetivo -----------------------------------------------------
# ``hh_d_hacina`` vale 1 cuando el hogar tiene 2,5 o más personas por dormitorio.
# Origen: indicador "Hogar carente en hacinamiento" (hh_d_hacina) de la pobreza
# multidimensional de CASEN. El hacinamiento crítico oficial es de 5 o más
# personas por dormitorio (categoría 4 de ind_hacina) y NO es esta variable.
UMBRAL_HACINAMIENTO = 2.5
UMBRAL_HACINAMIENTO_CRITICO_OFICIAL = 5.0
NOMBRE_OBJETIVO = "hacinamiento"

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
