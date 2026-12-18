
# PMHC: predicción de hacinamiento en la Región Metropolitana

Trabajo de título (UTEM). Compara modelos predictivos para detectar hacinamiento con datos de CASEN 2017, 2022 y 2024 y del Censo 2017, explica sus predicciones con SHAP y muestra el riesgo por comuna en un tablero. PMHC es el código del proyecto.

## Variable objetivo

La variable objetivo es `hh_d_hacina_2015` de las bases CASEN (renombrada `hh_d_hacina` en el procesamiento): el componente de hacinamiento del indicador de Habitabilidad de la medición multidimensional de la pobreza. Vale 1 si el hogar tiene 2,5 o más personas por dormitorio de uso exclusivo. No equivale al hacinamiento crítico oficial (5 o más personas por dormitorio).

## Flujo del proyecto

El modelo usa solo CASEN 2017, 2022 y 2024 y el Censo 2017.

1. `src.preparar_casen` convierte las bases STATA oficiales a CSV.
2. `src.data_cleaning` limpia CASEN (esquema, rangos, imputación, filtro de la Región Metropolitana, comuna desde el estrato, quintil) y agrega el Censo 2017 por comuna en 58 variables.
3. `src.features` cruza CASEN con el Censo 2017 por el código comunal (CUT) y separa los datos por hogar.
4. `src.models`, `src.explainability` y `src.visualization` entrenan, explican y grafican; `src.agregacion_comunal` calcula el riesgo por comuna.
5. `src.exportar_modelo`, `src.exportar_dashboard` y `dashboard.build` producen el tablero HTML.
6. La evaluación de la memoria (`src.tuning`, `src.corrida_unificada`, `src.evaluacion_robusta`, los cuatro scripts de respaldo y los tres análisis adicionales) escribe en `reports/`.

El detalle de módulos, la trazabilidad memoria a repositorio y las reglas de arquitectura están en [`docs/ARQUITECTURA.md`](docs/ARQUITECTURA.md).

**Censo 2024.** Se procesaron sus tablas comunales, pero no se integraron al modelo. Ese código vive en `src/exploratorio/` y se ejecuta aparte con `python -m src.exploratorio.censo2024`; ningún módulo del flujo principal lo importa (lo verifica `tests/test_arquitectura.py`).

## Tablero

El tablero «Riesgo de hacinamiento por comuna» es un único HTML que se abre sin servidor ni internet. Se genera desde la raíz del repositorio con `python -m dashboard.build`; las fuentes están en `dashboard/src/`. Los niveles del mapa (bajo, medio, alto y muy alto) son cuartiles del riesgo predicho entre comunas, no categorías oficiales de hacinamiento.

## Modelo final

Random Forest de profundidad 6 (400 árboles, `min_samples_leaf=5`, `max_features=0,5`) sobre 68 variables: 10 de CASEN (a nivel de persona y de hogar, con `quintil_ingreso` como variable de ingreso) y 58 del contexto comunal del Censo 2017. El desbalance de clases (8,8 % de personas en hogares con hacinamiento) se trata con `class_weight="balanced"`; SMOTE se evaluó y se conserva solo como referencia comparativa, porque rindió menos en validación cruzada y no forma parte del modelo final. Los AUC-ROC de la corrida unificada son 0,804 ± 0,006 para el Random Forest y 0,801 ± 0,008 para la Regresión Logística (validación cruzada de 5 folds agrupada por hogar), y 0,803 y 0,794 al predecir 2024 con modelos entrenados con 2017 y 2022.

## Datos de entrada

El repositorio no incluye datos (están en `.gitignore`). Antes de correr `main.py`, se dejan estos archivos en `data/raw/`:

| Archivo | Origen |
|---|---|
| `CASEN/{año}/casen_{año}.csv` (2017, 2022 y 2024) | Base STATA oficial del Observatorio Social, convertida con `src.preparar_casen` |
| `2017/Censo/Microdato_Censo2017-Viviendas.csv` | Microdato de viviendas del Censo 2017 (INE) |

CASEN debe ser la base oficial completa: un CSV reducido o preprocesado no trae `folio` (hogar) ni `expr` (factor de expansión), y sin ellos no hay validación agrupada por hogar ni quintil de ingreso. Las bases verificadas son `casen_2017.dta.zip`, `casen_2022.dta` (versión original, no la «STATA_18 marzo 2024») y `casen_2024.dta`. Para convertirlas:

```bash
python -m src.preparar_casen --anio 2017 --dta ruta/casen_2017.dta.zip
python -m src.preparar_casen --anio 2022 --dta ruta/casen_2022.dta
python -m src.preparar_casen --anio 2024 --dta ruta/casen_2024.dta
```

Si falta alguna columna obligatoria (`folio`, `expr`, `ytotcorh`, `estrato`, `region`, `hh_d_hacina_2015`), la limpieza se detiene al cargar el archivo y dice cuál falta.

## Comandos

| Comando | Produce |
|---|---|
| `python -m src.preparar_casen --anio A --dta ruta` | `data/raw/CASEN/A/casen_A.csv` |
| `python main.py` (o `--sin-limpieza`) | `data/processed/*.csv`, `models/*.joblib`, `reports/figures/`, `data/output/modelo_dashboard.json`, `data/output/riesgo_comunal.csv`, `dashboard/dist/Dashboard_PMHC.html` |
| `python -m src.tuning` | `reports/tuning_resultados.json` |
| `python -m src.corrida_unificada --etapa todo ...` | `reports/corrida_unificada.json`; la etapa `sin_agrupar` actualiza además `reports/tuning_resultados_sin_agrupar.json` |
| `python -m src.evidencia_hacinamiento` | `reports/fase6/hacinamiento_critico.json` |
| `python -m src.comparar_ingreso` | `reports/fase6/ingreso_comparacion.json` |
| `python -m src.factor_expansion` | `reports/fase6/factor_expansion.json` |
| `python -m src.censo_variables` | `reports/fase6/censo_variables.csv` y `.md` |
| `python -m src.analisis_complementarios` | `reports/fase6/complementarios.json` y `.md` |
| `python -m src.shap_direccion` | `reports/fase6/shap_direccion.json` y figuras en `reports/figures/` |
| `python -m src.sensibilidad_profundidad` | `reports/fase6/sensibilidad_profundidad.json` |
| `python -m src.sensibilidad_variables [--parte vivienda]` | `reports/fase6/sensibilidad_variables.json` (sección `vivienda` con la segunda parte) |
| `python -m dashboard.build [--con-asistente]` | `dashboard/dist/Dashboard_PMHC.html` |
| `python -m src.exploratorio.censo2024` | `data/processed/censo2024_rm_matrices_comunales.csv` (no lo usa nadie) |
| `python -m pytest -q` | Pruebas automáticas |

## Corrida unificada (Fase 6)

Todas las cifras del informe final salen de una sola corrida con los mismos datos (`quintil_ingreso` como variable de ingreso) y el mismo código:

```bash
python -m src.tuning                                   # búsqueda de hiperparámetros (~70 min en 12 núcleos)
python -m src.corrida_unificada --etapa todo --cache <carpeta> --salida reports/corrida_unificada.json
python main.py --sin-limpieza                          # modelos, SHAP, exportación del modelo, riesgo comunal y tablero
```

Las etapas de `corrida_unificada` son `candidatas` (selección de la configuración con 2017 y 2022, verificada en 2024), `final`, `temporal`, `ablacion`, `hogar`, `shap` y `sin_agrupar` (referencia que muestra la filtración al separar por persona y no por hogar). El factor de expansión (`factor_expansion`) solo se usa como análisis de sensibilidad, nunca para entrenar. En el Censo, las columnas `MAT_TECHO_*` miden el material de los **muros** (P03A) y las `MAT_PAREDES_*` el del **techo** (P03B): los nombres de columna están invertidos y se conservan por compatibilidad; las etiquetas del tablero dicen lo que miden.

## Entorno

Python 3.12.10 con las versiones exactas de `requirements.txt`. Con Conda: `conda env create -f environment.yml`.

## Estructura del proyecto

```
Project-PMHC/
├── data/                 raw/ (microdatos, no versionados), processed/ y output/ (se regeneran)
├── models/               Modelos serializados (.joblib, no versionados)
├── notebooks/            Exploración inicial de CASEN
├── docs/ARQUITECTURA.md  Arquitectura, trazabilidad memoria-repositorio y reglas
├── reports/
│   ├── fase6/            Respaldos de las tablas de la memoria (JSON, CSV y MD, versionados)
│   ├── figures/          Figuras generadas
│   ├── audit_logs/       Verificación de las bases oficiales
│   └── historico/        Reportes de versiones anteriores
├── src/
│   ├── data_cleaning.py, features.py, models.py, explainability.py, visualization.py
│   ├── agregacion_comunal.py, exportar_modelo.py, exportar_dashboard.py
│   ├── tuning.py, corrida_unificada.py, evaluacion_robusta.py    Evaluación de la memoria
│   ├── analisis_complementarios.py, shap_direccion.py, sensibilidad_profundidad.py, sensibilidad_variables.py    Análisis adicionales
│   ├── evidencia_hacinamiento.py, comparar_ingreso.py, factor_expansion.py, censo_variables.py
│   └── exploratorio/     Censo 2024 y borrador de homologación (no integrado al modelo)
├── dashboard/            Fuentes (src/), build.py y tablero construido (dist/Dashboard_PMHC.html)
├── tests/                Pruebas con pytest, incluidas las reglas de arquitectura
├── environment.yml, requirements.txt
└── main.py               Orquestador del flujo principal
```
