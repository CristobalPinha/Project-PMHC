
# PMHC: predicción de hacinamiento en la Región Metropolitana

Trabajo de título (UTEM). Compara modelos predictivos para detectar hacinamiento con datos de CASEN 2017, 2022 y 2024 y del Censo 2017, explica sus predicciones con SHAP y muestra el riesgo por comuna en un tablero. PMHC es el código del proyecto.

## Variable objetivo

**Hacinamiento:** hogares con 2,5 o más personas por dormitorio de uso exclusivo, según el indicador de carencia de hacinamiento de la pobreza multidimensional de CASEN (variable `hh_d_hacina`). No equivale al umbral oficial de 5 o más personas por dormitorio.

## Tablero

El tablero «Riesgo de hacinamiento por comuna» es un único HTML que se abre sin servidor ni internet. Se genera desde la raíz del repositorio con `python -m dashboard.build`; las fuentes están en `dashboard/src/`. Los niveles del mapa (bajo, medio, alto y muy alto) son cuartiles del riesgo predicho entre comunas, no categorías oficiales de hacinamiento.

## Modelo final

Random Forest de profundidad 6 (400 árboles, `min_samples_leaf=5`, `max_features=0,5`) sobre 68 variables: 10 de CASEN (a nivel de persona y de hogar, con `quintil_ingreso` como variable de ingreso) y 58 del contexto comunal del Censo 2017. El desbalance de clases (8,8 % de personas en hogares con hacinamiento) se trata con `class_weight="balanced"`; SMOTE se evaluó y se conserva solo como referencia comparativa, porque rindió menos en validación cruzada y no forma parte del modelo final. Los AUC-ROC de la corrida unificada son 0,804 ± 0,006 para el Random Forest y 0,801 ± 0,008 para la Regresión Logística (validación cruzada de 5 folds agrupada por hogar), y 0,803 y 0,794 al predecir 2024 con modelos entrenados con 2017 y 2022.

## Datos de entrada

El repositorio no incluye datos (están en `.gitignore`). Antes de correr `main.py`, cada integrante deja estos archivos en `data/raw/`:

| Archivo | Origen |
|---|---|
| `CASEN/{año}/casen_{año}.csv` (2017, 2022 y 2024) | Base STATA oficial del Observatorio Social, convertida con `src.preparar_casen` |
| `2017/Censo/Microdato_Censo2017-Viviendas.csv` | Microdato de viviendas del Censo 2017 (INE) |
| `2024/Censo/csv/*.csv` | Tablas comunales del Censo 2024 (INE) |

CASEN debe ser la base oficial completa: un CSV reducido o preprocesado no trae `folio` (hogar) ni `expr` (factor de expansión), y sin ellos no hay validación agrupada por hogar ni quintil de ingreso. Las bases verificadas son `casen_2017.dta.zip`, `casen_2022.dta` (versión original, no la «STATA_18 marzo 2024») y `casen_2024.dta`. Para convertirlas:

```bash
python -m src.preparar_casen --anio 2017 --dta ruta/casen_2017.dta.zip
python -m src.preparar_casen --anio 2022 --dta ruta/casen_2022.dta
python -m src.preparar_casen --anio 2024 --dta ruta/casen_2024.dta
```

Si falta alguna columna obligatoria (`folio`, `expr`, `ytotcorh`, `estrato`, `region`, `hh_d_hacina_2015`), la limpieza se detiene al cargar el archivo y dice cuál falta.

## Corrida unificada (Fase 6)

Todas las cifras del informe final salen de una sola corrida con los mismos datos (`quintil_ingreso` como variable de ingreso) y el mismo código:

```bash
python -m src.tuning                                   # búsqueda de hiperparámetros (~70 min en 12 núcleos)
python -m src.corrida_unificada --etapa todo --cache <carpeta> --salida reports/corrida_unificada.json
python main.py --sin-limpieza                          # modelos, SHAP, exportación del modelo, riesgo comunal y tablero
```

Las etapas de `corrida_unificada` son `candidatas` (selección de la configuración con 2017 y 2022, verificada en 2024), `final`, `temporal`, `ablacion`, `hogar`, `shap` y `sin_agrupar` (referencia que muestra la filtración al separar por persona y no por hogar). El factor de expansión (`factor_expansion`) solo se usa como análisis de sensibilidad, nunca para entrenar. En el Censo, las columnas `MAT_TECHO_*` miden el material de los **muros** (P03A) y las `MAT_PAREDES_*` el del **techo** (P03B): los nombres de columna están invertidos y se conservan por compatibilidad; las etiquetas del tablero dicen lo que miden.

## 📁 Estructura del Proyecto PMHC (Predictive Models in the Housing Crisis)

```
Project-PMHC/
├── data/
│   ├── output/                       Predicciones, valores SHAP, métricas exportadas
│   ├── processed/                    Conjuntos de datos limpios, balanceados, normalizados
│   └── raw/                          Microdatos Censo inmutables (CASEN, censo 2000+)
├── models/                           Artefactos serializados (.pkl, .joblib)
├── notebooks/                        Cuadernos de Jupyter exploratorios (análisis EDA)
├── reports/
│   ├── figures/                      Gráficos, mapas coropléticos generados
│   └── tables/                       Tablas resumen, métricas de modelos
├── src/
│   ├── __init__.py                   Inicialización del paquete fuente
│   ├── data_cleaning.py              Carga, unión temporal, imputación (KNN/Mediana)
│   ├── explainability.py             Extracción exclusiva de valores SHAP (explicabilidad)
│   ├── features.py                   Ingeniería de variables, split por hogar (SMOTE solo como referencia comparativa)
│   ├── models.py                     Random Forest (profundidad 6, class_weight) y Regresión Logística (C = 0,01)
│   ├── tuning.py                     Búsqueda de hiperparámetros (RandomizedSearchCV y GridSearchCV) con CV agrupada por hogar
│   ├── corrida_unificada.py          Corrida única: candidatas, intervalos, ablación del Censo, hogar, SHAP
│   ├── evaluacion_robusta.py         Bootstrap por hogar, DeLong, V de Cramér, métricas comunales
│   └── visualization.py              Mapas coropléticos, rendización geoespacial
├── tests/
│   ├── __init__.py                   Inicialización del módulo de pruebas
│   ├── test_data_cleaning.py         Validación del flujo de limpieza con pytest
│   ├── test_features.py              Validación de la ingeniería de variables
│   └── test_models.py                Validación de entrenamiento y predicción
├── .gitignore                        Exclusiones: data/raw, *.pkl, .ipynb_checkpoints
├── environment.yml                   Entorno de Conda con dependencias geoespaciales (GDAL, Fiona)
├── main.py                           Orquestador único: punto de entrada del flujo de procesamiento completo
└── README.md                         Este archivo
```
