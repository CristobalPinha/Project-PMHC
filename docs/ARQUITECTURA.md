# Arquitectura del proyecto PMHC

Este documento describe la arquitectura que el repositorio debe tener para que coincida exactamente con lo que declara la memoria: qué fuentes entran al modelo, qué módulo produce cada cifra y qué quedó fuera. Es la referencia para revisar el repositorio junto con la memoria.

## 1. Principios

1. **Lo que está en el flujo principal es lo que describe la memoria.** `python main.py` usa solo CASEN 2017, 2022 y 2024 y el Censo 2017.
2. **Lo que no entra al modelo vive aparte.** El trabajo iniciado pero no integrado está en `src/exploratorio/`; lo descartado del alcance se activa solo con banderas explícitas; los reportes de versiones anteriores están en `reports/historico/`.
3. **Cada tabla y figura de la memoria tiene un origen en el repositorio** (sección 6).
4. **Las reglas se verifican con pruebas** (`tests/test_arquitectura.py`), no solo con documentación.
5. **Nada se escribe fuera del repositorio.** Las salidas van a `data/`, `models/`, `reports/` o `dashboard/dist/`.

## 2. Fuentes de datos

| Fuente | Formato | Estado | Llega al modelo por |
|---|---|---|---|
| CASEN 2017, 2022 y 2024 | Microdatos de personas (STATA convertido a CSV) | **Núcleo** | `src.data_cleaning.procesar_pipeline_casen` → `src.features` |
| Censo 2017 | Microdatos de viviendas, agregados en 58 variables por comuna | **Núcleo** | `src.data_cleaning.procesar_censo2017` → `src.features._unir_con_censo` (cruce por código CUT) |
| Censo 2024 | 11 tablas comunales de frecuencias (Redatam) | **Exploratorio, no integrado** | No llega. `src.exploratorio.censo2024` solo las consolida |
| Límites comunales | GeoJSON simplificado (52 comunas) | Tablero | `dashboard/data/comunas_rm.geojson` |

**Variable objetivo.** `hh_d_hacina_2015` en las bases CASEN, renombrada a `hh_d_hacina`: 1 si el hogar tiene 2,5 o más personas por dormitorio de uso exclusivo. Es el componente de hacinamiento del indicador de Habitabilidad de la pobreza multidimensional. No es el hacinamiento crítico (5 o más).

**Comuna.** CASEN no publica la comuna; se obtiene de los primeros cinco dígitos de `estrato` (`derivar_comuna_desde_estrato`), regla validada contra las 52 comunas.

## 3. Flujo de datos

```mermaid
flowchart TD
    subgraph Fuentes
        C17[CASEN 2017]:::nucleo
        C22[CASEN 2022]:::nucleo
        C24[CASEN 2024]:::nucleo
        CE17[Censo 2017 · microdatos]:::nucleo
        CE24[Censo 2024 · tablas Redatam]:::explo
    end

    C17 & C22 & C24 --> PC[preparar_casen<br/>STATA a CSV]:::nucleo
    PC --> DC[data_cleaning<br/>limpieza, imputación, comuna, quintil]:::nucleo
    CE17 --> DC
    DC --> PROC[(data/processed/<br/>casen_*_processed_rm.csv<br/>censo2017_rm_distribucion_comunal.csv)]
    PROC --> FE[features<br/>CASEN + Censo 2017 por CUT<br/>particiones por hogar]:::nucleo

    FE --> TU[tuning]:::eval
    FE --> CU[corrida_unificada<br/>+ evaluacion_robusta]:::eval
    TU --> REP[(reports/<br/>tuning_resultados.json<br/>corrida_unificada.json)]
    CU --> REP
    FE --> RESP[comparar_ingreso · factor_expansion<br/>evidencia_hacinamiento · censo_variables]:::eval
    RESP --> F6[(reports/fase6/)]
    FE --> COMP[analisis_complementarios · shap_direccion · sensibilidad_profundidad · sensibilidad_variables]:::eval
    COMP --> F6

    FE --> MO[models + explainability<br/>+ visualization]:::nucleo
    MO --> EM[exportar_modelo]:::nucleo
    FE --> AC[agregacion_comunal<br/>riesgo calibrado por comuna]:::nucleo
    EM --> OUT[(data/output/<br/>modelo_dashboard.json<br/>riesgo_comunal.csv)]
    AC --> OUT
    OUT --> ED[exportar_dashboard<br/>contrato pmhc.dashboard/1]:::nucleo
    ED --> DB[dashboard/build.py]:::nucleo
    DB --> HTML[(dashboard/dist/<br/>Dashboard_PMHC.html)]

    CE24 -.-> EX[exploratorio/censo2024<br/>no integrado]:::explo
    EX -.-> P24[(censo2024_rm_matrices_comunales.csv)]

    classDef nucleo fill:#e3ecf7,stroke:#1f3b63;
    classDef eval fill:#e7f2e3,stroke:#3b6b2f;
    classDef explo fill:#f4f4f4,stroke:#999,stroke-dasharray: 4 3;
```

Las líneas punteadas marcan lo que no llega al modelo.

## 4. Módulos y estado

| Capa | Módulo | Responsabilidad | Estado |
|---|---|---|---|
| Configuración | `src/config.py` | Rutas, años, llave comunal (`comuna`, CUT), constantes compartidas | Núcleo |
| Ingesta | `src/preparar_casen.py` | Convierte las bases STATA oficiales y verifica columnas obligatorias | Núcleo |
| Limpieza | `src/data_cleaning.py` | CASEN: esquema, rangos, objetivo sin imputar, escolaridad de menores, imputación (KNN y mediana), filtro RM, comuna, quintil, factor de expansión. Censo 2017: filtro RM, imputación y agregación comunal | Núcleo |
| Integración | `src/features.py` | Cruce CASEN + Censo 2017 por CUT; partición aleatoria por hogar (70/15/15) y temporal (2017 y 2022 → 2024) | Núcleo |
| Modelos | `src/models.py` | Random Forest final y `Pipeline` StandardScaler + Regresión Logística | Núcleo |
| Explicabilidad | `src/explainability.py` | SHAP con TreeExplainer sobre una muestra de 3.000 personas de prueba | Núcleo |
| Figuras | `src/visualization.py` | Métricas, ROC, matrices de confusión y SHAP en `reports/figures/` | Núcleo |
| Riesgo comunal | `src/agregacion_comunal.py` | Predicciones fuera de muestra, calibración isotónica cruzada, agregación por comuna y año | Núcleo |
| Tablero | `src/exportar_modelo.py`, `src/exportar_dashboard.py`, `dashboard/build.py` | Datos de la pestaña del modelo, contrato `pmhc.dashboard/1` y HTML autocontenido | Núcleo |
| Evaluación | `src/tuning.py` | Búsqueda de hiperparámetros con CV agrupada por hogar (aleatoria y temporal) | Evaluación de la memoria |
| Evaluación | `src/corrida_unificada.py`, `src/evaluacion_robusta.py` | Candidatas, final, temporal, ablación, hogar, SHAP y referencia sin agrupar; bootstrap por hogar, DeLong, V de Cramér | Evaluación de la memoria |
| Evaluación | `src/analisis_complementarios.py` | Regresión Logística con variables indicadoras, grilla de C extendida, bosque sin límite con partición por hogar, captura pareada, AUC univariado, comuna como variable, faltantes y desviación muestral | Evaluación de la memoria |
| Evaluación | `src/sensibilidad_profundidad.py` | Profundidades de 5 a 10 del Random Forest con el diseño del modelo final: AUC-ROC por hogar y por persona, brecha de memorización, ajuste comunal y regla de selección | Evaluación de la memoria |
| Evaluación | `src/sensibilidad_variables.py` | Seis variables de CASEN que no entraron al modelo (sexo, estado civil, parentesco, zona, pueblo indígena y condición de actividad), leídas de los microdatos crudos y agregadas juntas y por separado con el diseño del modelo final; con `--parte vivienda`, las nueve preguntas del módulo de vivienda comparables entre rondas (materialidad, servicios y tamaño) | Evaluación de la memoria |
| Evaluación | `src/shap_direccion.py` | Dirección de SHAP, dependencia, casos locales y estabilidad entre los modelos de la validación cruzada | Evaluación de la memoria |
| Respaldos | `src/evidencia_hacinamiento.py`, `src/comparar_ingreso.py`, `src/factor_expansion.py`, `src/censo_variables.py` | Tablas 3.2, 3.4 y 3.5 y Anexo A, con salida en `reports/fase6/` | Evaluación de la memoria |
| Exploratorio | `src/exploratorio/censo2024.py`, `src/exploratorio/homologacion_borrador.py` | Consolidación de las tablas Redatam del Censo 2024 y diccionarios de equivalencia de categorías 2024 a 2017 (borrador) | Exploratorio, no integrado |
| Opcional | `dashboard/src/asistente.html`, `dashboard/src/js/asistente.js` | Asistente conversacional | Descartado del alcance; solo con `--con-asistente` |
| Exploración | `notebooks/EDA_CASEN.ipynb` | Análisis exploratorio inicial de CASEN | Exploratorio |
| Registro | `reports/historico/`, `reports/audit_logs/` | Reporte de una corrida anterior y verificación de las bases oficiales | Histórico |

## 5. Puntos de entrada y artefactos

| Comando | Produce |
|---|---|
| `python -m src.preparar_casen --anio A --dta ruta` | `data/raw/CASEN/A/casen_A.csv` |
| `python main.py` (o `--sin-limpieza`) | `data/processed/*.csv`, `models/*.joblib`, `reports/figures/`, `data/output/modelo_dashboard.json`, `data/output/riesgo_comunal.csv`, `dashboard/dist/Dashboard_PMHC.html` |
| `python -m src.tuning` | `reports/tuning_resultados.json` |
| `python -m src.corrida_unificada --etapa todo ...` | `reports/corrida_unificada.json`; la etapa `sin_agrupar` actualiza además `reports/tuning_resultados_sin_agrupar.json`, que lee el tablero |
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

Se versionan: código, pruebas, `reports/*.json`, `reports/*.md`, `reports/fase6/` y el tablero construido. No se versionan: microdatos, `data/processed/`, `data/output/`, modelos ni figuras (se regeneran).

## 6. Trazabilidad memoria ↔ repositorio

| Elemento de la memoria | Origen |
|---|---|
| Tabla 3.2 (categorías oficiales de hacinamiento) | `src.evidencia_hacinamiento` → `reports/fase6/hacinamiento_critico.json` |
| Tabla 3.3 (matriz por año) | Matriz de `src.features` (no hay un archivo de respaldo; conviene agregar los conteos a `reports/fase6/`) |
| Tabla 3.4 (codificaciones del ingreso) | `src.comparar_ingreso` → `reports/fase6/ingreso_comparacion.json` |
| Sección 3.3.3 y Tabla 3.5 (factor de expansión) | `src.factor_expansion` → `reports/fase6/factor_expansion.json` |
| Tablas 3.6 y 3.7 (balanceo e hiperparámetros) | `src.tuning` → `reports/tuning_resultados.json` |
| Tabla 3.8 y Figura 3.3 (candidatas y regla de selección) | `corrida_unificada`, etapa `candidatas` |
| Tablas 4.1 y 4.3 a 4.5, Figuras 4.1 y 4.2, Anexo B | `corrida_unificada`, etapa `final` |
| Tabla 4.2 (predicción de 2024) | `corrida_unificada`, etapa `temporal` |
| Tabla 4.4 (modelo por hogar) | `corrida_unificada`, etapa `hogar` |
| Tabla 4.6 (ablación del Censo) | `corrida_unificada`, etapa `ablacion` |
| Tabla 4.7 y Figura 4.3 (filtración) | `corrida_unificada`, etapa `sin_agrupar`, y `reports/tuning_resultados_sin_agrupar.json` |
| Tabla 4.8 y Figura 4.4 (SHAP) | `corrida_unificada`, etapa `shap` |
| Figura 4.6 (riesgo frente a tasa observada) | `src.agregacion_comunal` → `data/output/riesgo_comunal.csv` |
| Figuras 4.5, 4.7 y 4.8 (capturas) | Tablero (`dashboard.build`) |
| Anexo A (variables del Censo 2017) | `src.censo_variables` → `reports/fase6/censo_variables.md` |
| Anexo C y párrafo final de la sección 3.7 (sensibilidad a la profundidad) | `src.sensibilidad_profundidad` → `reports/fase6/sensibilidad_profundidad.json` |
| Anexo C y sección 3.1 (variables excluidas y módulo de vivienda) | `src.sensibilidad_variables` → `reports/fase6/sensibilidad_variables.json` |
| Anexo D (componentes del tablero) | `dashboard/src/` |

## 7. Reglas verificadas por pruebas

`tests/test_arquitectura.py` falla si:

- algún módulo de `src/`, `dashboard/` o `main.py` importa `src.exploratorio`;
- alguno de ellos menciona el Censo 2024 fuera de `src/exploratorio`;
- la fuente censal del modelo deja de ser `censo2017_rm_distribucion_comunal.csv`;
- reaparece una ruta personal fuera del repositorio (`pmhc_doc`).

`tests/test_features.py` verifica además que el cruce con el Censo 2017 se haga por comuna y que, sin la columna `comuna`, el flujo se detenga en vez de rellenar con constantes.

## 8. Cambios de la limpieza de arquitectura

Ninguno de estos cambios altera las cifras de la memoria: no se tocó la lógica de limpieza de CASEN ni del Censo 2017, ni los modelos, ni la evaluación, ni el riesgo comunal. Del tablero solo cambió una nota de texto (última fila).

| Cambio | Motivo |
|---|---|
| Censo 2024 movido de `src/data_cleaning.py` a `src/exploratorio/censo2024.py` (código sin cambios; con `__init__.py` y README) y quitado de `main.py` | El flujo principal procesaba y guardaba un archivo que nadie usaba, y eso sugería que el Censo 2024 era parte del modelo |
| Eliminados `src/data_cleaning_CENSO2017.py`, `src/data_cleaning_CENSO2024.py` y `src/data_standardization_2017_2024.py` | Código del flujo antiguo, no importado por nadie; el último dependía de un archivo que ya no se genera. Siguen en el historial de git (commit `e60b642`). Los diccionarios de equivalencia de categorías y las etiquetas de P01 se conservaron en `src/exploratorio/homologacion_borrador.py` |
| `features._unir_con_censo` lanza `ValueError` si falta `comuna` y advierte (log y `UserWarning`) si el cruce pierde registros; se quitó `_agregar_censo_rm` | El respaldo anterior convertía las 58 variables del Censo en constantes sin aviso |
| Salidas de los cuatro scripts de respaldo: de `C:\pmhc_doc\fase6` a `reports/fase6/` (constante `DIR_FASE6` en `src/config.py`); se copiaron ahí los cinco archivos existentes | Las tablas 3.2, 3.4, 3.5 y el Anexo A quedaban respaldadas fuera del repositorio |
| `reports/pipeline_run_report.md` movido a `reports/historico/` con aviso al inicio | Describía SMOTE, 67 variables y el Censo 2024, en contradicción con la memoria |
| `.gitignore`: `dist/` acotado a la raíz (`/dist/`) y excepciones `!dashboard/dist/Dashboard_PMHC.html` y `!reports/fase6/*.csv` al final | El Anexo D dice que el tablero está en el repositorio, pero la regla global `dist/` lo ignoraba; `*.csv` ignoraba los respaldos de `reports/fase6/` |
| `environment.yml`: `python=3.12`, forma `- pip:` con `-r requirements.txt`, sin dependencias geoespaciales ni otras que ningún módulo importa | La línea `pip::requirements.txt` no es válida en Conda |
| `requirements.txt` con versiones exactas del entorno de la corrida (Python 3.12.10) | Reproducibilidad |
| README y docstrings (`main.py`, `data_cleaning.py`, `dashboard/build.py`) | Mencionaban el Censo 2024 como fuente, una app Streamlit inexistente y una definición imprecisa de la variable objetivo |
| Nuevas pruebas en `tests/test_arquitectura.py` y `tests/test_features.py` | Para que estas reglas no se rompan sin aviso |
| Tablero: nota en la pestaña del modelo que explica que el AUC de la partición aleatoria (0,788) difiere del 0,804 de la memoria (validación cruzada de cinco particiones agrupadas por hogar); tablero reconstruido | Evitar que dos cifras distintas parezcan una contradicción |

## 9. Deuda técnica conocida (no se cambió para no alterar las cifras)

| Tema | Situación | Acción sugerida |
|---|---|---|
| Nombres invertidos `MAT_TECHO` / `MAT_PAREDES` | Documentado; las etiquetas visibles están corregidas | Renombrar en una versión futura y regenerar todo el flujo |
| Regresión Logística con variables nominales como códigos | `ten_viv`, `v1`, `v2` y `r1a` entran como números en el modelo de la corrida unificada | Ya comparado en `src.analisis_complementarios` (etapa D1): con `OneHotEncoder` la RL empata con el RF. Adoptarlo como RL de referencia en una versión futura |
| Imputación antes de particionar | KNN y medianas se ajustan por año sobre la muestra nacional, antes del filtro RM y de las particiones; no usan la variable objetivo. En CASEN casi no hay faltantes; actúa sobre todo en el Censo 2017 | Declarado en la memoria (3.3.1). Moverlo a un `Pipeline` por partición en una versión futura |
| Selección no anidada | La búsqueda usa una partición de todos los años y la validación cruzada principal se hace después sobre todos los datos | Declarado en la memoria. Validación cruzada anidada en una versión futura |
| Desviación estándar entre particiones | `evaluacion_robusta.desviacion` usa ddof = 0 (igual que scikit-learn); con ddof = 1 la regla de selección cambiaría de configuración | Declarado en la memoria (3.7 y 3.9) |
| `CANT_HOG` = 98 sin convertir | En la limpieza del Censo 2017 el código 98 pasa a faltante en P01 a P05, pero no en `CANT_HOG`, que entra a las estadísticas de `N_HOGARES` (la mayor diferencia en la media comunal es 1,13, en Alhué) | Convertirlo a faltante y regenerar todo el flujo |
| Código 9 en `v1` y `v2` | Los códigos 9 de CASEN quedan como una categoría más (25 y 15 personas) | Tratarlos como faltantes en una versión futura |
| Imports sin uso | `corrida_unificada.py` (`EvaluadorPonderado`) y `exportar_modelo.py` (`RANDOM_STATE`) | Limpiar en una versión futura |
| Agrupación por hogar y no por vivienda | Con allegamiento externo, hogares de una misma vivienda pueden quedar en particiones distintas | Probado en `src.analisis_complementarios` (etapa D16): agrupando por `id_vivienda` el AUC-ROC es 0,805, sin señal de filtración |
| `SMOTE` en `features.construir_matriz_ml` | Se conserva el parámetro `aplicar_smote` solo como referencia | Mantener desactivado por defecto |

## 10. Reproducibilidad

Pasos que quedan a cargo del usuario:

1. Etiquetar el commit evaluado: `git tag memoria-evaluada e60b642`.
2. Hacer el commit con los cambios de esta limpieza (incluidos `reports/fase6/`, el tablero reconstruido y `docs/ARQUITECTURA.md`).
3. Etiquetar el commit final, por ejemplo `git tag v1.0-memoria`.
4. Citar en el Anexo E de la memoria la etiqueta, la tabla de versiones (`requirements.txt`) y la ubicación del tablero.
