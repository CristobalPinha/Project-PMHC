> **Aviso:** reporte de una versión anterior del proyecto. Describe SMOTE, 67 variables y el Censo 2024, que no corresponden al modelo final (Random Forest con `class_weight`, 68 variables, CASEN 2017, 2022 y 2024 y Censo 2017). Se conserva solo como registro histórico.

# Reporte de Ejecución — Pipeline Completo (`main.py`)

**Fecha de ejecución:** 2026-07-16
**Entorno:** Python 3.12, Windows 11 (PowerShell)
**Comando:** `python main.py`

Este reporte documenta una corrida end-to-end del pipeline completo: limpieza
(CASEN + Censo 2017 + Censo 2024) → integración multifuente → split/SMOTE →
entrenamiento → evaluación → explicabilidad SHAP → gráficos.

---

## 1. Resumen de tiempos por etapa

| Etapa | Duración aproximada | Detalle |
|---|---|---|
| Limpieza CASEN (2017/2022/2024) | rápida (segundos) | KNN sobre categóricas se salta cuando no hay NaN tras imputación previa; el cuello de botella real está en Censo 2017 |
| Limpieza Censo 2017 (microdatos de Viviendas) | **~12 minutos** | Filtrado RM (6,499,574 → 2,378,490 viviendas) + `KNNImputer` sobre las 6 variables categóricas del libro de códigos. Es, por lejos, la etapa más lenta del pipeline completo. |
| Limpieza Censo 2024 (matrices Redatam) | prácticamente instantánea (<1 s) | Solo consolida 11 matrices ya agregadas a nivel comunal (52 filas c/u); no requiere imputación sobre microdatos. |
| Construcción de matriz ML + split + SMOTE | segundos | Join comunal inner (121,933 → 121,933, sin pérdida de registros) + split 70/15/15 + oversampling. |
| Entrenamiento (RF + LogReg) | minutos | Random Forest con 300 árboles sobre 155,786 filas balanceadas (SMOTE) x 67 features. |
| Evaluación + SHAP + gráficos + guardado de modelos | **~40 minutos** (incluye entrenamiento) | El tramo más pesado después de Censo 2017: `TreeExplainer` de SHAP se calculó sobre el **test set completo** (18,290 filas), no una muestra reducida — esto es lo que más tiempo consume aquí. |
| **Total estimado** | **~55–60 minutos** | Dominado por dos cuellos de botella: imputación KNN de Censo 2017 (~12 min) y SHAP sobre el test completo (~30-35 min dentro del tramo de modelado). |

> **Nota sobre precisión de los tiempos:** se estimaron a partir de las marcas de tiempo de los archivos generados en cada etapa (`data/processed/*.csv`, `reports/figures/*.png`, `models/*.joblib`), no de timestamps explícitos en el log de consola. Son aproximaciones razonables, no mediciones exactas de profiling.

**Recomendación para acelerar corridas futuras:** si se van a iterar los modelos repetidamente, conviene calcular SHAP sobre una muestra (ej. 2,000-3,000 filas del test set) en vez del test set completo — el summary plot y la importancia global no ganan precisión estadística relevante más allá de esa muestra, y el ahorro de tiempo es significativo.

---

## 2. Datos ingeridos

| Fuente | Registros crudos | Registros tras filtrar RM | Notas |
|---|---|---|---|
| CASEN 2017 | 42,601 | 42,601 | Ya venía filtrado a región 13 |
| CASEN 2022 | 38,674 | 38,674 | ídem |
| CASEN 2024 | 40,658 | 40,658 | ídem |
| Censo 2017 (microdatos Viviendas) | 6,499,574 | 2,378,490 | Filtro por `REGION == 13` y comuna válida (52 comunas RM) |
| Censo 2024 (matrices Redatam) | 52 comunas x 11 matrices | 52 comunas, 136 columnas | Ya agregado a nivel comunal, sin microdatos |

---

## 3. Limpieza CASEN — hallazgos relevantes

- **Columnas ausentes (obsoleto):** en esta corrida de julio de 2026, `folio` e `id_persona` faltaban porque se usaron CSV preprocesados en vez de las bases `.dta` oficiales. Desde la Fase 6 eso es un error: la limpieza exige la base oficial completa (ver «Datos de entrada» en el README y `src.preparar_casen`).
- **Códigos especiales detectados** (9/98/99 = sin respuesta) en `esc` y `edad`:
  - 2017: `esc` 2.39%, `edad` 1.25%
  - 2022: `esc` 2.63%, `edad` 1.31%
  - 2024: `esc` 2.62%, `edad` 1.38%
- **Inconsistencias lógicas** (allegamiento > 0 pero `ten_viv` indica propiedad propia) — se conservan como advertencia, no se eliminan filas (informalidad real de la RM):
  - 2017: 7,497 registros
  - 2022: 6,402 registros
  - 2024: 6,671 registros
- **Derivación de comuna:** `estrato` → `comuna` (truncando a 5 dígitos) exitosa en los 3 años, 52 comunas únicas detectadas cada vez, sin registros con comuna no reconocida.
- **Salida final:** 0% valores faltantes en los 3 años, 13 columnas cada uno (`comuna`/`comuna_nombre` incluidas, `estrato` descartado tras derivar la comuna).

---

## 4. Integración multifuente (CASEN + Censo 2017)

- **Join:** Inner Join CASEN.`comuna` ↔ Censo2017.`COMUNA` — **121,933 → 121,933 registros** (0 pérdidas: las 52 comunas de CASEN calzan exactamente con las 52 comunas del Censo 2017 agregado).
- **Matriz ML final:** 121,933 registros × 67 features, **8.74% positivos** (hacinamiento crítico), consistente con el desbalance de clases esperado del fenómeno.
- **Split estratificado:** train = 85,353 / val = 18,290 / test = 18,290 (70/15/15).
- **SMOTE (solo sobre train):** 85,353 → 155,786 filas, 50% positivos tras el balanceo. Val y test conservan la distribución real (~8.7%).

---

## 5. Resultados de modelado

| Modelo | AUC-ROC | F1-Score | Precisión | Recall |
|---|---|---|---|---|
| **Random Forest** (n_estimators=300, max_depth=12, class_weight='balanced') | **0.8304** | 0.3457 | 0.2261 | 0.7340 |
| **Regresión Logística** (StandardScaler + C=0.1, class_weight='balanced') | 0.7947 | 0.2984 | 0.1855 | 0.7616 |

**Lectura:** dado el desbalance severo (~8.7% positivos), Accuracy no es una métrica relevante aquí (un modelo trivial que prediga "0 siempre" tendría ~91% de accuracy y sería inútil). Se prioriza **Recall** y **AUC-ROC**:

- Random Forest tiene mejor discriminación global (AUC-ROC 0.83 vs 0.79).
- Regresión Logística tiene levemente mejor Recall (0.76 vs 0.73) — detecta un poco más de casos positivos reales, a costa de más falsos positivos (Precisión más baja).
- Ambos modelos muestran el patrón esperable de class_weight='balanced' + SMOTE: alto Recall, Precisión baja. Es una decisión de diseño correcta para este problema (es preferible marcar hogares de más para revisión que dejar pasar hacinamiento crítico real).

---

## 6. Explicabilidad (SHAP)

- `TreeExplainer` calculado sobre el Random Forest, usando el **test set completo** (18,290 filas × 67 features) — no una muestra reducida.
- Se generó el summary plot (beeswarm) y el gráfico de importancia global (barh) con nombres de features traducidos al español donde aplica (`NOMBRES_ES`); las columnas del Censo mantienen su nombre técnico original.

---

## 7. Artefactos generados

**Datos procesados** (`data/processed/`):
- `casen_2017_processed_rm.csv`, `casen_2022_processed_rm.csv`, `casen_2024_processed_rm.csv`
- `censo2017_rm_distribucion_comunal.csv`, `censo2024_rm_matrices_comunales.csv`

**Gráficos** (`reports/figures/`):
- `comparativa_metricas.png` — barplot RF vs LR (AUC-ROC, F1, Precisión, Recall)
- `curvas_roc.png` — curvas ROC de ambos modelos
- `matriz_confusion_random_forest.png`, `matriz_confusion_logistic_regression.png` — heatmaps normalizados con conteos
- `shap_summary.png` — beeswarm de SHAP values
- `shap_importancia_global.png` — barh de importancia media |SHAP value|

**Modelos entrenados** (`models/`):
- `rf_model.joblib` (~40 MB)
- `lr_model.joblib` (~5 KB)

---

## 8. Observaciones y pendientes

- **Warning de sklearn:** `LogisticRegression` emite un `FutureWarning` por el parámetro `penalty='l2'` (será removido en sklearn 1.10, hay que migrar a `l1_ratio`/`C`). No afecta el resultado actual, pero conviene resolverlo antes de actualizar sklearn.
- El pipeline ya no cae al fallback de "Censo promediado a nivel RM" — el join comunal real está funcionando con los CSV corregidos de tu compañero (columna `estrato` → `comuna` derivada correctamente).
- El **cuello de botella dominante** sigue siendo la imputación KNN de Censo 2017 sobre 2.3M registros (~12 min). Si se necesita iterar rápido sobre el modelado, conviene cachear `censo2017_rm_distribucion_comunal.csv` (ya generado) y solo re-ejecutar desde `construir_matriz_ml()` en adelante, en vez de correr `main.py` completo cada vez.
