# Optimización de hiperparámetros y validación temporal (OE3)

**Fecha:** 21/10/2026
**Pendientes que resuelve:** C2 (tuning), C3 (validación temporal), C4 (balanceo redundante), C5 (umbral con el conjunto de validación), C6 (documentar la selección de hiperparámetros) y C8 (FutureWarning de `LogisticRegression`).
**Código:** `src/tuning.py`, `src/features.py`, `src/agregacion_comunal.py`, `src/data_cleaning.py`.
**Resultados completos:** `reports/tuning_resultados.json` (evaluación por hogar) y `reports/tuning_resultados_sin_agrupar.json` (corrida anterior, con la filtración).

---

## 1. Resumen

- Al optimizar los modelos se detectó una **filtración por hogar**: CASEN tiene una fila por persona, pero la variable objetivo y las variables de vivienda son del hogar. Con un split aleatorio por persona, los integrantes de un mismo hogar quedaban repartidos entre entrenamiento y prueba, y el modelo podía reconocer el hogar en vez de predecir.
- Se corrigió evaluando **por hogar**: todas las personas de un hogar quedan siempre en el mismo conjunto (split y validación cruzada agrupados por `folio`).
- Con la evaluación corregida, el **Random Forest final obtiene AUC-ROC 0,809** (split aleatorio por hogar) y **0,788** al predecir 2024 con un modelo entrenado en 2017 y 2022. La **hipótesis (AUC-ROC > 0,75) se mantiene** en todos los esquemas.
- El 0,830 reportado en la Entrega Final estaba inflado por la filtración: el mismo modelo, evaluado por hogar, obtiene 0,797.
- La mejor estrategia de balanceo es **`class_weight="balanced"` sin SMOTE**, para ambos modelos.
- El modelo final no es el de mayor AUC individual, sino uno equivalente dentro del margen de la validación cruzada que reproduce mejor el riesgo por comuna (sección 5).

## 2. Método

| Elemento | Decisión |
|---|---|
| Esquemas | (a) Split aleatorio por hogar 70/15/15. (b) Split temporal: entrenamiento 2017 y 2022, prueba 2024 completo. |
| Validación cruzada | `StratifiedGroupKFold`, k = 5, agrupada por hogar y estratificada por la clase. |
| Búsqueda Random Forest | `RandomizedSearchCV`, 25 combinaciones: `n_estimators` (200 a 600), `max_depth` (4 a sin límite), `min_samples_leaf`, `min_samples_split`, `max_features`. |
| Búsqueda Regresión Logística | `GridSearchCV` sobre C (0,01 a 10). |
| Balanceo | Hiperparámetro más: solo SMOTE, solo `class_weight`, o ambos. SMOTE se aplica dentro de cada fold, nunca antes de la validación cruzada. |
| Métrica de selección | AUC-ROC (la métrica de la hipótesis; no depende del umbral). También se registran F1 y precisión promedio (AP). |
| Umbral de decisión | Se ajusta en el conjunto de validación maximizando F1, y se aplica en prueba. |
| Referencia | Random Forest de la Entrega Final (SMOTE + `class_weight`, 300 árboles, profundidad 12). |

## 3. La filtración por hogar

Cada hogar aporta en promedio 3 filas (una por persona). La variable objetivo, el ingreso del hogar, la tenencia y el tipo y materialidad de la vivienda son idénticos para todos sus integrantes. Si el hogar queda repartido entre entrenamiento y prueba, un árbol muy profundo aprende la combinación exacta de esos valores y la reconoce en prueba.

La primera corrida del tuning, con split por persona, lo dejó en evidencia:

| | Validación cruzada | Prueba |
|---|---|---|
| RF elegido sin agrupar, split aleatorio | 0,917 | 0,931 |
| RF elegido sin agrupar, split temporal | **0,937** | **0,741** |

En el split temporal, la validación cruzada (dentro de 2017 y 2022, con hogares repartidos) prometía 0,937, pero en 2024, donde no hay hogares en común, el modelo obtuvo 0,741: peor que la referencia. La búsqueda había elegido árboles sin límite de profundidad y hojas de una observación, que es justamente la configuración que más memoriza.

Con la evaluación por hogar, la validación cruzada y la prueba coinciden (0,804 en CV frente a 0,814 y 0,799 en prueba), que es lo que se espera de un modelo que generaliza.

## 4. Resultados con evaluación por hogar

### 4.1 AUC-ROC en prueba

| Modelo | Split aleatorio por hogar | Split temporal (prueba 2024) |
|---|---|---|
| RF Entrega Final (referencia) | 0,797 | 0,779 |
| **RF optimizado** | **0,814** | **0,799** |
| Regresión Logística optimizada | 0,811 | 0,798 |

Antes de la corrección, la referencia obtenía 0,831 en el split aleatorio: la filtración sumaba unos 3 puntos de AUC.

### 4.2 Hiperparámetros elegidos

| Modelo | Balanceo | Hiperparámetros | AUC-ROC en CV |
|---|---|---|---|
| Random Forest | `class_weight` | 400 árboles, profundidad máxima 6, `min_samples_leaf` 5, `min_samples_split` 5, `max_features` 0,5 | 0,804 ± 0,012 (aleatorio) · 0,804 ± 0,009 (temporal) |
| Regresión Logística | `class_weight` | C = 0,01 | 0,804 ± 0,009 (aleatorio) · 0,803 ± 0,004 (temporal) |

La búsqueda eligió la misma configuración en ambos esquemas, lo que indica que la selección es estable. El Random Forest supera a la Regresión Logística por muy poco (0,003 a 0,012 de AUC); la diferencia no es concluyente.

### 4.3 Balanceo (C4)

Mejor AUC-ROC en validación cruzada por estrategia (split aleatorio por hogar):

| Estrategia | Random Forest | Regresión Logística |
|---|---|---|
| Solo SMOTE | 0,786 | 0,796 |
| **Solo `class_weight`** | **0,804** | **0,804** |
| SMOTE + `class_weight` | 0,788 | 0,796 |

`class_weight` gana en ambos modelos y en ambos esquemas. SMOTE + `class_weight` no mejora sobre SMOTE solo: después de balancear al 50/50, `class_weight` ya no tiene efecto, como observó la revisión del TT1.

### 4.4 Umbral de decisión (C5)

Métricas en prueba del Random Forest optimizado:

| Esquema | Umbral | F1 | Precisión | Recall |
|---|---|---|---|---|
| Aleatorio | 0,50 | 0,308 | 0,194 | 0,749 |
| Aleatorio | 0,70 (validación) | 0,338 | 0,278 | 0,431 |
| Temporal | 0,50 | 0,280 | 0,175 | 0,699 |
| Temporal | 0,62 (validación) | 0,292 | 0,206 | 0,501 |

Ajustar el umbral en validación mejora F1 y precisión a costa de recall. Cuál umbral usar es una decisión de política: con 0,5 se detectan tres de cada cuatro hogares hacinados, pero con muchos falsos positivos; con el umbral ajustado se detecta la mitad con más precisión. Para el dashboard no aplica, porque muestra probabilidades calibradas, no clasificaciones.

## 5. Configuración final del Random Forest

La búsqueda maximiza el AUC-ROC por persona, pero el dashboard muestra el riesgo **agregado por comuna**. Al usar la configuración elegida (profundidad 6) en la agregación comunal, el AUC mejoró pero las comunas quedaron peor representadas. Se compararon cinco configuraciones con predicciones fuera de muestra agrupadas por hogar:

| Configuración | AUC-ROC (personas) | Correlación entre comunas 2017 / 2022 / 2024 | Error medio comunal, pts (2017 / 2022 / 2024) |
|---|---|---|---|
| Elegida por el tuning (profundidad 6) | 0,805 | 0,75 / 0,84 / 0,75 | 2,2 / 2,1 / 2,1 |
| **Profundidad 12, hoja mínima 5** | **0,801** | **0,84 / 0,86 / 0,83** | **1,8 / 1,9 / 1,8** |
| Profundidad 12, hoja mínima 1 | 0,793 | 0,86 / 0,84 / 0,84 | 1,9 / 2,1 / 1,8 |
| Entrega Final (SMOTE, profundidad 12) | 0,788 | 0,86 / 0,84 / 0,83 | 1,9 / 2,0 / 1,8 |
| Regresión Logística (C = 0,01) | 0,806 | 0,84 / 0,82 / 0,78 | 2,1 / 2,0 / 1,9 |

*Error medio comunal: diferencia absoluta entre riesgo predicho y tasa observada por comuna, ponderada por personas encuestadas.*

**Criterio.** La configuración con profundidad 12 y hoja mínima de 5 personas pierde 0,004 de AUC frente a la elegida por el tuning, menos que la variación entre folds de la validación cruzada (± 0,012), y tiene el menor error comunal. Como la tesis tiene una lectura territorial, se adopta como modelo único (`src.models.RF_PARAMS`): 400 árboles, profundidad 12, `min_samples_leaf` 5, `min_samples_split` 5, `max_features` 0,5, `class_weight="balanced"`, sin SMOTE.

**Desempeño en prueba de la configuración final:**

| Esquema | AUC-ROC | F1 (umbral 0,5) | Precisión | Recall |
|---|---|---|---|---|
| Aleatorio por hogar | 0,809 | 0,330 | 0,223 | 0,637 |
| Temporal (prueba 2024) | 0,788 | 0,290 | 0,201 | 0,519 |

En el esquema temporal queda bajo la profundidad 6 (0,799), pero sobre la Entrega Final (0,779) y sobre el umbral de la hipótesis. Es el costo de priorizar la lectura comunal; si la comisión prefiere el desempeño individual, basta con cambiar `max_depth` a 6 en `RF_PARAMS`. La selección entre estas cinco configuraciones usa los mismos datos con que se mide el error comunal, por lo que sus cifras pueden ser levemente optimistas.

## 6. Impacto en el dashboard

`src/agregacion_comunal.py` calcula las predicciones fuera de muestra con folds agrupados por hogar y usa la configuración final.

| Indicador | Antes (Avance 1) | Ahora |
|---|---|---|
| AUC-ROC fuera de muestra | 0,836 | 0,801 |
| Riesgo predicho RM 2017 / 2022 / 2024 | 9,4% / 8,7% / 8,2% | 9,4% / 8,7% / 8,1% |
| Correlación entre comunas 2017 / 2022 / 2024 | 0,88 / 0,85 / 0,85 | 0,84 / 0,86 / 0,83 |
| Mayor riesgo 2024 | Independencia (20,5%), Santiago (18,7%), Estación Central (16,6%), Recoleta (14,5%) | Independencia (17,6%), Estación Central (15,3%), Santiago (14,9%), Recoleta (13,0%) |

El riesgo predicho por comuna cambió en promedio 1,2 puntos (máximo 4,3). Las cuatro comunas de mayor riesgo son las mismas; Estación Central y Santiago intercambian el segundo y tercer lugar.

## 7. Qué actualizar en el Avance 1

- **Resumen y 2.2:** el AUC-ROC de 0,830 se obtuvo con un split por persona; evaluado por hogar, el mismo modelo obtiene 0,797 y el modelo final 0,809 (0,788 al predecir 2024). La Regresión Logística obtiene 0,811 (0,798 en 2024).
- **1.2 (OE3):** pasa a completado: tuning ejecutado y reportado.
- **2.3 (pendientes heredados):** balanceo redundante resuelto (`class_weight`, sin SMOTE), umbral ajustado en validación, hiperparámetros documentados, validación temporal ejecutada.
- **3.5:** AUC fuera de muestra 0,801 y las cifras de la tabla de la sección 6; agregar que los folds se agrupan por hogar y que el modelo ya no usa SMOTE.
- **Figuras SHAP y de métricas:** se regeneraron en `reports/figures/` con el modelo final; reemplazar las del informe. Se corrigió una etiqueta: `edad` aparecía como "Edad jefe de hogar", pero es la edad de cada persona (lo mismo vale para la escolaridad). Si el informe interpreta esas variables como del jefe de hogar, hay que corregirlo.
- **Limitaciones:** mencionar la unidad de análisis (persona con variables de hogar) como origen de la filtración y cómo se corrigió.

## 8. Cómo reproducir

```bash
python main.py                    # limpieza (conserva id_hogar), modelos, agregación y dashboard
python -m src.tuning              # este reporte (~70 min en 12 núcleos)
python -m src.agregacion_comunal  # solo el riesgo comunal (~1 min)
python -m dashboard.build         # solo el dashboard
```

Los CASEN procesados deben incluir la columna `id_hogar`. Si se usan procesados antiguos, el pipeline avisa y la validación no puede agrupar por hogar.
