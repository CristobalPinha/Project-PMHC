# Optimización de hiperparámetros y validación temporal (OE3)

**Fecha:** 21/10/2026
**Pendientes que resuelve:** C2 (tuning), C3 (validación temporal), C4 (balanceo redundante), C5 (umbral con el conjunto de validación), C6 (documentar la selección de hiperparámetros) y C8 (FutureWarning de `LogisticRegression`).
**Código:** `src/tuning.py`, `src/features.py`, `src/agregacion_comunal.py`, `src/data_cleaning.py`.
**Resultados completos:** `reports/tuning_resultados.json` (evaluación por hogar) y `reports/tuning_resultados_sin_agrupar.json` (corrida anterior, con la filtración).

---

## 1. Resumen

- Al optimizar los modelos se detectó una **filtración por hogar**: CASEN tiene una fila por persona, pero la variable objetivo y las variables de vivienda son del hogar. Con un split aleatorio por persona, los integrantes de un mismo hogar quedaban repartidos entre entrenamiento y prueba, y el modelo podía reconocer el hogar en vez de predecir.
- Se corrigió evaluando **por hogar**: todas las personas de un hogar quedan siempre en el mismo conjunto (split y validación cruzada agrupados por `folio`).
- Con la evaluación corregida, el **AUC-ROC del Random Forest optimizado es 0,814** (split aleatorio por hogar) y **0,799** al predecir 2024 con un modelo entrenado en 2017 y 2022. La **hipótesis (AUC-ROC > 0,75) se mantiene** en todos los esquemas.
- El 0,830 reportado en la Entrega Final estaba inflado por la filtración: el mismo modelo, evaluado por hogar, obtiene 0,797.
- La mejor estrategia de balanceo es **`class_weight="balanced"` sin SMOTE**, para ambos modelos.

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

## 5. Impacto en el dashboard

`src/agregacion_comunal.py` ahora calcula las predicciones fuera de muestra con folds agrupados por hogar (mantiene la configuración del Random Forest de la Entrega Final).

| Indicador | Antes | Ahora |
|---|---|---|
| AUC-ROC fuera de muestra | 0,836 | 0,788 |
| Riesgo predicho RM 2017 / 2022 / 2024 | 9,4% / 8,7% / 8,2% | 9,2% / 8,7% / 8,3% |
| Correlación entre comunas 2017 / 2022 / 2024 | 0,88 / 0,85 / 0,85 | 0,86 / 0,84 / 0,83 |
| Mayor riesgo 2024 | Independencia, Santiago, Estación Central, Recoleta | Mismo orden |

El riesgo predicho por comuna cambió en promedio 0,75 puntos (máximo 3,2). La lectura territorial del dashboard no cambia.

## 6. Qué actualizar en el Avance 1

- **Resumen y 2.2:** el AUC-ROC de 0,830 se obtuvo con un split por persona; evaluado por hogar es 0,797 (mismo modelo) y 0,814 optimizado.
- **1.2 (OE3):** pasa a completado: tuning ejecutado y reportado.
- **2.3 (pendientes heredados):** balanceo redundante resuelto (`class_weight`), umbral ajustado en validación, hiperparámetros documentados, validación temporal ejecutada.
- **3.5:** AUC fuera de muestra 0,788 y las nuevas cifras de la tabla de la sección 5 de este reporte; agregar que los folds se agrupan por hogar.
- **Limitaciones:** mencionar la unidad de análisis (persona con variables de hogar) como origen de la filtración y cómo se corrigió.

## 7. Cómo reproducir

```bash
python main.py                    # limpieza (conserva id_hogar), modelos, agregación y dashboard
python -m src.tuning              # este reporte (~70 min en 12 núcleos)
python -m src.agregacion_comunal  # solo el riesgo comunal (~1 min)
python -m dashboard.build         # solo el dashboard
```

Los CASEN procesados deben incluir la columna `id_hogar`. Si se usan procesados antiguos, el pipeline avisa y la validación no puede agrupar por hogar.
