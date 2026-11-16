# Optimización de hiperparámetros, validación temporal y corrida unificada (OE3)

**Fecha de la corrida unificada:** 15 y 16/11/2026 (Fase 6). Reemplaza la versión del 21 y 22/10/2026.
**Código:** `src/tuning.py` (búsqueda), `src/corrida_unificada.py` y `src/evaluacion_robusta.py` (todo lo demás), `src/features.py`, `src/agregacion_comunal.py`, `src/exportar_modelo.py`, `src/models.py`.
**Resultados completos:** `reports/tuning_resultados.json` (búsqueda), `reports/corrida_unificada.json` (todo lo demás) y `reports/tuning_resultados_sin_agrupar.json` (referencia sin agrupar por hogar).

---

## 1. Resumen

- **Una sola corrida.** Todas las cifras de este informe salen del mismo código y de los mismos datos finales: 121.523 personas de 40.832 hogares, 68 variables, con `quintil_ingreso` (quintil del ingreso del hogar dentro de su año) como variable de ingreso en lugar del ingreso nominal. En el Avance 2 las cifras venían de corridas con datos distintos.
- **Evaluación por hogar.** CASEN tiene una fila por persona, pero el hacinamiento y la vivienda son del hogar. Los splits y los folds (`StratifiedGroupKFold`) mantienen a todas las personas de un hogar del mismo lado.
- **Desempeño del Random Forest final** (validación cruzada de 5 folds sobre todos los datos): AUC-ROC **0,804 ± 0,006** por fold (global 0,803, IC 95 % por bootstrap por hogar [0,796; 0,810]); precisión promedio 0,284 ± 0,021 frente a una línea base de 0,088. La **hipótesis (AUC-ROC > 0,75) se mantiene** con el límite inferior del IC a 0,046 sobre el umbral.
- **El desempeño se mantiene al predecir un año no visto:** entrenado con 2017 y 2022, el Random Forest obtiene 0,803 en 2024 (IC 95 % [0,789; 0,817]).
- **Random Forest y Regresión Logística rinden lo mismo.** Diferencia de AUC-ROC de 0,0025 a favor del Random Forest, con IC 95 % pareado [-0,002; 0,007]: no es distinguible de cero.
- **Cambió el modelo final** respecto del Avance 2: vuelve a la configuración que eligió la búsqueda (profundidad máxima 6) porque la regla de selección, fijada sin usar 2024, la prefiere (sección 5). La profundidad 12 queda como alternativa documentada.
- La mejor estrategia de balanceo sigue siendo **`class_weight="balanced"` sin SMOTE**, para ambos modelos y ambos esquemas.

## 2. Método

| Elemento | Decisión |
|---|---|
| Esquemas de la búsqueda | (a) Split aleatorio por hogar 70/15/15 (train 85.025, validación 18.219, prueba 18.279). (b) Split temporal: entrenamiento 2017 y 2022 (69.036 más 11.878 de validación), prueba 2024 completo (40.609). |
| Validación cruzada de la búsqueda | `StratifiedGroupKFold`, k = 5, agrupada por hogar, sobre el conjunto de entrenamiento. |
| Búsqueda Random Forest | `RandomizedSearchCV`, 25 combinaciones: `n_estimators` (200 a 600), `max_depth` (4 a sin límite), `min_samples_leaf`, `min_samples_split`, `max_features`. |
| Búsqueda Regresión Logística | `GridSearchCV` sobre C (0,01 a 10). |
| Balanceo | Hiperparámetro más: solo SMOTE, solo `class_weight`, o ambos. SMOTE se aplica dentro de cada fold. |
| Métrica de selección | AUC-ROC (la de la hipótesis). También se registran precisión promedio (AP) y F1 por fold. |
| Evaluación final | Validación cruzada de 5 folds por hogar sobre **todos** los datos, con registro por fold; umbral de decisión elegido (máximo F1) en un 15 % de hogares separado del entrenamiento de cada fold. |
| Intervalos | Bootstrap agrupado por hogar (1.000 réplicas, semilla 42, percentiles 2,5 y 97,5). Las diferencias entre modelos usan las mismas réplicas (pareadas). |
| Desviación estándar | Entre folds, sin corrección de grados de libertad (igual que `cv_results_` de scikit-learn). |

## 3. La filtración por hogar (referencia recalculada con los datos finales)

Cada hogar aporta en promedio 3 filas. Si el hogar queda repartido entre entrenamiento y prueba, un árbol profundo aprende la combinación exacta de valores del hogar y la reconoce. Con los datos finales y un split por persona (no por hogar):

| Modelo | Split por persona | Split por hogar |
|---|---|---|
| RF de la Entrega Final (SMOTE, profundidad 12), AUC-ROC en prueba | 0,815 | 0,741 |
| RF que elegía la búsqueda sin agrupar (300 árboles, sin límite de profundidad, hoja 1), AUC-ROC en prueba | 0,888 (CV por persona 0,872 ± 0,005) | n. a. |
| RF final de esta corrida (profundidad 6, `class_weight`), AUC-ROC en prueba | 0,824 | 0,788 (CV por hogar 0,804 ± 0,006; 2024 sin verlo, 0,803) |

El tablero muestra estas tres cifras del modelo final (por persona 0,824, por hogar 0,788 y prediciendo 2024 0,803); la fila del modelo de la Entrega Final es solo una referencia histórica. Un modelo que memoriza hogares parece mucho mejor al repartir personas (0,89), pero el desempeño honesto está en 0,80. La referencia sin agrupar se recalculó en esta fase (`python -m src.corrida_unificada --etapa sin_agrupar`); la búsqueda sin agrupar completa del 21/10 (CV 0,917, 2024: 0,741) es histórica y no se repitió. El modelo de la Entrega Final cayó de 0,797 (Avance 2) a 0,741 por hogar porque SMOTE interpola entre los códigos discretos del quintil de ingreso (con el ingreso nominal, en este mismo split, obtiene 0,762); esa fue una razón más para dejar SMOTE fuera.

## 4. Resultados de la búsqueda

### 4.1 AUC-ROC (CV de entrenamiento y prueba)

| Modelo | CV, split aleatorio | Prueba, split aleatorio | CV, split temporal | Prueba 2024 |
|---|---|---|---|---|
| RF Entrega Final (referencia, sin búsqueda) | n. a. | 0,741 | n. a. | 0,758 |
| RF de la búsqueda (profundidad 6) | 0,808 ± 0,015 | 0,788 | 0,802 ± 0,009 | 0,803 |
| Regresión Logística optimizada (C = 0,01) | 0,805 ± 0,014 | 0,781 | 0,805 ± 0,007 | 0,794 |

La búsqueda eligió la misma configuración en ambos esquemas: Random Forest de 400 árboles, profundidad máxima 6, `min_samples_leaf` 5, `min_samples_split` 5, `max_features` 0,5, `class_weight`; Regresión Logística con C = 0,01 y `class_weight`. La desviación de la CV de la búsqueda (0,015) es mayor que la de la evaluación final (0,006) en parte porque allí cada fold tiene unas 17.000 personas y aquí unas 24.000.

### 4.2 Balanceo (mejor AUC-ROC en CV por estrategia)

| Estrategia | RF, aleatorio | RL, aleatorio | RF, temporal | RL, temporal |
|---|---|---|---|---|
| Solo SMOTE | 0,776 | 0,758 | 0,770 | 0,755 |
| **Solo `class_weight`** | **0,808** | **0,805** | **0,802** | **0,805** |
| SMOTE + `class_weight` | 0,776 | 0,758 | 0,771 | 0,755 |

### 4.3 Umbral de decisión (RF de la búsqueda, prueba)

| Esquema | Umbral | F1 | Precisión | Recall |
|---|---|---|---|---|
| Aleatorio | 0,50 | 0,308 | 0,195 | 0,732 |
| Aleatorio | 0,66 (validación) | 0,339 | 0,257 | 0,497 |
| Temporal | 0,50 | 0,276 | 0,170 | 0,743 |
| Temporal | 0,68 (validación) | 0,308 | 0,233 | 0,453 |

Ajustar el umbral en validación sube F1 y precisión a costa de recall. Es una decisión de política: el tablero muestra probabilidades calibradas, no clasificaciones.

## 5. Selección de la configuración final (sin circularidad)

**Observación del profesor.** En el Avance 2 se eligió la configuración con el error comunal medido en los mismos años (2017, 2022 y 2024) con que luego se mostraban los resultados: la elección era circular.

**Regla, fijada antes de mirar 2024** (`src.corrida_unificada.elegir_configuracion`): (1) se descartan las configuraciones cuyo AUC-ROC global fuera de muestra queda más de una desviación estándar entre folds bajo la mejor; (2) entre las restantes gana la de menor error medio comunal promedio de **2017 y 2022**, con desempate por correlación; (3) **2024 solo verifica**. La Regresión Logística se evalúa igual, como referencia.

Predicciones fuera de muestra (5 folds por hogar, todos los datos); correlación y error medio comunal (puntos porcentuales, ponderado por personas) del riesgo calibrado:

| Configuración | AUC-ROC por fold | AUC global | 2017 corr. / error | 2022 corr. / error | 2024 corr. / error |
|---|---|---|---|---|---|
| **Elegida por el tuning (profundidad 6) = final** | 0,804 ± 0,006 | 0,803 | 0,76 / 2,5 | 0,84 / 2,1 | 0,74 / 2,3 |
| Profundidad 12, hoja mínima 5 (Avance 2) | 0,796 ± 0,007 | 0,796 | 0,84 / 2,2 | 0,85 / 2,0 | 0,82 / 2,0 |
| Profundidad 12, hoja mínima 1 | 0,794 ± 0,007 | 0,794 | 0,84 / 2,1 | 0,85 / 2,0 | 0,82 / 2,0 |
| Regresión Logística (C = 0,01), referencia | 0,801 ± 0,008 | 0,801 | 0,84 / 2,4 | 0,81 / 2,1 | 0,77 / 2,0 |
| Tasa comunal observada fuera de fold (sin modelo) | n. a. | 0,627 | 0,80 / 2,8 | 0,84 / 1,8 | 0,78 / 2,1 |

**Decisión.** La tolerancia de AUC es 0,0064 (desviación de la mejor). La profundidad 12 con hoja 5 queda 0,0068 por debajo y se descarta por 0,0004; la diferencia pareada de AUC con la elegida es de -0,0068 (IC 95 % [-0,0105; -0,0032]). Entre las equivalentes queda solo la configuración de la búsqueda, que pasa a ser el modelo final (`src.models.RF_PARAMS`: 400 árboles, profundidad 6, `min_samples_leaf` 5, `min_samples_split` 5, `max_features` 0,5, `class_weight="balanced"`, sin SMOTE).

**Qué cambia y qué no.** Cambia el modelo final respecto del Avance 2 (profundidad 12 → 6), y con él el riesgo comunal del tablero: correlación entre comunas de 0,76 / 0,84 / 0,74 (antes 0,85 / 0,85 / 0,83) y error medio de 2,5 / 2,1 / 2,3 puntos (antes 1,8 / 2,0 / 1,8). **La verificación en 2024 no coincide con la decisión**: la profundidad 12 sigue ajustando mejor las comunas en 2024 (error 2,0 frente a 2,3). Es una diferencia real entre el objetivo individual (AUC) y el territorial, y la decisión es sensible al ancho de la banda: con una tolerancia de dos desviaciones, ganaría la profundidad 12. La regla se mantuvo tal como se fijó para no ajustarla a la conveniencia del resultado. Si la comisión prefiere la lectura territorial, basta cambiar `max_depth` a 12 en `RF_PARAMS` y regenerar (`python main.py --sin-limpieza`).

## 6. Desempeño del modelo final

Validación cruzada de 5 folds por hogar sobre todos los datos (24.000 personas por fold). Umbral de validación: elegido en un 15 % de hogares separado del entrenamiento de cada fold.

| Modelo | AUC-ROC | IC 95 % | Precisión promedio | F1 (umbral 0,5) | F1 (umbral de validación) | Precisión (umbral val.) | Recall (umbral val.) |
|---|---|---|---|---|---|---|---|
| Random Forest | 0,804 ± 0,006 | [0,796; 0,810] | 0,284 ± 0,021 | 0,311 ± 0,013 | 0,337 ± 0,018 | 0,257 ± 0,027 | 0,508 ± 0,075 |
| Regresión Logística | 0,801 ± 0,008 | [0,793; 0,808] | 0,283 ± 0,019 | 0,314 ± 0,015 | 0,346 ± 0,017 | 0,266 ± 0,022 | 0,503 ± 0,057 |

Diferencia Random Forest menos Regresión Logística (bootstrap pareado por hogar): AUC-ROC 0,0025 (IC 95 % [-0,0019; 0,0069], p = 0,28); precisión promedio -0,0001 (IC [-0,012; 0,011]). La prueba de DeLong da p = 0,054, y es anticonservadora aquí porque trata a las personas de un hogar como independientes. **Los dos modelos son equivalentes**; el detalle por fold está en `reports/corrida_unificada.json`.

**Validación temporal** (entrenar con 2017 y 2022, predecir 2024):

| Modelo | AUC-ROC 2024 | IC 95 % | Precisión promedio | AUC-ROC, 5 submuestras de entrenamiento |
|---|---|---|---|---|
| Random Forest | 0,803 | [0,789; 0,817] | 0,253 | 0,802 ± 0,001 |
| Regresión Logística | 0,794 | [0,778; 0,808] | 0,234 | 0,793 ± 0,001 |

El desempeño se mantiene al predecir un año no visto (0,803 frente a 0,804 en la validación cruzada). En 2024 el Random Forest supera a la Regresión Logística por 0,009 (IC 95 % [0,001; 0,017]). A nivel comunal, en cambio, el modelo no entrenado con 2024 ajusta peor las comunas que la validación cruzada mezclada: correlación 0,69 y error 2,9 puntos, frente a 0,56 y 3,2 de usar la tasa comunal de 2017 y 2022 como predicción. Los resultados comunales del tablero son fuera de muestra por hogar pero mezclan los tres años en el entrenamiento.

## 7. Impacto en el dashboard

| Indicador | Avance 2 | Ahora |
|---|---|---|
| Personas analizadas | 121.523 | 121.523 |
| AUC-ROC fuera de muestra (CV, todos los datos) | 0,800 | 0,803 |
| Riesgo predicho RM 2017 / 2022 / 2024 | 9,5 % / 8,7 % / 8,1 % | 8,7 % / 8,9 % / 8,8 % |
| Correlación entre comunas 2017 / 2022 / 2024 | 0,85 / 0,85 / 0,83 | 0,76 / 0,84 / 0,74 |
| Mayor riesgo 2024 | Independencia (17,6 %), Estación Central, Santiago, Recoleta | Independencia (20,0 %), Santiago (16,7 %), Estación Central (16,5 %), Quinta Normal y Recoleta (13,5 %) |

La tasa observada no cambia (10,8 %, 8,1 % y 7,2 %). Las cifras del Avance 2 corresponden a la configuración de profundidad 12 y al ingreso nominal.

## 8. Qué cambió frente al Avance 2 y por qué

| Cambio | Motivo |
|---|---|
| Ingreso: `quintil_ingreso` en lugar de `ytotcorh` nominal | Observación del profesor: el ingreso en pesos de 2017 y de 2024 no es comparable por la inflación. Costo: 0,003 a 0,004 de AUC, menos que la desviación entre folds. |
| Búsqueda repetida con los datos finales | Antes, las secciones 3 y 4 venían de una corrida con la limpieza anterior. Ahora todo sale del mismo código y los mismos datos. |
| Modelo final: profundidad 6 en lugar de 12 | La regla de selección sin 2024 (sección 5). Cambió el riesgo comunal del tablero. |
| Random Forest y Regresión Logística equivalentes | Con el modelo final el Random Forest ya no queda bajo la Regresión Logística (antes -0,005; ahora +0,0025), y ninguna diferencia es significativa en la validación cruzada. En 2024 el Random Forest sí supera a la Regresión Logística (+0,009). |
| Intervalos y diferencias por bootstrap por hogar | Evita tratar a las personas de un hogar como independientes. |
| Referencia sin agrupar recalculada | La cifra de la filtración usaba datos anteriores. |
| Factor de expansión: solo sensibilidad | No se usa para entrenar (ver `reports/corrida_unificada.json`, sección `final.ponderado`). |
| Etiquetas del Censo: `MAT_TECHO` mide los muros y `MAT_PAREDES` el techo | Confirmado con los datos (correlación de 0,89 a 0,96 entre `MAT_TECHO_PROP_k` y la proporción de hogares CASEN con muros `v2 = k`). Los nombres de columna se conservan; las etiquetas visibles se corrigieron. |

## 9. Cómo reproducir

```bash
python main.py --sin-limpieza                          # modelos, SHAP, exportación del modelo, riesgo comunal y tablero
python -m src.tuning                                   # búsqueda de hiperparámetros (~1,5 h en 12 núcleos)
python -m src.corrida_unificada --etapa todo --cache <carpeta> --salida reports/corrida_unificada.json
python -m src.exportar_modelo                          # solo la sección "Modelo y explicación" del tablero
python -m src.agregacion_comunal                       # solo el riesgo comunal
python -m dashboard.build                              # solo el tablero
```

Los CASEN procesados deben incluir las columnas `id_hogar`, `quintil_ingreso` y `factor_expansion`.

## 10. Limpieza de datos (vigente desde el 22/10/2026)

- **Variable objetivo.** 410 personas de la RM no tienen dato de hacinamiento (237 en 2017, 124 en 2022 y 49 en 2024) y se excluyen: la variable objetivo no se imputa.
- **Escolaridad de menores de 15 años.** CASEN la mide desde los 15 años: escolaridad = 0 y un indicador `esc_no_aplica` = 1 (21.790 personas, 17,9 %). La correlación de escolaridad del tablero se calcula solo con personas de 15 años o más.
- **Códigos CASEN entre años.** Según los libros de códigos, significan lo mismo en 2017, 2022 y 2024, salvo `v1 = 6`, que desde 2022 incluye además "galpón o espacio subdividido".
- **Contexto comunal.** 58 variables del Censo 2017, de las cuales 21 son promedios comunales de dormitorios, personas y hogares por vivienda; el aporte del bloque se evalúa en la ablación de `reports/corrida_unificada.json`.
