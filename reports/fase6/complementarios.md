# Análisis complementarios de la revisión final

Generado por `python -m src.analisis_complementarios`. Cifras en `reports/fase6/complementarios.json`. Salvo que se diga otra cosa: matriz final (121.523 personas, 40.832 hogares, 68 variables), 5 particiones StratifiedGroupKFold por hogar (año-folio), semilla 42, RF final (profundidad 6, 400 árboles, hoja 5, división 5, max_features 0,5, pesos de clase), RL actual (Pipeline con StandardScaler, C = 0,01, pesos de clase), IC 95 % por bootstrap de hogares (percentiles), DE entre particiones con ddof = 0.

## I3 · Factor de los intervalos de Wilson

- Suma de m² sobre suma de m = **3,79** (tamaño medio 2,98 personas por hogar; 40.832 hogares, 121.523 personas). Su raíz es **1,95**, frente a √2,98 = 1,73.
- Por año: 2017: 3,97 (raíz 1,99); 2022: 3,70 (raíz 1,92); 2024: 3,69 (raíz 1,92).
- Por comuna y año (156 celdas del tablero), la raíz va de 1,62 a 2,24 (mediana 1,97; percentiles 10 y 90: 1,82 y 2,09).
- Significado: si todos los integrantes comparten la condición, los intervalos de Wilson por persona son unas 1,9 veces más estrechos de lo que corresponde (no 1,7). Texto sugerido: "al menos 1,9 veces".
- Cálculo: m_h = personas del hogar h en la matriz final (121.523 personas, 40.832 hogares). Si todos los integrantes comparten la condición (correlación intraclase 1), el efecto de diseño de una proporción por persona es suma(m_h^2)/suma(m_h); el intervalo de Wilson por persona debe ensancharse por su raíz. También por año y por comuna-año (las celdas del tablero).

## F3 · Tabla 3.3 con dos decimales

- Prevalencia por personas con dos decimales: 2017: 10,82 %; 2022: 8,10 %; 2024: 7,24 %; total: 8,76 %.
- Por hogares: 2017: 7,37 %; 2022: 5,32 %; 2024: 4,71 %; total: 5,79 %.
- Nada que calcular para F3: se entregan las prevalencias de la Tabla 3.3 con dos decimales para unificar.

## D1 · Regresión Logística con variables indicadoras

- Nominales con indicadoras: ten_viv, v1, v2, r1a. ten_viv (4 categorías de tenencia), v1 (10 tipos de vivienda), v2 (material de muros; incluye el código 9 'no sabe', que no es un nivel) y r1a (3 categorías de nacionalidad) no tienen orden ni distancia entre códigos. allega_int, allega_ext y esc_no_aplica son 0/1 (la indicadora es la propia variable), quintil_ingreso es ordinal con pasos iguales, edad y esc son cuantitativas y las 58 del Censo son proporciones o estadísticos.
- C elegido con la búsqueda de src.tuning (grilla del proyecto más 0,001 y 0,003): **0,01** (AUC 0,8073 en la partición de búsqueda).
- Validación cruzada (Tabla 4.1): AUC por partición 0,8113, 0,7977, 0,7928, 0,8032, 0,8081; media ± DE **0,803 ± 0,007**; AUC global **0,8026** [0,795; 0,811]; PP por partición 0,290 ± 0,017; PP global 0,289 [0,271; 0,306]; F1 con umbral 0,5 0,316 ± 0,015; umbral de validación 0,68 ± 0,02; F1 / precisión / exhaustividad 0,349 / 0,275 / 0,479.
- RF − RL con indicadoras: **0,0005** [-0,0038; 0,0051], p = 0,788 (PP: -0,0075 [-0,0188; 0,0038], p = 0,194).
- RL con indicadoras − RL actual: **0,0020** [0,0003; 0,0036], p = 0,028.
- Control: RF − RL actual = 0,0025 [-0,0019; 0,0069], p = 0,284 (reproduce la Tabla 4.1).
- Ajuste comunal (Tabla 3.8), correlación / error: 2017: 0,84 / 2,36; 2022: 0,82 / 2,06; 2024: 0,78 / 1,97.
- Predicción de 2024 entrenando con 2017 y 2022 (Tabla 4.2): AUC **0,798** [0,782; 0,812]; PP 0,244 [0,217; 0,274]; cinco submuestras 0,797 ± 0,001; umbral 0,64 con F1 / precisión / exhaustividad 0,310 / 0,218 / 0,539; ajuste comunal 2024 0,61 / 2,76.
- En 2024: RF − RL con indicadoras 0,0056 [-0,0024; 0,0127], p = 0,140; RL con indicadoras − RL actual 0,0038 [0,0014; 0,0062], p = 0,004 (control RF − RL: 0,0093 [0,0015; 0,0167]).
- Ablación (Tabla 4.6), RL con indicadoras, Solo CASEN (10): 0,800 ± 0,008; PP 0,285; error comunal 2,9 / 2,3 / 2,7.
- Ablación (Tabla 4.6), RL con indicadoras, CASEN y Censo sin las 21 (47): 0,803 ± 0,006; PP 0,289; error comunal 2,5 / 2,2 / 2,2.
- Aporte del Censo con indicadoras (CASEN y Censo − solo CASEN): 0,0022 [-0,0009; 0,0049]; en 2024: 0,0039 [-0,0003; 0,0081].

Razones de chances (OR) con IC 95 %. Regresión logística sin penalización ni pesos de clase, ajustada una vez con las 121.523 personas: las 10 variables de CASEN (nominales como indicadoras, referencia = categoría más frecuente; categorías con menos de 100 personas agrupadas) y efectos fijos de las 52 comunas en lugar del Censo (las 58 proporciones del Censo son colineales entre sí). IC 95 % de Wald con errores robustos por conglomerado (hogar). Es un modelo de interpretación, no el de la Tabla 4.1.

| Variable | Categoría o unidad | Referencia | OR [IC 95 %] (con comuna) | OR (solo CASEN) | Personas |
|---|---|---|---|---|---|
| Tenencia de la vivienda | Arrendada | Propia | 1,88 [1,65; 2,14] | 1,77 | 32.251 |
| Tenencia de la vivienda | Cedida | Propia | 2,35 [2,04; 2,70] | 2,32 | 15.315 |
| Tenencia de la vivienda | Poseedor / ocupante irregular, usufructo u otro | Propia | 1,86 [1,45; 2,38] | 1,82 | 3.652 |
| Tipo de vivienda | otros códigos con menos de 100 personas (8, 9, 10) | 2. Casa pareada por un lado | 2,02 [0,47; 8,66] | 2,22 | 51 |
| Tipo de vivienda | 1. Casa aislada (no pareada) | 2. Casa pareada por un lado | 0,71 [0,60; 0,83] | 0,69 | 34.224 |
| Tipo de vivienda | 3. Casa pareada por ambos lados | 2. Casa pareada por un lado | 1,09 [0,93; 1,27] | 1,13 | 17.221 |
| Tipo de vivienda | 4. Departamento en edificio con ascensor | 2. Casa pareada por un lado | 1,66 [1,33; 2,08] | 1,61 | 14.661 |
| Tipo de vivienda | 5. Departamento en edificio sin ascensor | 2. Casa pareada por un lado | 1,42 [1,19; 1,69] | 1,37 | 14.355 |
| Tipo de vivienda | 6. Pieza en casa antigua, en conventillo, en galpón o espacio subdividido | 2. Casa pareada por un lado | 3,64 [2,58; 5,13] | 3,69 | 603 |
| Tipo de vivienda | 7. Mediagua, mejora o vivienda de emergencia | 2. Casa pareada por un lado | 2,66 [1,67; 4,24] | 2,67 | 373 |
| Material de los muros | otros códigos con menos de 100 personas (6, 9) | 2. Albañilería (bloque de cemento, piedra o ladrillo) | 1,11 [0,23; 5,27] | 0,86 | 45 |
| Material de los muros | 1. Hormigón armado | 2. Albañilería (bloque de cemento, piedra o ladrillo) | 0,81 [0,69; 0,97] | 0,75 | 28.479 |
| Material de los muros | 3. Tabique forrado por ambas caras (madera, acero, lata u otro) | 2. Albañilería (bloque de cemento, piedra o ladrillo) | 1,47 [1,26; 1,71] | 1,46 | 15.525 |
| Material de los muros | 4. Tabique sin forro interior (madera u otro) | 2. Albañilería (bloque de cemento, piedra o ladrillo) | 2,00 [1,48; 2,70] | 1,96 | 2.161 |
| Material de los muros | 5. Adobe, barro, quincha, pirca u otro artesanal tradicional | 2. Albañilería (bloque de cemento, piedra o ladrillo) | 1,68 [1,24; 2,27] | 1,78 | 1.965 |
| Nacionalidad | 2. Chile y otro país | 1. Chile (exclusivamente) | 1,35 [1,02; 1,78] | 1,16 | 1.883 |
| Nacionalidad | 3. Otro país (extranjeros) | 1. Chile (exclusivamente) | 2,55 [2,26; 2,87] | 2,79 | 9.891 |
| Allegamiento interno | con frente a sin allegamiento interno |  | 2,49 [2,24; 2,77] | 2,61 | 121.523 |
| Allegamiento externo | con frente a sin allegamiento externo |  | 2,74 [2,29; 3,28] | 2,75 | 121.523 |
| Quintil de ingreso del hogar dentro de cada año | por cada quintil más |  | 0,83 [0,80; 0,86] | 0,79 | 121.523 |
| Años de escolaridad | por cada año de escolaridad |  | 0,92 [0,91; 0,93] | 0,91 | 121.523 |
| Escolaridad no aplica (menor de 15) | menor de 15 (escolaridad = 0) frente a 15 o más |  | 0,44 [0,39; 0,51] | 0,41 | 121.523 |
| Edad | por cada 10 años de edad |  | 0,76 [0,75; 0,77] | 0,76 | 121.523 |

## D2 · Error comunal medio de 2017 y 2022 con tres decimales

| Configuración | Error 2017 | Error 2022 | Media 2017-2022 | Error 2024 |
|---|---|---|---|---|
| Profundidad 12, hoja 5 | 2,155 | 1,967 | **2,061** | 1,986 |
| Profundidad 12, hoja 1 | 2,133 | 1,998 | **2,065** | 2,026 |
| RL actual (C = 0,01) | 2,389 | 2,063 | **2,226** | 1,979 |
| RF final (profundidad 6) | 2,485 | 2,084 | **2,285** | 2,285 |
| Tasa comunal observada | 2,813 | 1,760 | **2,287** | 2,131 |
| RL con indicadoras | 2,359 | 2,060 | **2,209** | 1,970 |

- La RL (AUC global 0,8006) queda dentro de la banda de una desviación (límite 0,7967). Si fuera candidata, la regla elegiría **lr_c0_01** con ddof = 0 y **d12_h5** con ddof = 1.
- Las dos variantes de profundidad 12 no empatan con tres decimales: hoja 5 = 2,061 y hoja 1 = 2,065 puntos.
- Cálculo: Error medio comunal (puntos porcentuales, ponderado por personas) de la probabilidad calibrada fuera de muestra, desde reports/corrida_unificada.json (etapa candidatas); promedio simple de 2017 y 2022.

## D3 · La regla con desviación muestral (ddof = 1)

- Particiones del RF final: 0,8092, 0,7988, 0,7933, 0,8072, 0,8094. DE poblacional (ddof = 0) **0,0064**; DE muestral (ddof = 1) **0,0072**.
- Con ddof = 0 la regla elige **tuning** (equivalentes: tuning). La profundidad 12 con hoja 5 queda 0,0068 bajo la mejor y se descarta por 0,0004.
- Con ddof = 1 la regla elige **d12_h5** (equivalentes: d12_h5, tuning): la profundidad 12 con hoja 5 entra con un margen de 0,0004 y gana por error comunal 2017-2022 (2,061 frente a 2,285 puntos). La hoja 1 sigue fuera (margen -0,0017).
- Cálculo: cu.elegir_configuracion con los datos de la etapa candidatas de reports/corrida_unificada.json, cambiando solo la desviación de cada candidata por la de sus 5 particiones con ddof = 1.

## D5 · Datos faltantes antes de imputar y ámbito de cada ajuste

| Variable | 2017 nacional | 2017 RM | 2022 nacional | 2022 RM | 2024 nacional | 2024 RM |
|---|---|---|---|---|---|---|
| ten_viv | 0,00 % | 0,00 % | 0,00 % | 0,00 % | 0,00 % | 0,00 % |
| allega_int | 0,00 % | 0,00 % | 0,00 % | 0,00 % | 0,00 % | 0,00 % |
| allega_ext | 0,00 % | 0,00 % | 0,00 % | 0,00 % | 0,00 % | 0,00 % |
| ytotcorh | 0,00 % | 0,00 % | 0,00 % | 0,00 % | 0,00 % | 0,00 % |
| r1a | 0,00 % | 0,00 % | 0,00 % | 0,00 % | 0,00 % | 0,00 % |
| esc | 0,57 % (15+) | 0,53 % (15+) | 0,68 % (15+) | 0,77 % (15+) | 0,28 % (15+) | 0,25 % (15+) |
| edad | 0,00 % | 0,00 % | 0,00 % | 0,00 % | 0,00 % | 0,00 % |
| v1 | 0,00 % | 0,00 % | 0,00 % | 0,00 % | 0,00 % | 0,00 % |
| v2 | 0,00 % | 0,00 % | 0,00 % | 0,00 % | 0,00 % | 0,00 % |
| region | 0,00 % | 0,00 % | 0,00 % | 0,00 % | 0,00 % | 0,00 % |

- 2017: 215.689 personas con variable objetivo en la muestra nacional y 42.364 en la RM; sin variable objetivo excluidas: 750 (RM 237). Escolaridad sin dato en la RM: 8.138 menores de 15 (por diseño) y 182 de 15 o más. Códigos 9/98/99 en la RM: {'ten_viv': {}, 'r1a': {}, 'v1': {'9': 25}, 'v2': {'9': 15}}.
- 2022: 201.961 personas con variable objetivo en la muestra nacional y 38.550 en la RM; sin variable objetivo excluidas: 270 (RM 124). Escolaridad sin dato en la RM: 6.844 menores de 15 (por diseño) y 243 de 15 o más. Códigos 9/98/99 en la RM: {'ten_viv': {}, 'r1a': {}, 'v1': {}, 'v2': {}}.
- 2024: 218.205 personas con variable objetivo en la muestra nacional y 40.609 en la RM; sin variable objetivo excluidas: 162 (RM 49). Escolaridad sin dato en la RM: 6.808 menores de 15 (por diseño) y 84 de 15 o más. Códigos 9/98/99 en la RM: {'ten_viv': {}, 'r1a': {}, 'v1': {}, 'v2': {}}.
- Imputación: src/data_cleaning.py::procesar_casen, por año y sobre la muestra nacional, antes de filtrar la Región Metropolitana y antes de cualquier partición. KNNImputer (k = 5, pesos por distancia) para region, ten_viv, r1a, v1 y v2, usando solo esas cinco columnas y ajustado en una muestra de hasta 20.000 filas completas (semilla 42); mediana nacional del año para ytotcorh, esc (solo 15 años o más: mediana de ese grupo), edad, allega_int y allega_ext. No usa la variable objetivo. El quintil de ingreso se calcula después, sobre los hogares de la región en cada año.
- En CASEN los códigos 9, 98 y 99 no se convierten en faltantes (detectar_codigos_casen solo informa); quedan como una categoría más (por ejemplo v2 = 9 'no sabe').
- Estandarización: Dentro del Pipeline de la Regresión Logística (src/models.py::construir_pipeline_lr): el StandardScaler se ajusta con cada partición de entrenamiento.
- Censo: El microdato de viviendas del Censo 2017 se imputa (KNN para las categóricas, mediana para P04) sobre las viviendas de la región antes de agregar por comuna (src/data_cleaning.py::procesar_censo2017).
- Cálculo: CSV crudos de data/raw/CASEN/<año>/ con los pasos de src.data_cleaning.procesar_casen previos a la imputación (renombre, selección de columnas, tipos, rangos: ingreso y allegamiento negativos a NaN, y exclusión de personas sin variable objetivo). Porcentaje sobre personas con variable objetivo, en la muestra nacional (ámbito de la imputación) y en la Región Metropolitana.

## D10 · Zona baja de C de la Regresión Logística actual

| C | AUC global | AUC por partición (media ± DE) | PP global |
|---|---|---|---|
| 0,001 | 0,8003 | 0,8003 ± 0,0073 | 0,2831 |
| 0,003 | 0,8006 | 0,8007 ± 0,0075 | 0,2823 |
| 0,01 | 0,8006 | 0,8007 ± 0,0076 | 0,2815 |
| 0,03 | 0,8005 | 0,8006 ± 0,0079 | 0,2810 |
| 0,1 | 0,8002 | 0,8003 ± 0,0082 | 0,2808 |
| 1 | 0,8000 | 0,8000 ± 0,0084 | 0,2805 |

- Entre C = 0,001 y C = 0,03 el AUC global varía 0,0004, frente a una DE entre particiones de 0,0076: la zona baja es plana.
- Diferencias pareadas con C = 0,01 (bootstrap por hogar): C = 0,001: -0,0004 [-0,0011; 0,0004]; C = 0,003: -0,0000 [-0,0004; 0,0004]; C = 0,03: -0,0001 [-0,0004; 0,0002]; C = 0,1: -0,0004 [-0,0009; 0,0001]; C = 1: -0,0007 [-0,0013; 0,0000].
- Búsqueda de src.tuning con la grilla extendida (70 % de entrenamiento): elige C = 0,01 (AUC 0,8054); 0,001: 0,8048; 0,003: 0,8053; 0,01: 0,8054; 0,03: 0,8053; 0,1: 0,8050; 0,3: 0,8047; 1: 0,8045; 3: 0,8044; 10: 0,8043.
- Cálculo: Regresión Logística actual (códigos, StandardScaler, pesos de clase) con las mismas 5 particiones por hogar de la corrida unificada, para cada C; AUC global fuera de muestra y media ± DE (ddof = 0). Además se repite la búsqueda de src.tuning (70 % de entrenamiento, 5 particiones por hogar) con la grilla del proyecto más 0,001 y 0,003.

## D13 · Tasa comunal observada (sin modelo)

- Para cada partición k, la tasa de hacinamiento de cada comuna se calcula con las personas de las otras 4 particiones, juntando 2017, 2022 y 2024, y se asigna a todas las personas de la partición k (si la comuna no tuviera personas fuera de k, se usa la tasa global de esas 4 particiones). Es fuera de partición: ningún hogar contribuye a su propia predicción. El AUC-ROC (0,627) es el de esa puntuación por persona. Para el ajuste comunal se promedia por comuna y año y se compara con la tasa observada del año (metricas_comunales). No se calibra: ya es una tasa.
- Verificación: AUC-ROC 0,6275; correlación / error 2017 0,80 / 2,81, 2022 0,84 / 1,76, 2024 0,78 / 2,13 (las cifras de las Tablas 3.8 y 4.6).
- Contraste: calculada con las mismas personas y por año, la correlación es 1,00 y el error 0,00; con las mismas personas pero juntando los años, error 2017 2,80 puntos.
- Si la tasa se calculara con las mismas personas y por año, la correlación sería 1 y el error 0. La versión usada no llega a eso por dos razones: es fuera de partición y junta los tres años, así que en cada año arrastra la diferencia de nivel entre rondas.
- Código: src/evaluacion_robusta.py::tasa_comunal_fuera_de_fold, llamada en src/corrida_unificada.py (etapa_candidatas para la Tabla 3.8 y etapa_ablacion para la Tabla 4.6) con las mismas 5 particiones por hogar.

## D14 · Correlación comunal, réplicas y umbral

- Correlación del ajuste comunal: Pearson sin ponderar entre comunas (pandas Series.corr, método por defecto): cada una de las 52 comunas pesa lo mismo. Se correlaciona, por año, la tasa observada de la comuna con la media de la probabilidad calibrada (isotónica cruzada) de sus personas (src/evaluacion_robusta.py::metricas_comunales).
- Error medio: Media de |tasa observada - riesgo predicho| de las comunas del año, ponderada por el número de personas encuestadas de cada comuna en ese año (np.average con weights = n), por 100 (puntos porcentuales).
- En la etapa temporal, comunal_2024 (0,69 y 2,9 puntos de la sección 4.11.2) usa la misma función con una isotónica ajustada en el 15 % de hogares de 2017 y 2022 reservado; correlacion_comunal_2024_rf (0,628) usa la probabilidad cruda, sin calibrar.
- Réplicas bootstrap: Tabla 3.8 / candidatas (diferencias de AUC): 1.000; Tabla 4.1 / final (IC de AUC y PP, RF frente a RL): 1.000; Tabla 4.2 / temporal 2024: 1.000; Tabla 4.3 / captura y concentración (captura_con_ic): 500; Tabla 4.4 / modelo por hogar: 1.000; Tabla 4.5 / sensibilidad ponderada: 500; Tabla 4.6 / ablación (validación cruzada y 2024): 1.000.
- N_BOOT = 1000 en src/corrida_unificada.py para todos los bootstrap_por_hogar; captura_con_ic (Tabla 4.3) y sensibilidad_ponderada (Tabla 4.5) usan n_rep=500 fijo en etapa_final.
- Umbral de máximo F1: Sobre la probabilidad cruda: metricas_umbral_validacion entrena con el 85 % de los hogares de entrenamiento de cada partición, aplica umbral_por_f1 a predict_proba del modelo sin calibrar en el 15 % reservado y usa ese umbral en la partición de prueba (lo mismo en la etapa temporal). La calibración isotónica solo se usa para el riesgo comunal, la calibración y el tablero.
- El umbral medio del RF (0,65 en probabilidad cruda) corresponde a una probabilidad calibrada de alrededor de 15,8 % (mediana de las 1.965 personas a ±0,005 de ese valor); 18,9 % de las personas queda sobre el umbral.

## D16 · Particiones agrupadas por vivienda

- Sí existe id_vivienda en los CSV crudos de 2017, 2022 y 2024 (un folio, una vivienda: máximo 1).
- 39.362 viviendas y 40.832 hogares; 1.207 viviendas tienen más de un hogar (2.677 hogares, 6.977 personas). Con las particiones por hogar, 1.057 de esas viviendas quedan repartidas.
- RF final con particiones por vivienda: AUC global **0,8054** (por partición 0,806 ± 0,007), frente a 0,8031 por hogar; diferencia 0,0023 [0,0009; 0,0037], p = 0,000.
- Cálculo: id_vivienda de los CSV crudos de CASEN, cruzado por año y folio con la matriz final. RF final con StratifiedGroupKFold (5, semilla 42) agrupado por año-id_vivienda; bootstrap por vivienda.

## E1 · Bosque sin límite de profundidad con partición por hogar

- Bosque sin límite de profundidad: partición por persona **0,8877** (archivo: 0,8877); partición aleatoria por hogar **0,7582** (evaluar: 0,7582). Caída por filtración: 0,129.
- Control de la partición: el RF final en la misma partición por hogar da 0,7876 (tuning_resultados.json: 0,7876).
- Validación cruzada de 5 particiones por hogar (todas las personas): AUC global 0,7760; por partición 0,776 ± 0,007.
- Búsqueda agrupada (Tabla 3.7), combinaciones sin límite de profundidad evaluadas: aleatorio: class_weight {'n_estimators': 600, 'min_samples_split': 5, 'min_samples_leaf': 20, 'max_features': 0.5, 'max_depth': None} AUC 0,7988 ± 0,0188, class_weight {'n_estimators': 300, 'min_samples_split': 10, 'min_samples_leaf': 1, 'max_features': 'sqrt', 'max_depth': None} AUC 0,7801 ± 0,0139, smote+class_weight {'n_estimators': 600, 'min_samples_split': 2, 'min_samples_leaf': 20, 'max_features': 'log2', 'max_depth': None} AUC 0,7670 ± 0,0167, smote {'n_estimators': 600, 'min_samples_split': 5, 'min_samples_leaf': 10, 'max_features': 'log2', 'max_depth': None} AUC 0,7628 ± 0,0156, smote+class_weight {'n_estimators': 300, 'min_samples_split': 20, 'min_samples_leaf': 5, 'max_features': 'log2', 'max_depth': None} AUC 0,7571 ± 0,0148, smote+class_weight {'n_estimators': 200, 'min_samples_split': 5, 'min_samples_leaf': 2, 'max_features': 'sqrt', 'max_depth': None} AUC 0,7459 ± 0,0142, smote {'n_estimators': 400, 'min_samples_split': 10, 'min_samples_leaf': 1, 'max_features': 0.5, 'max_depth': None} AUC 0,7425 ± 0,0138, smote+class_weight {'n_estimators': 200, 'min_samples_split': 5, 'min_samples_leaf': 1, 'max_features': 'log2', 'max_depth': None} AUC 0,7339 ± 0,0119; temporal: class_weight {'n_estimators': 600, 'min_samples_split': 5, 'min_samples_leaf': 20, 'max_features': 0.5, 'max_depth': None} AUC 0,7970 ± 0,0104, class_weight {'n_estimators': 300, 'min_samples_split': 10, 'min_samples_leaf': 1, 'max_features': 'sqrt', 'max_depth': None} AUC 0,7821 ± 0,0100, smote+class_weight {'n_estimators': 600, 'min_samples_split': 2, 'min_samples_leaf': 20, 'max_features': 'log2', 'max_depth': None} AUC 0,7650 ± 0,0117, smote {'n_estimators': 600, 'min_samples_split': 5, 'min_samples_leaf': 10, 'max_features': 'log2', 'max_depth': None} AUC 0,7614 ± 0,0104, smote+class_weight {'n_estimators': 300, 'min_samples_split': 20, 'min_samples_leaf': 5, 'max_features': 'log2', 'max_depth': None} AUC 0,7565 ± 0,0094, smote+class_weight {'n_estimators': 200, 'min_samples_split': 5, 'min_samples_leaf': 2, 'max_features': 'sqrt', 'max_depth': None} AUC 0,7441 ± 0,0090, smote {'n_estimators': 400, 'min_samples_split': 10, 'min_samples_leaf': 1, 'max_features': 0.5, 'max_depth': None} AUC 0,7354 ± 0,0121, smote+class_weight {'n_estimators': 200, 'min_samples_split': 5, 'min_samples_leaf': 1, 'max_features': 'log2', 'max_depth': None} AUC 0,7323 ± 0,0098.
- Para la Figura 4.3: auc_persona = 0.8877, auc_hogar = 0.7582.
- Cálculo: RF de la búsqueda sin agrupar (cu.RF_SIN_AGRUPAR: 300 árboles, sin límite de profundidad, hoja 1, división 10, max_features 'sqrt', pesos de clase), entrenado y evaluado como las otras filas de la Tabla 4.7: partición aleatoria por hogar 70/15/15 de src.features.construir_matriz_ml (la de src.tuning) y AUC-ROC en el 15 % de prueba con src.tuning.evaluar. Se verifica la partición con el RF final (0,7876 en tuning_resultados.json) y se recalcula la partición por persona de la etapa sin_agrupar (0,8877).

## E5 · Diferencia pareada de captura

- predicciones_oof.csv: mismas filas y orden que la matriz final: sí; diferencia máxima con el RF final recalculado 0,000000000000; AUC del archivo 0,8031 frente a 0,8031 de la corrida unificada.

| Personas de mayor riesgo | Captura RF | Captura RL | RF − RL [IC 95 %] | p |
|---|---|---|---|---|
| 10 % | 34,5 % | 35,9 % | -1,4 pts [-2,7; -0,3] | 0,018 |
| 20 % | 55,5 % | 56,7 % | -1,2 pts [-2,4; 0,1] | 0,078 |
| 30 % | 71,4 % | 70,6 % | 0,8 pts [-0,3; 1,7] | 0,144 |
- RF − RL con indicadoras: 10 %: -1,5 pts [-2,7; -0,3], p = 0,020; 20 %: -1,2 pts [-2,4; 0,0], p = 0,054; 30 %: 0,5 pts [-0,5; 1,5], p = 0,334.
- Cálculo: Predicciones fuera de muestra de las 5 particiones por hogar (RF final y RL actual, recalculadas y comparadas con data/output/predicciones_oof.csv). Captura = proporción de los casos que quedan en el 10, 20 y 30 % de personas de mayor riesgo; diferencia RF - RL con las mismas réplicas de hogares (bootstrap pareado, percentiles 2,5 y 97,5). (1.000 réplicas).

## E7 · AUC-ROC univariado

| Variable (CASEN) | AUC fuera de muestra | Por partición (media ± DE) |
|---|---|---|
| edad | 0,668 | 0,668 ± 0,005 |
| esc | 0,650 | 0,650 ± 0,003 |
| ten_viv (indicadoras) | 0,641 | 0,644 ± 0,010 |
| quintil_ingreso | 0,629 | 0,629 ± 0,010 |
| esc_no_aplica | 0,595 | 0,596 ± 0,003 |
| r1a (indicadoras) | 0,580 | 0,579 ± 0,006 |
| allega_int | 0,573 | 0,580 ± 0,004 |
| v1 (indicadoras) | 0,571 | 0,574 ± 0,010 |
| v2 (indicadoras) | 0,554 | 0,559 ± 0,012 |
| allega_ext | 0,518 | 0,529 ± 0,006 |

- Censo, las diez de mayor AUC univariado: TIPO_VIVIENDA_PROP_4 0,615; TIPO_VIVIENDA_PROP_3 0,580; MAT_PAREDES_PROP_5 0,577; MAT_TECHO_PROP_5 0,573; TIPO_VIVIENDA_PROP_7 0,568; MAT_PAREDES_PROP_1 0,564; MAT_PAREDES_PROP_6 0,559; MAT_PAREDES_PROP_4 0,559; MAT_PISO_PROP_4 0,552; MAT_PISO_PROP_2 0,552.
- Censo, las de mayor importancia SHAP: TIPO_VIVIENDA_PROP_4 0,615; MAT_PAREDES_PROP_6 0,559; MAT_PISO_PROP_1 0,552; MAT_PAREDES_PROP_4 0,559; MAT_PISO_PROP_5 0,542.
- Rango de las 58 del Censo: 0,478 a 0,615; el modelo completo llega a 0,803.
- Cálculo: Regresión Logística de una sola variable (Pipeline del proyecto, C = 0,01, pesos de clase; indicadoras si la variable es nominal) con las mismas 5 particiones por hogar; AUC-ROC global de las predicciones fuera de muestra. auc_directo_sin_modelo = max(AUC, 1 - AUC) de la variable cruda.

## E8 · El Censo reemplazado por la comuna

| Variables (RF final) | AUC global [IC 95 %] | AUC por partición | PP | Error comunal 2017 / 2022 / 2024 |
|---|---|---|---|---|
| CASEN y Censo (68) | 0,8031 [0,796; 0,810] | 0,804 ± 0,006 | 0,281 | 2,49 / 2,08 / 2,29 |
| Solo CASEN (10) | 0,8051 [0,798; 0,812] | 0,805 ± 0,007 | 0,284 | 2,85 / 2,33 / 2,65 |
| CASEN y comuna como indicadoras (62) | 0,8052 [0,798; 0,812] | 0,806 ± 0,007 | 0,282 | 2,74 / 2,23 / 2,56 |
| CASEN y tasa comunal fuera de partición (11) | 0,8065 [0,800; 0,814] | 0,807 ± 0,007 | 0,287 | 2,44 / 1,95 / 2,22 |

- casen_comuna_indicadoras - casen_censo: 0,0021 [-0,0002; 0,0045], p = 0,062
- casen_tasa_comunal - casen_censo: 0,0033 [0,0018; 0,0050], p = 0,000
- casen_comuna_indicadoras - solo_casen: 0,0001 [-0,0006; 0,0008], p = 0,826
- casen_tasa_comunal - solo_casen: 0,0013 [-0,0006; 0,0032], p = 0,160
- casen_censo - solo_casen: -0,0020 [-0,0048; 0,0005], p = 0,136
- Cálculo: RF final (mismos hiperparámetros y particiones). Variantes: las 10 de CASEN con 52 indicadoras de comuna en lugar de las 58 del Censo; y las 10 de CASEN con la tasa observada de la comuna calculada fuera de partición (en la prueba, la tasa del entrenamiento; en el entrenamiento, la de las otras 4 subparticiones internas por hogar, para no usar la propia etiqueta).

## G11 · Verificación de materiales

- MAT_TECHO (P03A, muros) frente a v2 de CASEN: de 0,07 a 0,96 en todas sus categorías; de 0,74 a 0,96 en las categorías 1 a 5; sobre 0,85 en las categorías 1, 2, 3, 5.
- MAT_PAREDES (P03B, techo): de -0,60 a 0,53.
- Detalle: MAT_TECHO 1: 0,96, MAT_TECHO 2: 0,89, MAT_TECHO 3: 0,95, MAT_TECHO 4: 0,74, MAT_TECHO 5: 0,92, MAT_TECHO 6: 0,07, MAT_PAREDES 1: 0,03, MAT_PAREDES 2: -0,60, MAT_PAREDES 3: 0,53, MAT_PAREDES 4: 0,37, MAT_PAREDES 5: 0,39, MAT_PAREDES 6: 0,08.
- Cálculo: src.censo_variables.verificar_materiales (correlación de Pearson entre comunas de la proporción censal de la categoría k y la proporción de personas CASEN con v2 = k, 3 años juntos).

## G12 · Búsqueda temporal sin agrupar (histórica)

- Esquema temporal de la búsqueda sin agrupar: AUC-ROC en validación cruzada por persona **0,9368** ± 0,0036 y **0,7414** al predecir 2024 (PP 0,1912). Se confirma 0,937 y 0,741.
- Configuración: {'n_estimators': 200, 'min_samples_split': 5, 'min_samples_leaf': 1, 'max_features': 'log2', 'max_depth': None}, balanceo smote+class_weight.
- Versión de los datos: el archivo tiene 81.275 personas de entrenamiento y 40.658 de prueba; la corrida final tiene 80.914 y 40.609. Es la versión anterior de los datos (misma versión: no).
- Fecha: El JSON no guarda la fecha. reports/tuning_report.md (corrida unificada del 15 y 16/11/2026) dice que la búsqueda sin agrupar completa es la del 21/10/2026 y que no se repitió; el archivo se reescribió el 16/11/2026 (etapa sin_agrupar de src.corrida_unificada), que solo actualizó aleatorio.n, rf_entrega_final, rf_final_sin_agrupar y recalculado_fase6.
- Aviso: aleatorio.n del archivo tiene los tamaños de la partición por persona de los datos finales, pero aleatorio.modelos.random_forest y todo el bloque temporal son de la corrida del 21/10. En el esquema aleatorio histórico la misma búsqueda dio 0,9173 en validación cruzada por persona y 0,9305 en prueba por persona.
- Ojo: 0,741 coincide por azar con el AUC-ROC por hogar de la configuración inicial de la Tabla 4.7 (0,7411); son cifras distintas.
