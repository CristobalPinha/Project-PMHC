# Dirección de los efectos SHAP del Random Forest final

Generado por `python -m src.shap_direccion` (2026-12-11T01:14:50). Observaciones E2, M5, D15 y G9 de la revisión. Las cifras describen asociaciones que usa el modelo, no efectos causales.

## Reproducción de la Tabla 4.8

Mismo modelo (partición aleatoria por hogar, profundidad 6, `class_weight='balanced'`), misma muestra (3.000 personas de prueba, semilla 42) y mismo `TreeExplainer`. Diferencia máxima con `corrida_unificada.json`: 6.94e-18 (reproduce: sí).

## M5 · Modo de TreeSHAP, salida y unidades

- Modo: `feature_perturbation = "tree_path_dependent"`, sin datos de fondo (shap 0.54.1). Es el modo dependiente de la ruta del árbol: la esperanza condicional se aproxima con la cobertura de cada nodo en el entrenamiento.
- Salida explicada: `model_output = "raw"`, que en un `RandomForestClassifier` es la probabilidad de `predict_proba`. Es la probabilidad **cruda** del bosque con pesos de clase, no la calibrada ni log-odds. La suma de los SHAP más el valor base reproduce `predict_proba` con error máximo 6.0e-14.
- Valor base: 0,5000. Es la media de las hojas ponderada por su cobertura en el entrenamiento con los pesos `balanced` (media de las raíces de los árboles: 0,5000), no la prevalencia (8,90 %) ni la media de la probabilidad cruda en la muestra (0,3722). Por eso los SHAP de una persona típica suman −0,128 en promedio.
- Unidades de la Tabla 4.8 y la Figura 4.4: media de |ϕ| en probabilidad cruda. 0,1018 (tenencia) son unos 10 puntos porcentuales de probabilidad sin calibrar.

Sensibilidad con TreeSHAP intervencional (esperanza marginal, 100 personas de fondo del entrenamiento, 1.000 personas explicadas): Spearman entre rankings de las 68 variables 0,993; coinciden 10 de las 10 primeras; el Censo suma 0,0603 frente a 0,0554 en el modo por ruta. El signo de la media por categoría coincide en tenencia de la vivienda (sí), allegamiento interno (sí), nacionalidad (sí), quintil de ingreso (no).

## E2 · Dirección de los efectos

Media de SHAP por categoría o tramo (probabilidad cruda; positivo = la categoría eleva la probabilidad predicha respecto del valor base). Muestra de 3.000 personas.

### Tenencia de la vivienda (`ten_viv`, media |ϕ| 0,1018)

| Categoría o tramo | n | SHAP medio | p10 a p90 | Positivos |
|---|---:|---:|---:|---:|
| Propia | 1.700 | −0,1066 | −0,138 a −0,064 | 0 % |
| Arrendada | 808 | +0,0961 | +0,047 a +0,132 | 100 % |
| Cedida | 414 | +0,0952 | +0,067 a +0,115 | 99 % |
| Poseedor/ocupante irregular, usufructo u otro | 78 | +0,0921 | +0,067 a +0,113 | 100 % |

Elevan la probabilidad predicha: Arrendada (+9,6); Cedida (+9,5); Poseedor/ocupante irregular, usufructo u otro (+9,2). La reducen: Propia (−10,7). Media de SHAP en puntos porcentuales de probabilidad cruda, respecto del valor base.

### Edad (`edad`, media |ϕ| 0,0805)

| Categoría o tramo | n | SHAP medio | p10 a p90 | Positivos |
|---|---:|---:|---:|---:|
| 0 a 14 años | 537 | +0,0645 | +0,042 a +0,091 | 100 % |
| 15 a 29 años | 686 | +0,0465 | +0,023 a +0,078 | 100 % |
| 30 a 44 años | 623 | +0,0353 | +0,014 a +0,062 | 93 % |
| 45 a 59 años | 569 | −0,1056 | −0,169 a −0,049 | 0 % |
| 60 años o más | 585 | −0,1565 | −0,210 a −0,091 | 0 % |

Elevan la probabilidad predicha: 0 a 14 años (+6,5); 15 a 29 años (+4,6); 30 a 44 años (+3,5). La reducen: 60 años o más (−15,7); 45 a 59 años (−10,6). Media de SHAP en puntos porcentuales de probabilidad cruda, respecto del valor base.

### Años de escolaridad (`esc`, media |ϕ| 0,0683)

| Categoría o tramo | n | SHAP medio | p10 a p90 | Positivos |
|---|---:|---:|---:|---:|
| 0 a 8 años | 414 | +0,0350 | +0,024 a +0,049 | 100 % |
| 9 a 12 años | 1.001 | +0,0314 | +0,016 a +0,046 | 100 % |
| 13 a 16 años | 609 | −0,1158 | −0,168 a −0,069 | 0 % |
| 17 años o más | 439 | −0,1352 | −0,182 a −0,097 | 0 % |
| Menores de 15 años (escolaridad no aplica) | 537 | +0,0541 | +0,042 a +0,062 | 100 % |

Elevan la probabilidad predicha: Menores de 15 años (escolaridad no aplica) (+5,4); 0 a 8 años (+3,5); 9 a 12 años (+3,1). La reducen: 17 años o más (−13,5); 13 a 16 años (−11,6). Media de SHAP en puntos porcentuales de probabilidad cruda, respecto del valor base.

### Allegamiento interno (`allega_int`, media |ϕ| 0,0658)

| Categoría o tramo | n | SHAP medio | p10 a p90 | Positivos |
|---|---:|---:|---:|---:|
| Sin allegamiento interno | 2.234 | −0,0565 | −0,096 a −0,026 | 0 % |
| Con allegamiento interno | 766 | +0,0930 | +0,044 a +0,149 | 100 % |

Elevan la probabilidad predicha: Con allegamiento interno (+9,3). La reducen: Sin allegamiento interno (−5,6). Media de SHAP en puntos porcentuales de probabilidad cruda, respecto del valor base.

### Quintil de ingreso (`quintil_ingreso`, media |ϕ| 0,0316)

| Categoría o tramo | n | SHAP medio | p10 a p90 | Positivos |
|---|---:|---:|---:|---:|
| Quintil 1 (menor ingreso) | 438 | +0,0226 | +0,012 a +0,033 | 100 % |
| Quintil 2 | 485 | +0,0219 | +0,012 a +0,034 | 100 % |
| Quintil 3 | 644 | +0,0195 | +0,011 a +0,031 | 100 % |
| Quintil 4 | 732 | −0,0050 | −0,020 a +0,005 | 36 % |
| Quintil 5 (mayor ingreso) | 701 | −0,0804 | −0,132 a −0,046 | 0 % |

Elevan la probabilidad predicha: Quintil 1 (menor ingreso) (+2,3); Quintil 2 (+2,2); Quintil 3 (+1,9). La reducen: Quintil 5 (mayor ingreso) (−8,0); Quintil 4 (−0,5). Media de SHAP en puntos porcentuales de probabilidad cruda, respecto del valor base.

### Nacionalidad (`r1a`, media |ϕ| 0,0272)

| Categoría o tramo | n | SHAP medio | p10 a p90 | Positivos |
|---|---:|---:|---:|---:|
| Chile (exclusivamente) | 2.696 | −0,0203 | −0,035 a −0,012 | 0 % |
| Chile y otro país | 54 | +0,0177 | +0,007 a +0,037 | 100 % |
| Otro país (extranjeros) | 250 | +0,1034 | +0,058 a +0,155 | 100 % |

Elevan la probabilidad predicha: Otro país (extranjeros) (+10,3); Chile y otro país (+1,8). La reducen: Chile (exclusivamente) (−2,0). Media de SHAP en puntos porcentuales de probabilidad cruda, respecto del valor base.

### Escolaridad no aplica (menor de 15) (`esc_no_aplica`, media |ϕ| 0,0122)

| Categoría o tramo | n | SHAP medio | p10 a p90 | Positivos |
|---|---:|---:|---:|---:|
| 15 años o más | 2.463 | −0,0103 | −0,015 a −0,006 | 0 % |
| Menor de 15 años | 537 | +0,0209 | +0,010 a +0,029 | 100 % |

Elevan la probabilidad predicha: Menor de 15 años (+2,1). La reducen: 15 años o más (−1,0). Media de SHAP en puntos porcentuales de probabilidad cruda, respecto del valor base.

### Tipo de vivienda (`v1`, media |ϕ| 0,0117)

| Categoría o tramo | n | SHAP medio | p10 a p90 | Positivos |
|---|---:|---:|---:|---:|
| Casa aislada (no pareada) | 854 | −0,0198 | −0,038 a −0,010 | 0 % |
| Casa pareada por un lado | 981 | −0,0046 | −0,013 a +0,002 | 15 % |
| Casa pareada por ambos lados | 425 | +0,0090 | +0,004 a +0,018 | 100 % |
| Departamento en edificio con ascensor | 358 | +0,0059 | +0,004 a +0,009 | 100 % |
| Departamento en edificio sin ascensor | 357 | +0,0169 | +0,007 a +0,037 | 100 % |
| Otras categorías (menos de 30 personas cada una) | 25 | +0,0219 | +0,017 a +0,025 | 100 % |

Elevan la probabilidad predicha: Otras categorías (menos de 30 personas cada una) (+2,2); Departamento en edificio sin ascensor (+1,7); Casa pareada por ambos lados (+0,9); Departamento en edificio con ascensor (+0,6). La reducen: Casa aislada (no pareada) (−2,0); Casa pareada por un lado (−0,5). Media de SHAP en puntos porcentuales de probabilidad cruda, respecto del valor base.

### Censo: proporción comunal de piezas en casa antigua o conventillo (`TIPO_VIVIENDA_PROP_4`, media |ϕ| 0,0080)

| Categoría o tramo | n | SHAP medio | p10 a p90 | Positivos |
|---|---:|---:|---:|---:|
| Cuartil 1: 0,0 % a 0,3 % | 878 | −0,0187 | −0,046 a −0,001 | 0 % |
| Cuartil 2: 0,3 % a 0,6 % | 632 | −0,0015 | −0,003 a +0,000 | 11 % |
| Cuartil 3: 0,6 % a 1,4 % | 741 | −0,0008 | −0,002 a +0,001 | 29 % |
| Cuartil 4: 1,5 % a 6,2 % | 749 | +0,0074 | +0,000 a +0,019 | 91 % |

Elevan la probabilidad predicha: Cuartil 4: 1,5 % a 6,2 % (+0,7). La reducen: Cuartil 1: 0,0 % a 0,3 % (−1,9); Cuartil 2: 0,3 % a 0,6 % (−0,2); Cuartil 3: 0,6 % a 1,4 % (−0,1). Media de SHAP en puntos porcentuales de probabilidad cruda, respecto del valor base.

### Allegamiento externo (`allega_ext`, media |ϕ| 0,0063)

| Categoría o tramo | n | SHAP medio | p10 a p90 | Positivos |
|---|---:|---:|---:|---:|
| Sin allegamiento externo | 2.888 | −0,0041 | −0,007 a −0,002 | 0 % |
| Con allegamiento externo | 112 | +0,0623 | +0,033 a +0,111 | 100 % |

Elevan la probabilidad predicha: Con allegamiento externo (+6,2). La reducen: Sin allegamiento externo (−0,4). Media de SHAP en puntos porcentuales de probabilidad cruda, respecto del valor base.

### Explicaciones locales (Figura `fig_shap_local.png`)

**a) Perfil típico del 10 % de mayor riesgo predicho** (combinación más frecuente de tenencia, allegamiento, nacionalidad, tipo de vivienda y quintil en el decil de mayor probabilidad cruda; persona más cercana a la mediana de edad y escolaridad del grupo). Probabilidad cruda 0,761, calibrada ≈ 20,5 %; valor base 0,500.

- Tenencia de la vivienda: Arrendada → +0,101
- Edad: 13 años → +0,064
- Años de escolaridad: 0 (no aplica) → +0,053
- Contexto comunal (Censo 2017, 58 variables): valores de su comuna (no se muestran) → +0,035
- Nacionalidad: Chile (exclusivamente) → −0,030
- Menor de 15 (escolaridad no aplica): sí → +0,029
- Quintil de ingreso: Quintil 1 (menor ingreso) → +0,029
- Allegamiento interno: Sin allegamiento interno → −0,025
- Tipo de vivienda: Casa pareada por ambos lados → +0,006
- Allegamiento externo: Sin allegamiento externo → −0,002
- Material de los muros: Tabique forrado por ambas caras (madera, acero, lata u otro) → +0,001

**b) Perfil típico de riesgo intermedio (percentiles 40 a 60)** (misma regla en las personas entre los percentiles 40 y 60 de la probabilidad cruda). Probabilidad cruda 0,380, calibrada ≈ 6,7 %; valor base 0,500.

- Tenencia de la vivienda: Propia → −0,136
- Allegamiento interno: Sin allegamiento interno → −0,057
- Edad: 43 años → +0,057
- Años de escolaridad: 12 años → +0,035
- Quintil de ingreso: Quintil 3 → +0,022
- Nacionalidad: Chile (exclusivamente) → −0,014
- Tipo de vivienda: Casa pareada por un lado → −0,014
- Menor de 15 (escolaridad no aplica): no → −0,012
- Contexto comunal (Censo 2017, 58 variables): valores de su comuna (no se muestran) → +0,006
- Allegamiento externo: Sin allegamiento externo → −0,005
- Material de los muros: Hormigón armado → −0,001

### Lectura para la política habitacional

Entre las personas de la muestra, vivir en una vivienda arrendada se asocia con +9,6 puntos de probabilidad predicha y en una cedida con +9,5, frente a −10,7 en una propia; el allegamiento interno suma en promedio +9,3 puntos y su ausencia −5,6; los menores de 15 años reciben +6,5 puntos y las personas de 60 años o más −15,7; el quintil 1 de ingreso suma +2,3 y el quintil 5 −8,0; tener otra nacionalidad suma +10,3 puntos. Son asociaciones que el modelo usa para predecir, no efectos de intervenir cada variable: la tenencia, el allegamiento y la nacionalidad pueden actuar como indicadores de otras condiciones del hogar. Leídas así, orientan la focalización hacia hogares arrendatarios o cedidos, con allegamiento interno, con personas menores de 15 años y de menores ingresos, que es donde el modelo concentra el riesgo; la nacionalidad sirve para priorizar apoyo y no para excluir.

## D15 · Estabilidad entre los modelos de la validación cruzada

Cinco Random Forest con las particiones agrupadas por hogar de la corrida unificada y los mismos hiperparámetros, explicados sobre las 3.000 personas de la etapa shap (semilla 42, prueba de la partición aleatoria por hogar).

| Modelo | AUC de su partición (corrida) | Spearman con el final (68 var.) | Top 5 |
|---|---:|---:|---|
| cv1 | 0,8092 (0,8092) | 0,948 | ten_viv, edad, esc, allega_int, quintil_ingreso |
| cv2 | 0,7988 (0,7988) | 0,947 | ten_viv, edad, esc, allega_int, quintil_ingreso |
| cv3 | 0,7933 (0,7933) | 0,948 | ten_viv, edad, allega_int, esc, quintil_ingreso |
| cv4 | 0,8072 (0,8072) | 0,945 | ten_viv, edad, allega_int, esc, r1a |
| cv5 | 0,8094 (0,8094) | 0,941 | ten_viv, edad, esc, allega_int, r1a |

- Spearman entre pares de modelos (68 variables): mínimo 0,935, media 0,957. Frente al modelo final: mínimo 0,941.
- Con las 10 variables de CASEN más el Censo sumado (11 grupos): mínimo entre pares 0,973; frente al final, mínimo 0,982.
- Top 5 (68 variables): mismo conjunto en los seis modelos: no; mismo orden: no. Top 10 mismo conjunto: no.
- Control: cada modelo explicado con 3.000 personas de su propia partición de prueba da Spearman entre 0,999, 0,998, 1,000, 1,000, 0,999 con su ranking en la muestra común.

## G9 · Categorías de P01 del Censo 2017

| Código | Etiqueta | Registros en la RM |
|---:|---|---:|
| 1 | Casa | 1.600.392 |
| 2 | Departamento en edificio | 717.086 |
| 3 | Vivienda tradicional indígena (ruka, pae pae u otras) | 321 |
| 4 | Pieza en casa antigua o en conventillo | 30.098 |
| 5 | Mediagua, mejora, rancho o choza | 18.829 |
| 6 | Móvil (carpa, casa rodante o similar) | 308 |
| 7 | Otro tipo de vivienda particular | 9.084 |
| 8 | Vivienda colectiva (residencial, pensión, hogar de ancianos, etc.) | 2.324 |
| 9 | Operativo especial de personas en tránsito (no es una vivienda; inferido del microdato) | 9 |
| 10 | Operativo especial calle (no es una vivienda; inferido del microdato) | 39 |

- Categoría 4: "Pieza en casa antigua o en conventillo", según el cuestionario censal 2017 del INE (el tabulado del INE la abrevia "Pieza en casa antigua o conventillo").
- Códigos 8 a 10: 2.372 de 2.378.490 registros de la RM. El 8 (vivienda colectiva) está en el cuestionario. El 9 tiene 9 registros en 9 comunas (Colina, Estación Central, Isla de Maipo, Las Condes, Pudahuel, San Miguel, Santiago, Vitacura, Ñuñoa) con 1013 personas por registro; el 10, 39 registros, a lo más 1 por comuna, con 70 personas por registro. Ese patrón calza con el operativo especial de tránsito (terminales y aeropuerto) y el operativo calle que describe el INE; la asignación 9 = tránsito y 10 = calle es una inferencia del microdato y no se verificó en un libro de códigos.
- `N_VIVIENDAS` cuenta todos los registros del microdato de la comuna: viviendas particulares ocupadas y desocupadas (P01 = 1 a 7), viviendas colectivas (8) y los dos operativos especiales (9 y 10). Hay 212.584 viviendas particulares no ocupadas (P02 = 2 a 4) dentro del conteo.
- En los códigos 8 a 10, CANT_HOG vale 98 (no aplica). La limpieza convierte 98 a NaN solo en P01 a P05 y P04, no en CANT_HOG, así que esos 98 entran a las estadísticas comunales de N_HOGARES. Diferencia máxima en la media comunal de hogares por vivienda: 1,134 (Alhué).

Fuentes: INE (2017). Censo de Población y Vivienda 2017, cuestionario censal, pregunta 1 de observación (copia en IPUMS International, enum_form_cl2017a.pdf). INE (2018). Censo 2017: conceptos usados en cuadros estadísticos (tabulado 7.2 y población por tipo de operativo).

## Figuras

- `reports/figures/shap_beeswarm.png`: texto mínimo 8,5 pt con `width=\textwidth`.
- `reports/figures/shap_dependencia.png`: texto mínimo 8,5 pt con `width=\textwidth`.
- `reports/figures/shap_local.png`: texto mínimo 8,5 pt con `width=\textwidth`.
- `reports/figures/shap_dependencia_quintil_nacionalidad.png`: texto mínimo 8,5 pt con `width=\textwidth`.
