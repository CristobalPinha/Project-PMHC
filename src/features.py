"""Construcción de la matriz de Machine Learning: integración CASEN + Censo 2017.

Une las tres oleadas de CASEN (2017/2022/2024) con las variables comunales
del Censo 2017 mediante la llave ``comuna`` (código CUT de 5 dígitos), y
prepara los conjuntos de entrenamiento/validación/prueba para el modelado
(Sección 6 de las Reglas de Negocio del proyecto).

Ofrece dos esquemas de split:

- :func:`construir_matriz_ml` — aleatorio por hogar (70/15/15), mezclando
  las tres oleadas.
- :func:`construir_matriz_ml_temporal` — entrena con 2017+2022 y prueba en
  2024 (año que el modelo nunca vio), para auditar estabilidad temporal.
"""

from typing import List, Tuple

import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import GroupShuffleSplit

RANDOM_STATE = 42
DIRECTORIO_PROCESADOS = "data/processed"

RUTAS_CASEN = {
    2017: f"{DIRECTORIO_PROCESADOS}/casen_2017_processed_rm.csv",
    2022: f"{DIRECTORIO_PROCESADOS}/casen_2022_processed_rm.csv",
    2024: f"{DIRECTORIO_PROCESADOS}/casen_2024_processed_rm.csv",
}
RUTA_CENSO2017 = f"{DIRECTORIO_PROCESADOS}/censo2017_rm_distribucion_comunal.csv"

# Variable objetivo: hacinamiento = 2,5 o más personas por dormitorio (src.config.UMBRAL_HACINAMIENTO).
TARGET = "hh_d_hacina"

# Ingreso: al modelo entra el quintil del ingreso del hogar dentro de cada año
# (src.data_cleaning.agregar_ingreso_relativo). El ingreso nominal (ytotcorh) y el
# percentil quedan como columnas no predictivas; ``_separar_X_y(ingreso=...)``
# permite comparar las alternativas (src.comparar_ingreso).
INGRESO_PREDICTIVO = "quintil_ingreso"
VARIANTES_INGRESO = ["ytotcorh", "quintil_ingreso", "percentil_ingreso"]
COLUMNAS_NO_PREDICTIVAS = ["region", "estrato", "comuna", "comuna_nombre", "anio", "COMUNA", "COMUNA_NOMBRE", "id_hogar",
                           "factor_expansion"]


def _cargar_casen_consolidado(rutas: dict = RUTAS_CASEN) -> pd.DataFrame:
    """Carga y concatena las tres oleadas de CASEN, agregando la columna ``anio``."""
    dataframes: List[pd.DataFrame] = []
    for ano, ruta in rutas.items():
        try:
            df = pd.read_csv(ruta)
            df["anio"] = ano
            dataframes.append(df)
            print(f"[OK] CASEN {ano} cargado: {df.shape}")
        except FileNotFoundError as error:
            print(f"[ERROR] No se pudo cargar CASEN {ano}: {error}")

    if not dataframes:
        raise FileNotFoundError("No se encontró ningún archivo CASEN procesado en data/processed/")

    return pd.concat(dataframes, ignore_index=True)


def _agregar_censo_rm(df_censo: pd.DataFrame) -> pd.Series:
    """Promedia las variables comunales del Censo a través de las 52 comunas de la RM."""
    columnas_excluir = [c for c in ("COMUNA", "COMUNA_NOMBRE") if c in df_censo.columns]
    return df_censo.drop(columns=columnas_excluir).mean(numeric_only=True)


def _unir_con_censo(df_casen: pd.DataFrame, ruta_censo: str = RUTA_CENSO2017) -> pd.DataFrame:
    """Une CASEN con el Censo 2017 comunal.

    Si CASEN incluye la columna ``comuna`` (código CUT), se realiza un Inner
    Join real por comuna. Si no está disponible (esquema de CASEN sin
    columna de comuna), se inyectan las variables del Censo agregadas a
    nivel RM (promedio de las 52 comunas) como constantes para cada
    registro — pierde granularidad comunal pero permite ejecutar el
    pipeline con los datos disponibles.
    """
    df_censo = pd.read_csv(ruta_censo)
    print(f"[OK] Censo 2017 comunal cargado: {df_censo.shape}")

    if "comuna" in df_casen.columns:
        antes = len(df_casen)
        df_unido = df_casen.merge(df_censo, left_on="comuna", right_on="COMUNA", how="inner")
        print(f"[OK] Join comunal CASEN-Censo: {antes} -> {len(df_unido)} registros")
        return df_unido

    print("[ADVERTENCIA] CASEN no incluye la columna 'comuna' (esquema desactualizado): "
          "se inyectan variables del Censo agregadas a nivel RM (promedio de 52 comunas) "
          "como constantes en lugar de un join comunal real.")
    agregado_rm = _agregar_censo_rm(df_censo)
    df_unido = df_casen.copy()
    for columna, valor in agregado_rm.items():
        df_unido[columna] = valor
    print(f"[OK] Variables Censo RM inyectadas: {len(agregado_rm)} columnas")

    return df_unido


def _construir_dataframe_unido() -> pd.DataFrame:
    """Carga CASEN, une con Censo 2017 y descarta filas sin target. Conserva ``anio``/``comuna``."""
    df_casen = _cargar_casen_consolidado()
    df = _unir_con_censo(df_casen)
    return df.dropna(subset=[TARGET])


def _separar_X_y(df: pd.DataFrame, ingreso: str = INGRESO_PREDICTIVO) -> Tuple[pd.DataFrame, pd.Series]:
    """Separa target y descarta columnas no predictivas; elimina filas con NaN residual.

    De las variantes de ingreso solo entra ``ingreso`` (por defecto el quintil dentro de cada año).
    """
    y = df[TARGET].astype(int)
    otras_variantes = [c for c in VARIANTES_INGRESO if c != ingreso]
    columnas_a_eliminar = [c for c in COLUMNAS_NO_PREDICTIVAS + otras_variantes if c in df.columns] + [TARGET]
    X = df.drop(columns=columnas_a_eliminar)

    filas_validas = X.dropna().index
    return X.loc[filas_validas], y.loc[filas_validas]


def grupos_hogar(df: pd.DataFrame) -> pd.Series:
    """Identificador de hogar por fila (``anio-id_hogar``), para validar sin repartir hogares.

    Cada fila de CASEN es una persona, pero la variable objetivo y las variables
    de vivienda son del hogar y se repiten entre sus integrantes. Si un hogar
    queda repartido entre entrenamiento y prueba, el modelo puede reconocerlo
    en vez de predecir. Si los CSV no traen ``id_hogar`` (procesados antiguos),
    cada persona queda como su propio grupo y se avisa.
    """
    if "id_hogar" not in df.columns:
        print("[ADVERTENCIA] Sin 'id_hogar': la validación no puede agrupar por hogar "
              "(regenera los CASEN procesados con main.py).")
        return pd.Series(df.index.astype(str), index=df.index, name="grupo")
    return (df["anio"].astype(str) + "-" + df["id_hogar"].astype("int64").astype(str)).rename("grupo")


def _separar_por_hogar(X, y, grupos, proporcion: float, random_state: int):
    """Separa (X, y, grupos) en dos partes sin repartir hogares; la segunda tiene ~``proporcion`` de los hogares."""
    divisor = GroupShuffleSplit(n_splits=1, test_size=proporcion, random_state=random_state)
    a, b = next(divisor.split(X, y, groups=grupos))
    return X.iloc[a], X.iloc[b], y.iloc[a], y.iloc[b], grupos.iloc[a], grupos.iloc[b]


def construir_matriz_ml(
    test_size: float = 0.15,
    val_size: float = 0.15,
    random_state: int = RANDOM_STATE,
    aplicar_smote: bool = True,
    devolver_grupos: bool = False,
) -> Tuple[pd.DataFrame, ...]:
    """Construye la matriz de features (split aleatorio por hogar) y balancea con SMOTE.

    Retorna ``(X_train, X_val, X_test, y_train, y_val, y_test)``, donde
    ``X_train``/``y_train`` ya están balanceados con SMOTE (~8-10% positivos
    originalmente). ``X_val``/``X_test`` conservan la distribución real de
    clases, ya que SMOTE nunca debe aplicarse fuera del conjunto de
    entrenamiento.

    El split 70/15/15 se hace por hogares (todas las personas de un hogar
    quedan en el mismo conjunto); con ~13 mil hogares por año la prevalencia
    de cada conjunto queda prácticamente igual a la global.

    Con ``aplicar_smote=False`` el train se entrega sin balancear: lo usa
    ``src.tuning``, que aplica el balanceo dentro de cada fold de la validación
    cruzada. Con ``devolver_grupos=True`` (solo sin SMOTE) se agrega al final
    el identificador de hogar de cada fila de train, para esa validación.
    """
    if devolver_grupos and aplicar_smote:
        raise ValueError("devolver_grupos requiere aplicar_smote=False (SMOTE crea filas sin hogar)")

    df = _construir_dataframe_unido()
    X, y = _separar_X_y(df)
    grupos = grupos_hogar(df).loc[X.index]
    print(f"[OK] Matriz ML final: {X.shape[0]} registros, {X.shape[1]} features "
          f"({y.mean() * 100:.2f}% positivos), {grupos.nunique()} hogares")

    # Split por hogar 70% train / 15% val / 15% test.
    X_train, X_temp, y_train, y_temp, g_train, g_temp = _separar_por_hogar(
        X, y, grupos, val_size + test_size, random_state)
    X_val, X_test, y_val, y_test, _, _ = _separar_por_hogar(
        X_temp, y_temp, g_temp, test_size / (val_size + test_size), random_state)

    print(f"[OK] Split aleatorio por hogar: train={len(X_train)}, val={len(X_val)}, test={len(X_test)} "
          f"(positivos {y_train.mean():.2%} / {y_val.mean():.2%} / {y_test.mean():.2%})")
    if not aplicar_smote:
        salida = (X_train, X_val, X_test, y_train, y_val, y_test)
        return salida + (g_train,) if devolver_grupos else salida

    smote = SMOTE(random_state=random_state)
    X_train, y_train = smote.fit_resample(X_train, y_train)
    print(f"[OK] SMOTE aplicado sobre train: {len(X_train)} registros "
          f"({y_train.mean() * 100:.2f}% positivos)")

    return X_train, X_val, X_test, y_train, y_val, y_test


def construir_matriz_ml_temporal(
    val_size: float = 0.15,
    random_state: int = RANDOM_STATE,
    aplicar_smote: bool = True,
    devolver_grupos: bool = False,
) -> Tuple[pd.DataFrame, ...]:
    """Construye la matriz de features con split temporal: entrena con 2017+2022, prueba en 2024.

    A diferencia de :func:`construir_matriz_ml` (split aleatorio), aquí el
    conjunto de prueba es un año completo que el modelo nunca vio durante
    el entrenamiento — audita si el modelo generaliza a datos futuros en
    vez de solo a una muestra aleatoria de las mismas oleadas.

    Retorna ``(X_train, X_val, X_test, y_train, y_val, y_test)`` con la misma
    estructura que :func:`construir_matriz_ml`: ``X_train``/``y_train``
    balanceados con SMOTE, ``X_val`` (recorte de 2017+2022) y ``X_test``
    (2024 completo) con la distribución real de clases. La separación entre
    train y val dentro de 2017+2022 también es por hogar; ``devolver_grupos``
    funciona igual que en :func:`construir_matriz_ml`.
    """
    if devolver_grupos and aplicar_smote:
        raise ValueError("devolver_grupos requiere aplicar_smote=False (SMOTE crea filas sin hogar)")

    df = _construir_dataframe_unido()
    grupos = grupos_hogar(df)

    mascara_train_pool = df["anio"].isin([2017, 2022])
    mascara_test = df["anio"] == 2024

    X, y = _separar_X_y(df)
    mascara_train_pool = mascara_train_pool.loc[X.index]
    mascara_test = mascara_test.loc[X.index]

    X_pool, y_pool = X[mascara_train_pool], y[mascara_train_pool]
    X_test, y_test = X[mascara_test], y[mascara_test]
    print(f"[OK] Matriz ML temporal: train_pool(2017+2022)={len(X_pool)}, test(2024)={len(X_test)} "
          f"({y_test.mean() * 100:.2f}% positivos en test)")

    X_train, X_val, y_train, y_val, g_train, _ = _separar_por_hogar(
        X_pool, y_pool, grupos.loc[X_pool.index], val_size, random_state)
    print(f"[OK] Split temporal: train={len(X_train)}, val={len(X_val)}, test={len(X_test)}")
    if not aplicar_smote:
        salida = (X_train, X_val, X_test, y_train, y_val, y_test)
        return salida + (g_train,) if devolver_grupos else salida

    smote = SMOTE(random_state=random_state)
    X_train, y_train = smote.fit_resample(X_train, y_train)
    print(f"[OK] SMOTE aplicado sobre train: {len(X_train)} registros "
          f"({y_train.mean() * 100:.2f}% positivos)")

    return X_train, X_val, X_test, y_train, y_val, y_test
