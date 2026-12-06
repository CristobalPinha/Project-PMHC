"""Limpieza y procesamiento de datos CASEN, Censo 2017 y Censo 2024.

Variable objetivo (``hh_d_hacina``): 1 si el hogar tiene 2,5 o más personas por
dormitorio (``src.config.UMBRAL_HACINAMIENTO``), indicador "Hogar carente en
hacinamiento" de la pobreza multidimensional de CASEN. El hacinamiento crítico
oficial (5 o más personas por dormitorio) es una categoría más estricta que NO
es esta variable.

Ingreso: ``ytotcorh`` (pesos nominales de cada año) se conserva como columna no
predictiva; al modelo entra ``quintil_ingreso``, el quintil del ingreso del
hogar dentro de cada año (ver :func:`agregar_ingreso_relativo`).
"""

import os
import re
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer

from src.preparar_casen import columnas_faltantes, mensaje_faltantes


# ===========================================================================
# CONSTANTES GLOBALES
# ===========================================================================

REGION_METROPOLITANA = 13
RANDOM_STATE = 42

# Códigos explícitos de "no responde" / "no determinado" en CASEN y Censo.
CODIGOS_SIN_RESPUESTA = {98, 99}

# Las 52 comunas de la Región Metropolitana (código INE -> nombre).
COMUNAS_RM: Dict[int, str] = {
    13101: 'Santiago', 13102: 'Cerrillos', 13103: 'Cerro Navia', 13104: 'Conchalí',
    13105: 'El Bosque', 13106: 'Estación Central', 13107: 'Huechuraba', 13108: 'Independencia',
    13109: 'La Cisterna', 13110: 'La Florida', 13111: 'La Granja', 13112: 'La Pintana',
    13113: 'La Reina', 13114: 'Las Condes', 13115: 'Lo Barnechea', 13116: 'Lo Espejo',
    13117: 'Lo Prado', 13118: 'Macul', 13119: 'Maipú', 13120: 'Ñuñoa',
    13121: 'Pedro Aguirre Cerda', 13122: 'Peñalolén', 13123: 'Providencia', 13124: 'Pudahuel',
    13125: 'Quilicura', 13126: 'Quinta Normal', 13127: 'Recoleta', 13128: 'Renca',
    13129: 'San Joaquín', 13130: 'San Miguel', 13131: 'San Ramón', 13132: 'Vitacura',
    13201: 'Puente Alto', 13202: 'Pirque', 13203: 'San José de Maipo',
    13301: 'Colina', 13302: 'Lampa', 13303: 'Tiltil',
    13401: 'San Bernardo', 13402: 'Buin', 13403: 'Calera de Tango', 13404: 'Paine',
    13501: 'Melipilla', 13502: 'Alhué', 13503: 'Curacaví', 13504: 'María Pinto', 13505: 'San Pedro',
    13601: 'Talagante', 13602: 'El Monte', 13603: 'Isla de Maipo', 13604: 'Padre Hurtado', 13605: 'Peñaflor',
}


# ===========================================================================
# SECCIÓN 0 — UTILIDADES COMPARTIDAS DE IMPUTACIÓN
# ===========================================================================

def convertir_codigos_invalidos_a_nan(
    df: pd.DataFrame,
    columnas: Sequence[str],
    codigos_invalidos: set = CODIGOS_SIN_RESPUESTA,
) -> pd.DataFrame:
    """Convierte códigos explícitos de no-respuesta (98, 99) a NaN.

    El valor 0 NUNCA se toca aquí: es una categoría/frecuencia válida.
    Solo los códigos en ``codigos_invalidos`` se enmascaran.
    """
    for col in columnas:
        if col in df.columns:
            df[col] = df[col].mask(df[col].isin(codigos_invalidos))
    return df


def _imputar_categoricas_moda(df: pd.DataFrame, columnas: Sequence[str]) -> pd.DataFrame:
    """Respaldo de imputación: Moda por columna, casteando a entero (Int64)."""
    for col in columnas:
        if col not in df.columns:
            continue
        moda = df[col].mode(dropna=True)
        if not moda.empty:
            df[col] = df[col].fillna(moda.iloc[0])
        df[col] = df[col].astype('Int64')
    return df


def imputar_categoricas_knn(
    df: pd.DataFrame,
    columnas: Sequence[str],
    n_neighbors: int = 5,
    max_fit_sample: int = 20_000,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Imputa variables categóricas codificadas como enteros con KNNImputer.
    """
    columnas_presentes = [c for c in columnas if c in df.columns]
    if not columnas_presentes:
        return df

    subconjunto = df[columnas_presentes].astype('float64')
    if not subconjunto.isna().to_numpy().any():
        df[columnas_presentes] = subconjunto.astype('Int64')
        return df

    rangos = {
        col: (subconjunto[col].min(skipna=True), subconjunto[col].max(skipna=True))
        for col in columnas_presentes
    }

    completos = subconjunto.dropna()
    if len(completos) <= n_neighbors:
        print(f"[ADVERTENCIA] Datos completos insuficientes para KNN en {columnas_presentes}. "
              f"Usando Moda como respaldo.")
        return _imputar_categoricas_moda(df, columnas_presentes)

    muestra_ajuste = completos.sample(
        n=min(max_fit_sample, len(completos)), random_state=random_state
    )

    imputer = KNNImputer(n_neighbors=n_neighbors, weights='distance')
    imputer.fit(muestra_ajuste)
    valores_imputados = imputer.transform(subconjunto)

    df_imputado = pd.DataFrame(valores_imputados, columns=columnas_presentes, index=df.index)
    for col in columnas_presentes:
        minimo, maximo = rangos[col]
        df[col] = df_imputado[col].round().clip(lower=minimo, upper=maximo).astype('Int64')

    print(f"[OK] Imputación KNN (k={n_neighbors}) aplicada a: {columnas_presentes}")
    return df


def imputar_continuas_mediana(df: pd.DataFrame, columnas: Sequence[str]) -> pd.DataFrame:
    """Imputa variables cuantitativas continuas (ingresos, edad, conteos) con la mediana.

    A diferencia de las variables categóricas codificadas, estas variables
    representan magnitudes reales donde la mediana es un estimador robusto
    y válido (no genera valores fuera de dominio).
    """
    for col in columnas:
        if col in df.columns and df[col].isna().sum() > 0:
            df[col] = df[col].fillna(df[col].median())
    return df


def diagnosticar_dataframe(df: pd.DataFrame, etapa: str = "inicial") -> Dict:
    """Imprime y retorna un resumen de tamaño y valores faltantes del dataframe."""
    nan_total = int(df.isna().sum().sum())
    porcentaje_nan = (nan_total / (len(df) * len(df.columns)) * 100) if len(df) else 0.0
    print(f"[INFO] Etapa '{etapa}': {len(df)} registros, {len(df.columns)} columnas, "
          f"{nan_total} valores faltantes ({porcentaje_nan:.2f}%)")
    return {
        'etapa': etapa,
        'registros': len(df),
        'columnas': len(df.columns),
        'nan_total': nan_total,
        'porcentaje_nan': porcentaje_nan,
    }


# ===========================================================================
# SECCIÓN 1 — CASEN (Panel 2017 / 2022 / 2024)
# ===========================================================================

# Columnas relevantes y su significado (para trazabilidad ante la comisión)
COLUMNAS_UTILES: Dict[str, str] = {
    'folio': 'Llave de hogar',
    'id_persona': 'ID persona',
    'region': 'Código región territorial',
    'estrato': 'Estrato (comuna-área-NSE), usado para derivar la comuna',
    'ten_viv': 'Condición de tenencia de la vivienda',
    'allega_int': 'Allegamiento interno',
    'allega_ext': 'Allegamiento externo',
    'ytotcorh': 'Ingreso total del hogar corregido',
    'r1a': 'Nacionalidad',
    'esc': 'Años de escolaridad (desde los 15 años; ver tratar_escolaridad_menores)',
    'edad': 'Edad de la persona',
    'v1': 'Tipo de vivienda',
    'v2': 'Materialidad de muros',
    'hh_d_hacina': 'Hacinamiento (2,5 o más personas por dormitorio; 0/1, variable objetivo)',
    'expr': 'Factor de expansión regional (no predictivo; ver factor_expansion)',
}

# Tipos nullable (Int64/float64) para soportar imputación con pd.NA.
TIPOS_DATOS: Dict[str, str] = {
    'folio': 'str',
    'id_persona': 'str',
    'region': 'Int64',
    'estrato': 'Int64',
    'ten_viv': 'Int64',
    'allega_int': 'Int64',
    'allega_ext': 'Int64',
    'ytotcorh': 'float64',
    'r1a': 'Int64',
    'esc': 'Int64',
    'edad': 'Int64',
    'v1': 'Int64',
    'v2': 'Int64',
    'hh_d_hacina': 'Int64',
    'expr': 'float64',
}

# Schema evolution: homologa nombres de variables entre oleadas CASEN.
# Verificado contra las bases oficiales (Observatorio Social, STATA):
# - 'hh_d_hacina_2015' (hacinamiento, metodología 2015) viene con ese nombre en
#   2017, 2022 y 2024, y se usa como variable objetivo 'hh_d_hacina'.
# - 'o' es el número de persona en 2017; 2022 y 2024 ya traen 'id_persona'.
# Las bases 2022 y 2024 traen v1, v2 y ten_viv con los mismos nombres que 2017
# (no usan la nomenclatura de cuestionario p2_/p4a_/p12_), así que no requieren
# renombre.
ESQUEMA_ESTANDAR: Dict[str, str] = {
    'o': 'id_persona',
    'hh_d_hacina_2015': 'hh_d_hacina',
}

# Clasificación de variables para imputación correcta.
# Categóricas codificadas -> KNNImputer / Moda. Continuas reales -> mediana.
# La variable objetivo (hh_d_hacina) no se imputa nunca: las personas sin dato
# se excluyen (excluir_objetivo_faltante). La escolaridad tiene un tratamiento
# propio para menores de 15 años (tratar_escolaridad_menores).
CASEN_VARS_CATEGORICAS: List[str] = ['region', 'ten_viv', 'r1a', 'v1', 'v2']
CASEN_VARS_CONTINUAS: List[str] = ['ytotcorh', 'esc', 'edad', 'allega_int', 'allega_ext']
EDAD_MINIMA_ESCOLARIDAD = 15   # CASEN mide los años de escolaridad desde los 15 años


def cargar_casen(ruta: str) -> Optional[pd.DataFrame]:
    """Lee un archivo CSV (.csv) de CASEN."""
    if not os.path.exists(ruta):
        print(f"[ERROR] Archivo no encontrado: {ruta}")
        return None

    try:
        df = pd.read_csv(ruta)
        print(f"[OK] {os.path.basename(ruta)}: {df.shape}")
        return df
    except Exception as e:
        print(f"[ERROR] {str(e)}")
        return None


def aplicar_schema_evolution(df: pd.DataFrame, ano: int) -> pd.DataFrame:
    """Renombra variables según ESQUEMA_ESTANDAR para homologar nombres entre años."""
    cambios = {k: v for k, v in ESQUEMA_ESTANDAR.items() if k in df.columns}
    df = df.rename(columns=cambios)

    if cambios:
        print(f"[OK] Schema Evolution {ano}: {len(cambios)} variables renombradas {list(cambios.values())}")

    return df


def seleccionar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Conserva únicamente las columnas definidas en COLUMNAS_UTILES."""
    presentes = [col for col in COLUMNAS_UTILES if col in df.columns]
    faltantes = set(COLUMNAS_UTILES) - set(presentes)

    if faltantes:
        print(f"[ADVERTENCIA] Columnas ausentes: {faltantes}")

    return df[presentes]


def limpiar_tipos_datos(df: pd.DataFrame) -> pd.DataFrame:
    """Convierte cada columna a un tipo nullable (Int64/float64/str)."""
    for col, tipo in TIPOS_DATOS.items():
        if col in df.columns:
            try:
                df[col] = df[col].astype(tipo)
            except (ValueError, TypeError):
                pass

    print(f"[OK] Tipos de datos convertidos para {len(TIPOS_DATOS)} columnas")
    return df


def normalizar_categorias(df: pd.DataFrame) -> pd.DataFrame:
    """Limpia espacios y normaliza mayúsculas en columnas de texto."""
    categoricas = df.select_dtypes(include=['object', 'category']).columns

    for col in categoricas:
        if df[col].dtype == 'object':
            df[col] = df[col].str.strip().str.lower()

    if len(categoricas) > 0:
        print(f"[OK] Normalizadas {len(categoricas)} columnas categóricas de texto")
    return df


def detectar_codigos_casen(df: pd.DataFrame) -> Dict[str, int]:
    """Reporta presencia de códigos especiales CASEN (9, 98, 99 = sin respuesta)."""
    codigos_especiales = {9, 98, 99}
    problemas: Dict[str, int] = {}

    columnas_numericas = df.select_dtypes(include=['Int64', 'int64', 'float64']).columns

    for col in columnas_numericas:
        coincidencias = int(df[col].isin(codigos_especiales).sum())
        if coincidencias > 0:
            problemas[col] = coincidencias

    if problemas:
        print("[ADVERTENCIA] Códigos CASEN especiales detectados:")
        for col, count in problemas.items():
            pct = (count / len(df)) * 100
            print(f"  - {col}: {count} ({pct:.2f}%)")

    return problemas


def validar_rangos(df: pd.DataFrame) -> pd.DataFrame:
    """Convierte a NaN valores fuera de dominio (ingresos y allegamiento negativos)."""
    if 'ytotcorh' in df.columns:
        invalidos = df['ytotcorh'] < 0
        if invalidos.sum() > 0:
            print(f"[LIMPIEZA] {invalidos.sum()} registros con ytotcorh < 0 -> NaN")
            df.loc[invalidos, 'ytotcorh'] = pd.NA

    for col in ['allega_int', 'allega_ext']:
        if col in df.columns:
            invalidos = df[col] < 0
            if invalidos.sum() > 0:
                print(f"[LIMPIEZA] {invalidos.sum()} registros con {col} < 0 -> NaN")
                df.loc[invalidos, col] = pd.NA

    return df


def excluir_objetivo_faltante(df: pd.DataFrame) -> pd.DataFrame:
    """Excluye a las personas sin dato de hacinamiento: la variable objetivo no se imputa."""
    if 'hh_d_hacina' not in df.columns:
        return df
    sin_dato = df['hh_d_hacina'].isna()
    if sin_dato.any():
        print(f"[LIMPIEZA] {int(sin_dato.sum())} registros sin dato de hacinamiento (variable objetivo) -> excluidos")
    return df[~sin_dato].copy()


def tratar_escolaridad_menores(df: pd.DataFrame) -> pd.DataFrame:
    """Trata de forma explícita la escolaridad de los menores de 15 años.

    CASEN mide los años de escolaridad solo desde los 15 años, así que en los
    menores el dato falta por diseño, no por falta de respuesta. Imputarles la
    mediana (12 años) crea combinaciones imposibles. En su lugar:

    - ``esc_no_aplica`` = 1 para menores de 15 y 0 para el resto (indicador
      explícito que el modelo puede usar);
    - ``esc`` = 0 en los menores de 15, valor que solo se lee junto al indicador;
    - a las personas de 15 años o más sin dato se les imputa la mediana de las
      personas de 15 años o más (no la de toda la muestra).
    """
    if 'esc' not in df.columns or 'edad' not in df.columns:
        return df
    menores = df['edad'] < EDAD_MINIMA_ESCOLARIDAD
    menores = menores.fillna(False).astype(bool)
    df['esc_no_aplica'] = menores.astype('Int64')

    sin_dato_adultos = ~menores & df['esc'].isna()
    if sin_dato_adultos.any():
        mediana = df.loc[~menores, 'esc'].median()
        df.loc[sin_dato_adultos, 'esc'] = mediana
        print(f"[LIMPIEZA] {int(sin_dato_adultos.sum())} personas de 15 años o más sin escolaridad -> mediana de ese grupo ({mediana})")

    df.loc[menores, 'esc'] = 0
    print(f"[LIMPIEZA] {int(menores.sum())} menores de 15: escolaridad no aplica (esc = 0, esc_no_aplica = 1)")
    return df


def imputar_valores_faltantes_casen(df: pd.DataFrame) -> pd.DataFrame:
    """Imputa valores faltantes aplicando KNN/Moda a categóricas y mediana a continuas.
    """
    categoricas = [c for c in CASEN_VARS_CATEGORICAS if c in df.columns]
    continuas = [c for c in CASEN_VARS_CONTINUAS if c in df.columns]

    df = imputar_categoricas_knn(df, categoricas)
    df = imputar_continuas_mediana(df, continuas)

    # Texto remanente (si quedara alguno) -> Moda
    restantes = df.select_dtypes(include=['object', 'category']).columns
    for col in restantes:
        if df[col].isna().sum() > 0:
            moda = df[col].mode(dropna=True)
            df[col] = df[col].fillna(moda.iloc[0] if not moda.empty else 'sin información')

    return df

def filtrar_region_metropolitana(df: pd.DataFrame) -> pd.DataFrame:
    """Filtra registros de la Región Metropolitana (código 13)."""
    if 'region' in df.columns:
        inicial = len(df)
        df = df[df['region'] == REGION_METROPOLITANA]
        print(f"[OK] Filtrado RM: {inicial} -> {len(df)} registros")
    return df


def derivar_comuna_desde_estrato(df: pd.DataFrame) -> pd.DataFrame:
    """Deriva el código de comuna INE desde 'estrato' (comuna-área-NSE).

    CASEN no publica la comuna de residencia de forma directa por secreto
    estadístico, pero 'estrato' concatena comuna+área+NSE en un mismo código
    (p.ej. 1320112 en 2022/2024, 131011 en 2017 -> el ancho de área/NSE
    cambia entre oleadas). En todos los años los primeros 5 dígitos son el
    código INE de comuna, por lo que truncar a 5 dígitos es estable entre
    oleadas y fue validado contra las 52 comunas de la RM.
    """
    if 'estrato' not in df.columns:
        return df

    comuna = df['estrato'].astype('Int64').astype(str).str[:5].astype('Int64')
    invalidos = ~comuna.isin(COMUNAS_RM)
    if invalidos.sum() > 0:
        print(f"[ADVERTENCIA] {invalidos.sum()} registros con comuna no reconocida derivada de 'estrato'.")

    df['comuna'] = comuna
    df['comuna_nombre'] = df['comuna'].map(COMUNAS_RM)
    print(f"[OK] Comuna derivada desde 'estrato': {df['comuna'].nunique()} comunas únicas detectadas.")
    return df


def agregar_ingreso_relativo(df: pd.DataFrame) -> pd.DataFrame:
    """Agrega ``quintil_ingreso`` (1 a 5) y ``percentil_ingreso`` (0 a 100) del ingreso del hogar.

    ``ytotcorh`` está en pesos nominales de cada año: con la validación temporal
    (entrenar 2017 y 2022, predecir 2024) los hogares de 2024 parecerían más
    ricos por inflación. Por eso el modelo usa la posición del hogar dentro de
    su propio año. Ambos se calculan sobre hogares (no personas) del dataframe
    de UN año, con el rango promedio para los empates, y cada persona recibe el
    valor de su hogar. Requiere ``folio`` (aún no renombrado a ``id_hogar``).
    """
    if 'ytotcorh' not in df.columns or 'folio' not in df.columns:
        return df
    hogares = df.drop_duplicates('folio').set_index('folio')['ytotcorh'].astype('float64')
    pct = hogares.rank(method='average', pct=True)          # (0, 1]
    quintil = np.ceil(pct * 5).clip(1, 5).astype(int)
    df['quintil_ingreso'] = df['folio'].map(quintil).astype('Int64')
    df['percentil_ingreso'] = (pct.map(lambda p: np.ceil(p * 100)).clip(1, 100)).reindex(df['folio']).to_numpy()
    df['percentil_ingreso'] = df['percentil_ingreso'].astype('Int64')
    print(f"[OK] Ingreso relativo (sobre {len(hogares)} hogares): hogares por quintil "
          f"{quintil.value_counts().sort_index().tolist()}")
    return df


def renombrar_factor_expansion(df: pd.DataFrame) -> pd.DataFrame:
    """Renombra ``expr`` (factor de expansión regional de CASEN) a ``factor_expansion``.

    Columna NO predictiva (está en ``src.features.COLUMNAS_NO_PREDICTIVAS``): sirve
    para ponderar las tasas (ver ``src.factor_expansion``). Como ``expr`` viaja en
    la misma fila de la persona, el cruce con los microdatos es exacto.
    """
    if 'expr' not in df.columns:
        return df
    df = df.rename(columns={'expr': 'factor_expansion'})
    print(f"[OK] factor_expansion: {int(df['factor_expansion'].notna().sum())} de {len(df)} personas con dato")
    return df


def eliminar_llaves_primarias(df: pd.DataFrame) -> pd.DataFrame:
    """Elimina id_persona y estrato (no predictivos; comuna ya derivada) y conserva el hogar.

    ``folio`` se conserva como ``id_hogar``: no es una variable predictiva (está
    en ``src.features.COLUMNAS_NO_PREDICTIVAS``), pero se necesita para que la
    validación agrupe a todas las personas de un mismo hogar en el mismo fold.
    Sin esa agrupación, las variables del hogar (ingreso, tenencia, tipo de
    vivienda) se repiten entre entrenamiento y prueba y el desempeño se infla.
    """
    if 'folio' in df.columns:
        df = df.rename(columns={'folio': 'id_hogar'})
        print(f"[OK] 'folio' conservado como 'id_hogar': {df['id_hogar'].nunique()} hogares")

    columnas_a_eliminar = ['id_persona', 'estrato']
    presentes = [col for col in columnas_a_eliminar if col in df.columns]

    if presentes:
        df = df.drop(columns=presentes)
        print(f"[OK] Llaves primarias eliminadas: {presentes}")

    return df

def validar_coherencia_logica_casen(df: pd.DataFrame) -> pd.DataFrame:
    """Audita inconsistencias entre allegamiento y régimen de tenencia.
    
    Conserva los registros emitiendo advertencias cualitativas en consola,
    ya que reflejan la informalidad real y acuerdos familiares en la RM.
    """
    inconsistencias = 0
    if 'allega_int' in df.columns and 'ten_viv' in df.columns:
        # En CASEN, ten_viv == 1 suele ser 'propia pagada' u opciones homólogas.
        # Ajustar los códigos según las glosas del año correspondiente.
        conflicto = (df['allega_int'] > 0) & (df['ten_viv'] == 1)
        if conflicto.sum() > 0:
            print(f"  [ADVERTENCIA] {conflicto.sum()} registros: allegamiento > 0 pero ten_viv indica propiedad propia.")
            inconsistencias += conflicto.sum()
            
    if inconsistencias > 0:
        print(f"  [TOTAL] {inconsistencias} inconsistencias lógicas detectadas en CASEN.")
        
    return df


def procesar_casen(ano: int, ruta_entrada: Optional[str] = None) -> Optional[pd.DataFrame]:
    """Ejecuta el pipeline completo de limpieza CASEN para un año dado."""
    print(f"\n{'=' * 60}")
    print(f"Procesando CASEN {ano}")
    print(f"{'=' * 60}")

    if ruta_entrada is None:
        ruta_entrada = f"data/raw/CASEN/{ano}/casen_{ano}.csv"

    df = cargar_casen(ruta_entrada)
    if df is None:
        return None

    # Sin folio, factor de expansión o ingreso la limpieza seguiría en silencio y el
    # modelo perdería la validación por hogar y el quintil de ingreso: se detiene aquí.
    faltantes = columnas_faltantes(df.columns)
    if faltantes:
        raise ValueError(mensaje_faltantes(ano, faltantes))

    diagnosticar_dataframe(df, etapa="carga")

    df = aplicar_schema_evolution(df, ano)
    df = seleccionar_features(df)
    df = limpiar_tipos_datos(df)
    df = normalizar_categorias(df)

    detectar_codigos_casen(df)

    df = validar_rangos(df)
    df = excluir_objetivo_faltante(df)
    df = tratar_escolaridad_menores(df)
    df = imputar_valores_faltantes_casen(df)
    df = validar_coherencia_logica_casen(df)

    df = filtrar_region_metropolitana(df)
    df = derivar_comuna_desde_estrato(df)
    df = agregar_ingreso_relativo(df)
    df = renombrar_factor_expansion(df)
    df = eliminar_llaves_primarias(df)

    diagnosticar_dataframe(df, etapa="final")
    print(f"[OK] CASEN {ano} completado: {len(df)} registros")

    return df


def procesar_pipeline_casen(anos: Optional[List[int]] = None) -> Dict[int, Optional[pd.DataFrame]]:
    """Procesa múltiples años CASEN (por defecto 2017, 2022, 2024)."""
    if anos is None:
        anos = [2017, 2022, 2024]

    resultados: Dict[int, Optional[pd.DataFrame]] = {}
    for ano in anos:
        resultados[ano] = procesar_casen(ano)

    exitosos = sum(1 for df in resultados.values() if df is not None)
    print(f"\n[RESUMEN] CASEN: {exitosos}/{len(anos)} años procesados exitosamente")

    return resultados


# ===========================================================================
# SECCIÓN 2 — CENSO 2017: MICRODATOS DE VIVIENDAS
# ===========================================================================

# Columnas necesarias del microdato de viviendas (delimitador ';').
COLUMNAS_VIVIENDAS_2017: List[str] = [
    'REGION', 'COMUNA', 'P01', 'P02', 'P03A', 'P03B', 'P03C', 'P04', 'P05', 'CANT_HOG', 'CANT_PER',
]

# Variables categóricas codificadas del libro de códigos Censo 2017
# (tipo de vivienda, ocupación, materialidad de techo/paredes/piso, origen del agua).
CENSO2017_VARS_CATEGORICAS: List[str] = ['P01', 'P02', 'P03A', 'P03B', 'P03C', 'P05']

# Nombres descriptivos para las variables exportadas.
# ATENCIÓN (confirmado en la Fase 6, ver src.censo_variables.verificar_materiales): los nombres MAT_TECHO y
# MAT_PAREDES están invertidos respecto del contenido. P03A es el material de los MUROS exteriores (6 categorías,
# como v2 de CASEN) y P03B el del TECHO (7 categorías). Se conservan los nombres de columna para no romper la
# compatibilidad con los CSV procesados y los modelos guardados; los textos visibles (tablero, anexos) usan
# CENSO2017_SIGNIFICADO_REAL.
CENSO2017_RENOMBRE: Dict[str, str] = {
    'P01': 'TIPO_VIVIENDA',
    'P02': 'OCUPACION_VIVIENDA',
    'P03A': 'MAT_TECHO',
    'P03B': 'MAT_PAREDES',
    'P03C': 'MAT_PISO',
    'P04': 'N_DORMITORIOS',
    'P05': 'ORIGEN_AGUA',
    'CANT_HOG': 'N_HOGARES',
    'CANT_PER': 'N_PERSONAS',
}

# Qué mide realmente cada columna cuyo nombre quedó invertido (ver nota de CENSO2017_RENOMBRE).
CENSO2017_SIGNIFICADO_REAL: Dict[str, str] = {
    'MAT_TECHO': 'material de los muros exteriores (P03A)',
    'MAT_PAREDES': 'material del techo (P03B)',
}


def cargar_microdatos_censo2017(ruta: str) -> pd.DataFrame:
    """Carga el microdato de Viviendas Censo 2017 (delimitador ';')."""
    if not os.path.exists(ruta):
        print(f"[ERROR] Archivo no encontrado: {ruta}")
        return pd.DataFrame()

    df = pd.read_csv(ruta, sep=';', usecols=COLUMNAS_VIVIENDAS_2017, dtype='Int32')
    print(f"[OK] Microdatos Censo 2017 cargados: {df.shape}")
    return df


def filtrar_rm_censo2017(df: pd.DataFrame) -> pd.DataFrame:
    """Filtra viviendas de la Región Metropolitana con comuna válida (52 comunas)."""
    inicial = len(df)
    df = df[(df['REGION'] == REGION_METROPOLITANA) & (df['COMUNA'].isin(COMUNAS_RM))].copy()
    df = df.drop(columns=['REGION'])
    print(f"[OK] Filtrado RM Censo 2017: {inicial} -> {len(df)} viviendas")
    return df


def convertir_codigos_especiales_censo2017(df: pd.DataFrame) -> pd.DataFrame:
    """Convierte códigos 98/99 ("no determinado") a NaN en variables del libro de códigos.

    Aplica a las variables categóricas y a la cantidad de dormitorios (P04),
    que también utiliza 98 como código de "no determinado".
    """
    columnas_con_codigos = CENSO2017_VARS_CATEGORICAS + ['P04']
    return convertir_codigos_invalidos_a_nan(df, columnas_con_codigos)


def imputar_censo2017(df: pd.DataFrame) -> pd.DataFrame:
    """Imputa el microdato de viviendas.
    """
    categoricas = [c for c in CENSO2017_VARS_CATEGORICAS if c in df.columns]
    df = imputar_categoricas_knn(df, categoricas)
    df = imputar_continuas_mediana(df, ['P04'])
    return df


def _estadisticas_distribucionales(df: pd.DataFrame, variable: str) -> pd.DataFrame:
    """Calcula media, mediana, desviación estándar y percentiles 10/25/75/90 por comuna.

    Reemplaza la agregación plana (un solo valor por comuna) por un conjunto
    de estadísticos que describe la forma de la distribución, permitiendo
    detectar bimodalidad y polarización intra-comunal.
    """
    agrupado = df.groupby('COMUNA')[variable]

    resumen = agrupado.agg(['mean', 'median', 'std']).rename(columns={
        'mean': f'{variable}_MEDIA',
        'median': f'{variable}_MEDIANA',
        'std': f'{variable}_STD',
    })

    percentiles = agrupado.quantile([0.10, 0.25, 0.75, 0.90]).unstack()
    percentiles.columns = [f'{variable}_P{int(q * 100)}' for q in percentiles.columns]

    return pd.concat([resumen, percentiles], axis=1)


def calcular_distribucion_comunal(df: pd.DataFrame) -> pd.DataFrame:
    """Agrega el microdato de viviendas a nivel comunal preservando su distribución.
    """
    df = df.rename(columns=CENSO2017_RENOMBRE)

    variables_cuantitativas = ['N_DORMITORIOS', 'N_HOGARES', 'N_PERSONAS']
    variables_categoricas = [CENSO2017_RENOMBRE[c] for c in CENSO2017_VARS_CATEGORICAS]

    n_viviendas = df.groupby('COMUNA').size().rename('N_VIVIENDAS')

    bloques_cuantitativos = [
        _estadisticas_distribucionales(df, var) for var in variables_cuantitativas
    ]

    bloques_categoricos = []
    for var in variables_categoricas:
        proporciones = pd.crosstab(df['COMUNA'], df[var], normalize='index')
        proporciones.columns = [f'{var}_PROP_{int(cat)}' for cat in proporciones.columns]
        bloques_categoricos.append(proporciones)

    resultado = pd.concat([n_viviendas, *bloques_cuantitativos, *bloques_categoricos], axis=1)
    resultado = resultado.reset_index()
    resultado['COMUNA_NOMBRE'] = resultado['COMUNA'].map(COMUNAS_RM)

    columnas_ordenadas = ['COMUNA', 'COMUNA_NOMBRE', 'N_VIVIENDAS'] + [
        c for c in resultado.columns if c not in ('COMUNA', 'COMUNA_NOMBRE', 'N_VIVIENDAS')
    ]
    return resultado[columnas_ordenadas]


def procesar_censo2017(
    ruta: str = 'data/raw/2017/Censo/Microdato_Censo2017-Viviendas.csv',
) -> pd.DataFrame:
    """Ejecuta el pipeline completo: carga, filtra RM, imputa y agrega por comuna."""
    print(f"\n{'=' * 60}")
    print("Procesando Censo 2017 (microdatos de Viviendas)")
    print(f"{'=' * 60}")

    df = cargar_microdatos_censo2017(ruta)
    if df.empty:
        return df

    df = filtrar_rm_censo2017(df)
    diagnosticar_dataframe(df, etapa="filtrado RM")

    df = convertir_codigos_especiales_censo2017(df)
    df = imputar_censo2017(df)
    diagnosticar_dataframe(df, etapa="imputado")

    df_comunal = calcular_distribucion_comunal(df)
    print(f"[OK] Censo 2017 agregado: {df_comunal.shape[0]} comunas, {df_comunal.shape[1]} variables")

    return df_comunal


# ===========================================================================
# SECCIÓN 3 — CENSO 2024: MATRICES REDATAM
# ===========================================================================

# Las matrices Redatam exportadas a CSV incluyen 9 filas de metadatos antes
# del encabezado real (título, base de datos, área geográfica, etc.).
REDATAM_SKIPROWS = 9

# Rango de códigos de comuna de la Región Metropolitana (13101-13605).
CODIGO_COMUNA_RM_MIN = 13101
CODIGO_COMUNA_RM_MAX = 13605

# Códigos explícitos de error/no-respuesta de Redatam (como texto, tal como
# aparecen en el CSV). El valor "0" NO está aquí: es una frecuencia real.
CODIGOS_ERROR_REDATAM = {'98', '99'}

# Mapeo archivo -> prefijo de variable (usado para nombrar columnas n_<prefijo>_<categoria>).
ARCHIVOS_CENSO2024: Dict[str, str] = {
    'Tipo Vivienda.xlsx - Output.csv': 'tipo_viv',
    'Cant Dormitorios.xlsx - Output.csv': 'dorm',
    'Material Techo.xlsx - Output.csv': 'mat_techo',
    'Pared Exterior.xlsx - Output.csv': 'mat_pared',
    'Material Piso.xlsx - Output.csv': 'mat_piso',
    'Agua proveniente de.xlsx - Output.csv': 'origen_agua',
    'Distribucion del agua.xlsx - Output.csv': 'dist_agua',
    'Servicio Higienico.xlsx - Output.csv': 'serv_higienico',
    'Tenencia de la Vivienda.xlsx - Output.csv': 'tenencia',
    'Num de Hogares x Vivienda Particular.xlsx - Output.csv': 'hogares_x_viv',
    'Num de Personas x Vivienda Particular.xlsx - Output.csv': 'personas_x_viv',
}


def _slugify(texto: str, max_len: int = 40) -> str:
    """Normaliza un encabezado de categoría Redatam a un sufijo de columna válido."""
    texto = texto.strip().lower()
    texto = unicodedata.normalize('NFKD', texto).encode('ascii', 'ignore').decode('ascii')
    texto = re.sub(r'[^a-z0-9]+', '_', texto).strip('_')
    return texto[:max_len]


def cargar_matriz_redatam(ruta: Path, prefijo: str, skiprows: int = REDATAM_SKIPROWS) -> pd.DataFrame:
    """Carga una matriz de contingencia Redatam (Censo 2024) y filtra la RM.
    """
    df = pd.read_csv(ruta, skiprows=skiprows, encoding='utf-8')

    # La primera columna es un índice sin nombre que genera Redatam al exportar.
    df = df.iloc[:, 1:].copy()
    nuevas_columnas = list(df.columns)
    nuevas_columnas[0] = 'CODIGO_COMUNA'
    nuevas_columnas[1] = 'NOMBRE_COMUNA'
    df.columns = nuevas_columnas

    df['CODIGO_COMUNA'] = pd.to_numeric(df['CODIGO_COMUNA'], errors='coerce').astype('Int64')
    df = df[df['CODIGO_COMUNA'].between(CODIGO_COMUNA_RM_MIN, CODIGO_COMUNA_RM_MAX)].copy()

    columnas_frecuencia = [c for c in df.columns if c not in ('CODIGO_COMUNA', 'NOMBRE_COMUNA')]
    rename_map = {col: f'n_{prefijo}_{_slugify(col)}' for col in columnas_frecuencia}
    df = df.rename(columns=rename_map)

    for col in rename_map.values():
        # Redatam usa espacios como separador de miles (p.ej. "28 439"). Se
        # eliminan TODOS los espacios antes de convertir a numérico para no
        # perder magnitudes grandes; el valor 0 se conserva intacto.
        valores = df[col].astype(str).str.replace(r'\s+', '', regex=True)
        valores = valores.where(~valores.isin(CODIGOS_ERROR_REDATAM | {''}), other=np.nan)
        df[col] = pd.to_numeric(valores, errors='coerce')

    print(f"[OK] {ruta.name}: {df.shape[0]} comunas RM, {len(rename_map)} categorías ('{prefijo}')")
    return df.reset_index(drop=True)


def consolidar_matrices_censo2024(
    directorio: Path,
    archivos: Dict[str, str] = ARCHIVOS_CENSO2024,
) -> pd.DataFrame:
    """Carga y une (merge por CODIGO_COMUNA) todas las matrices Redatam disponibles."""
    consolidado: Optional[pd.DataFrame] = None

    for nombre_archivo, prefijo in archivos.items():
        ruta = directorio / nombre_archivo
        if not ruta.exists():
            print(f"[ADVERTENCIA] No encontrado: {ruta}")
            continue

        matriz = cargar_matriz_redatam(ruta, prefijo)

        if consolidado is None:
            consolidado = matriz
        else:
            consolidado = consolidado.merge(
                matriz.drop(columns=['NOMBRE_COMUNA']), on='CODIGO_COMUNA', how='outer'
            )

    if consolidado is None:
        raise FileNotFoundError(f"No se encontró ninguna matriz Redatam en {directorio}")

    return consolidado.sort_values('CODIGO_COMUNA').reset_index(drop=True)


def procesar_censo2024(directorio: str = 'data/raw/2024/Censo/csv') -> pd.DataFrame:
    """Ejecuta el pipeline completo de consolidación de matrices Censo 2024."""
    print(f"\n{'=' * 60}")
    print("Procesando Censo 2024 (matrices Redatam)")
    print(f"{'=' * 60}")

    df = consolidar_matrices_censo2024(Path(directorio))
    diagnosticar_dataframe(df, etapa="consolidado")
    print(f"[OK] Censo 2024 consolidado: {df.shape[0]} comunas, {df.shape[1]} columnas")

    return df


# ===========================================================================
# EJECUCIÓN DIRECTA (pruebas rápidas del módulo)
# ===========================================================================

if __name__ == "__main__":
    procesar_pipeline_casen([2017, 2022, 2024])
    procesar_censo2017()
    procesar_censo2024()
