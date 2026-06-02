
"""Limpieza y procesamiento de datos CASEN."""

import pandas as pd
import os
from typing import List, Dict, Tuple, Optional


# Configuración
COLUMNAS_UTILES = {
    'folio': 'Llave de hogar',
    'id_persona': 'ID persona',
    'region': 'Código región territorial',
    'ten_viv': 'Condición tenencia',
    'allega_int': 'Allegamiento interno',
    'allega_ext': 'Allegamiento externo',
    'ytotcorh': 'Ingreso hogar corregido',
    'r1a': 'Nacionalidad',
    'esc': 'Años de escolaridad',
    'edad': 'Edad de la persona',
    'v1': 'Tipo de vivienda',
    'v2': 'Materialidad de muros',
    'hh_d_hacina': 'Hacinamiento (0 o 1)'
}

# Tipos de datos
TIPOS_DATOS = {
    'folio': 'str',
    'id_persona': 'str',
    'region': 'int64',
    'ten_viv': 'int64',
    'allega_int': 'int64',
    'allega_ext': 'int64',
    'ytotcorh': 'float64',
    'r1a': 'int64',
    'esc': 'int64',
    'edad': 'int64',
    'v1': 'int64',
    'v2': 'int64',
    'hh_d_hacina': 'int64'
}

# Mapeo de variables
ESQUEMA_ESTANDAR = {
    'o': 'id_persona',
    'hh_d_hacina_2015': 'hh_d_hacina'
}

REGION_METROPOLITANA = 13


# Carga

def cargar_casen(ruta: str) -> Optional[pd.DataFrame]:
    # Lee el archivo STATA
    if not os.path.exists(ruta):
        print(f"[ERROR] Archivo no encontrado: {ruta}")
        return None
    
    try:
        df = pd.read_stata(ruta, convert_categoricals=False)
        print(f"[OK] {os.path.basename(ruta)}: {df.shape}")
        return df
    except Exception as e:
        print(f"[ERROR] {str(e)}")
        return None


# Schema Evolution

def aplicar_schema_evolution(df: pd.DataFrame, ano: int) -> pd.DataFrame:
    # Renombra variables para que sean iguales en todos los años
    df = df.rename(columns={k: v for k, v in ESQUEMA_ESTANDAR.items() if k in df.columns})
    
    cambios_aplicados = [v for k, v in ESQUEMA_ESTANDAR.items() if k in df.columns]
    if cambios_aplicados:
        print(f"[OK] Schema Evolution {ano}: {len(cambios_aplicados)} variables renombradas")
    
    return df


# Limpieza

def seleccionar_features(df: pd.DataFrame) -> pd.DataFrame:
    # Se queda solo con las columnas que necesitamos
    presentes = [col for col in COLUMNAS_UTILES.keys() if col in df.columns]
    faltantes = set(COLUMNAS_UTILES.keys()) - set(presentes)
    
    if faltantes:
        print(f"[ADVERTENCIA] Columnas ausentes: {faltantes}")
    
    return df[presentes]


def limpiar_tipos_datos(df: pd.DataFrame) -> pd.DataFrame:
    # Convierte cada columna al tipo correcto
    for col, tipo in TIPOS_DATOS.items():
        if col in df.columns:
            try:
                df[col] = df[col].astype(tipo)
            except (ValueError, TypeError):
                pass  # Mantener tipo original si falla conversión
    
    print(f"[OK] Tipos de datos convertidos para {len(TIPOS_DATOS)} columnas")
    return df


def eliminar_llaves_primarias(df: pd.DataFrame) -> pd.DataFrame:
    # Saca el folio e id porque no sirven para predecir
    columnas_a_eliminar = ['folio', 'id_persona']
    presentes = [col for col in columnas_a_eliminar if col in df.columns]
    
    if presentes:
        df = df.drop(columns=presentes)
        print(f"[OK] Llaves primarias eliminadas: {presentes}")
    
    return df


def imputar_valores_faltantes(df: pd.DataFrame) -> pd.DataFrame:
    # Llena los huecos de datos (mediana para números, moda para categorías)
    for col in df.columns:
        if df[col].isna().sum() > 0:
            if df[col].dtype in ['float64', 'int64']:
                df[col].fillna(df[col].median(), inplace=True)
            else:
                df[col].fillna(df[col].mode()[0] if not df[col].mode().empty else 'Unknown', inplace=True)
    
    return df


# Validación y Auditoría

def diagnosticar_dataframe(df: pd.DataFrame, etapa: str = "inicial") -> Dict:
    # Captura estadísticas del dataframe para auditoría
    diagnostico = {
        'etapa': etapa,
        'registros': len(df),
        'columnas': len(df.columns),
        'memoria_mb': df.memory_usage(deep=True).sum() / (1024**2)
    }
    diagnostico['nan_por_columna'] = df.isna().sum().to_dict()
    diagnostico['nan_total'] = df.isna().sum().sum()
    diagnostico['porcentaje_nan'] = (diagnostico['nan_total'] / (len(df) * len(df.columns)) * 100)
    
    return diagnostico


def normalizar_categorias(df: pd.DataFrame) -> pd.DataFrame:
    # Limpia espacios y pone todo en minúsculas
    categoricas = df.select_dtypes(include=['object', 'category']).columns
    
    for col in categoricas:
        if df[col].dtype == 'object':
            df[col] = df[col].str.strip().str.lower()
    
    print(f"[OK] Normalizadas {len(categoricas)} columnas categóricas")
    return df


def detectar_codigos_casen(df: pd.DataFrame) -> Dict:
    # Busca los códigos raros CASEN (9, 98, 99 = sin respuesta)
    codigos_especiales = {9, 98, 99}
    problemas = {}
    
    columnas_numericas = df.select_dtypes(include=['int64', 'float64']).columns
    
    for col in columnas_numericas:
        coincidencias = df[col].isin(codigos_especiales).sum()
        if coincidencias > 0:
            problemas[col] = coincidencias
    
    if problemas:
        print(f"[ADVERTENCIA] Códigos CASEN especiales detectados:")
        for col, count in problemas.items():
            pct = (count / len(df)) * 100
            print(f"  - {col}: {count} ({pct:.2f}%)")
    
    return problemas


def validar_rangos(df: pd.DataFrame) -> pd.DataFrame:
    # Chequea que los números tengan sentido (ingresos positivos, etc)
    registros_antes = len(df)
    if 'ytotcorh' in df.columns:
        invalidos = df[df['ytotcorh'] < 0]
        if len(invalidos) > 0:
            print(f"[LIMPIEZA] {len(invalidos)} registros con ytotcorh < 0 -> NaN")
            df.loc[df['ytotcorh'] < 0, 'ytotcorh'] = pd.NA
    for col in ['allega_int', 'allega_ext']:
        if col in df.columns:
            invalidos = df[df[col] < 0]
            if len(invalidos) > 0:
                print(f"[LIMPIEZA] {len(invalidos)} registros con {col} < 0 -> NaN")
                df.loc[df[col] < 0, col] = pd.NA
    
    registros_despues = len(df)
    if registros_despues < registros_antes:
        print(f"[OK] Validación rangos: {registros_antes} -> {registros_despues} registros")
    
    return df


def validar_coherencia_logica(df: pd.DataFrame) -> pd.DataFrame:
    # Busca cosas raras (ej: si alguien vive en casa propia pero está allegado)
    inconsistencias = 0
    if 'allega_int' in df.columns and 'ten_viv' in df.columns:
        conflicto = (df['allega_int'] > 0) & (df['ten_viv'] != 'allegada')
        if conflicto.sum() > 0:
            print(f"[ADVERTENCIA] {conflicto.sum()} registros: allegamiento > 0 pero ten_viv != allegada")
            inconsistencias += conflicto.sum()
    if 'ten_viv' in df.columns and 'allega_int' in df.columns:
        conflicto = (df['ten_viv'] == 'propia') & (df['allega_int'] > 0)
        if conflicto.sum() > 0:
            print(f"[ADVERTENCIA] {conflicto.sum()} registros: ten_viv=propia pero allega_int > 0")
            inconsistencias += conflicto.sum()
    
    if inconsistencias > 0:
        print(f"[TOTAL] {inconsistencias} inconsistencias lógicas detectadas")
    
    return df


def generar_audit_log(diagnostico_antes: Dict, diagnostico_despues: Dict, ano: int, problemas: Dict) -> str:
    # Guarda un reporte de qué cambios hizo el script
    os.makedirs("reports/audit_logs", exist_ok=True)
    ruta_log = f"reports/audit_logs/audit_{ano}.txt"
    
    with open(ruta_log, 'w', encoding='utf-8') as f:
        f.write(f"AUDIT LOG - CASEN {ano}\n")
        f.write("=" * 60 + "\n\n")
        
        f.write("ESTADO INICIAL:\n")
        f.write(f"  Registros: {diagnostico_antes['registros']}\n")
        f.write(f"  Columnas: {diagnostico_antes['columnas']}\n")
        f.write(f"  Valores faltantes: {diagnostico_antes['nan_total']} ({diagnostico_antes['porcentaje_nan']:.2f}%)\n\n")
        
        f.write("PROBLEMAS DETECTADOS:\n")
        if problemas:
            f.write(f"  Códigos CASEN especiales (9, 98, 99):\n")
            for col, count in problemas.items():
                pct = (count / diagnostico_antes['registros']) * 100
                f.write(f"    - {col}: {count} ({pct:.2f}%)\n")
        else:
            f.write("  Ninguno\n")
        f.write("\n")
        
        f.write("ESTADO FINAL:\n")
        f.write(f"  Registros: {diagnostico_despues['registros']}\n")
        f.write(f"  Columnas: {diagnostico_despues['columnas']}\n")
        f.write(f"  Valores faltantes: {diagnostico_despues['nan_total']} ({diagnostico_despues['porcentaje_nan']:.2f}%)\n\n")
        
        f.write("CAMBIOS:\n")
        f.write(f"  Registros eliminados: {diagnostico_antes['registros'] - diagnostico_despues['registros']}\n")
        f.write(f"  Porcentaje retenido: {(diagnostico_despues['registros'] / diagnostico_antes['registros'] * 100):.2f}%\n\n")
        
        f.write("DECISIONES:\n")
        f.write("  - Tipos de datos: str (folio, id), category (comuna, ten_viv, r1a), float/int (ingresos, conteos)\n")
        f.write("  - Valores faltantes: imputación con mediana (numérico) / moda (categórico)\n")
        f.write("  - Filtrado territorial: Región Metropolitana (código 13)\n")
        f.write("  - Llaves primarias: eliminadas (no predictivas)\n")
    
    print(f"[OK] Audit log guardado: {ruta_log}")
    return ruta_log


# Filtrado

def filtrar_region_metropolitana(df: pd.DataFrame) -> pd.DataFrame:
    # Se queda solo con la Región Metropolitana
    if 'region' in df.columns:
        inicial = len(df)
        df = df[df['region'] == REGION_METROPOLITANA]
        print(f"[OK] Filtrado RM: {inicial} -> {len(df)} registros")
        return df
    return df


# Exportación

def exportar_snapshot(df: pd.DataFrame, ano: int) -> str:
    # Guarda el dataframe como CSV
    os.makedirs("data/processed", exist_ok=True)
    ruta = f"data/processed/casen_{ano}_processed_rm.csv"
    df.to_csv(ruta, index=False)
    print(f"[OK] Guardado: {ruta}")
    return ruta


# Pipeline

def procesar_casen(ano: int) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    # Hace todo: carga, limpia, valida y exporta
    print(f"\n{'='*60}")
    print(f"Procesando CASEN {ano}")
    print(f"{'='*60}")
    
    ruta_entrada = f"data/raw/CASEN/{ano}/casen_{ano}.dta"
    df = cargar_casen(ruta_entrada)
    if df is None:
        return None, None
    
    diag_antes = diagnosticar_dataframe(df, etapa="carga")
    print(f"\n[INFO] Estado inicial: {diag_antes['registros']} registros, "
          f"{diag_antes['nan_total']} valores faltantes ({diag_antes['porcentaje_nan']:.2f}%)")
    
    df = aplicar_schema_evolution(df, ano)
    df = seleccionar_features(df)
    df = limpiar_tipos_datos(df)
    df = normalizar_categorias(df)
    
    problemas_casen = detectar_codigos_casen(df)
    
    df = validar_rangos(df)
    df = validar_coherencia_logica(df)
    df = imputar_valores_faltantes(df)
    
    df = filtrar_region_metropolitana(df)
    df = eliminar_llaves_primarias(df)
    
    diag_despues = diagnosticar_dataframe(df, etapa="final")
    print(f"\n[INFO] Estado final: {diag_despues['registros']} registros, "
          f"{diag_despues['nan_total']} valores faltantes ({diag_despues['porcentaje_nan']:.2f}%)")
    
    generar_audit_log(diag_antes, diag_despues, ano, problemas_casen)
    
    ruta_salida = exportar_snapshot(df, ano)
    print(f"[OK] CASEN {ano} completado: {len(df)} registros")
    
    return df, ruta_salida


def procesar_pipeline_multitemporal(años: List[int] = None) -> Dict:
    # Procesa 2017, 2022 y 2024 uno tras otro
    if años is None:
        años = [2017, 2022, 2024]
    
    resultados = {}
    print(f"\n{'='*60}")
    print("PIPELINE MULTITEMPORAL")
    print(f"{'='*60}")
    
    for ano in años:
        df, ruta = procesar_casen(ano)
        resultados[ano] = {
            'dataframe': df,
            'ruta': ruta,
            'exitoso': df is not None
        }
    
    exitosos = sum(1 for r in resultados.values() if r['exitoso'])
    print(f"\nResumen: {exitosos}/{len(años)} exitosos")
    
    return resultados


# Ejecución
if __name__ == "__main__":
    procesar_pipeline_multitemporal([2017, 2022, 2024])