"""Estandarización y unificación de datos Censo 2017 y 2024.
Transforma datos del 2024 a formato compatible con 2017 para análisis comparativo.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple

# Mapeo de códigos: Categorías 2024 -> Códigos 2017
TIPO_VIVIENDA_MAPPING = {
    'Casa': 1,
    'Departamento': 2,
    'Vivienda tradicional indígena (ruka u otras)': 3,
    'Pieza en casa antigua o en conventillo': 4,
    'Mediagua, mejora, vivienda de emergencia, rancho o choza': 5,
    'Móvil (carpa, casa rodante o similar)': 6,
    'Otro tipo de vivienda particular': 7,
}

MATERIAL_TECHO_MAPPING = {
    'Tejas o tejuelas de arcilla, metálicas, de cemento, de madera, asfálticas o plásticas': 1,
    'Losa hormigón': 2,
    'Planchas metálicas de zinc, cobre, etc': 3,
    'Planchas de fibrocemento tipo pizarreño': 4,
    'Fonolita o plancha de fieltro embreado': 5,
    'Paja, coirón, totora o caña': 6,
    'Materiales precarios o de desecho: cartón, sacos, trozos de latas o plásticos, etc': 7,
    'Sin cubierta sólida de techo': 8,
}

ORIGEN_AGUA_MAPPING = {
    'Red pública': 1,
    'Pozo o noria': 2,
    'Camión aljibe': 3,
    'Río, vertiente, estero, canal, lago, agua lluvia, etc.': 4,
}

# Comunas Región Metropolitana
COMUNAS_RM = {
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


def load_2017_data(filepath: str = 'data/output/CENSO2017_RM_by_commune.csv') -> pd.DataFrame:
    """Carga datos del Censo 2017."""
    print("Cargando Censo 2017...")
    df = pd.read_csv(filepath)
    # Renombrar para estandarizar
    df = df.rename(columns={
        'COMUNA': 'CODIGO_COMUNA',
        'CANT_HOGARES': 'TOTAL_HOGARES_2017',
        'CANT_PERSONAS': 'TOTAL_PERSONAS_2017',
        'P01_TIPO_VIVIENDA_MODA': 'TIPO_VIVIENDA_2017',
        'P03A_TECHO_MODA': 'MATERIAL_TECHO_2017',
        'P03B_PAREDES_MODA': 'MATERIAL_PAREDES_2017',
        'P03C_PISO_MODA': 'MATERIAL_PISO_2017',
        'P04_DORMITORIOS_PROMEDIO': 'DORMITORIOS_PROMEDIO_2017',
        'P05_AGUA_MODA': 'ORIGEN_AGUA_2017',
    })
    print(f"Datos 2017 cargados: {len(df)} comunas")
    return df[['CODIGO_COMUNA', 'COMUNA_NOMBRE', 'TOTAL_HOGARES_2017', 'TOTAL_PERSONAS_2017',
               'TIPO_VIVIENDA_2017', 'MATERIAL_TECHO_2017', 'MATERIAL_PAREDES_2017',
               'MATERIAL_PISO_2017', 'DORMITORIOS_PROMEDIO_2017', 'ORIGEN_AGUA_2017']]


def load_2024_data_type_dwelling() -> pd.DataFrame:
    """Carga tipo de vivienda 2024 desde CSV."""
    filepath = 'data/raw/2024/Censo/csv/Tipo Vivienda.xlsx - Output.csv'
    df = pd.read_csv(filepath, skiprows=9)
    df.columns = ['col0', 'CODIGO_COMUNA', 'COMUNA_NOMBRE_2024'] + list(df.columns[3:])
    
    df['CODIGO_COMUNA'] = pd.to_numeric(df['CODIGO_COMUNA'], errors='coerce').astype('Int64')
    df = df[(df['CODIGO_COMUNA'] >= 13101) & (df['CODIGO_COMUNA'] <= 13605)].copy()
    
    # Convertir categorías a numéricas
    categories = list(TIPO_VIVIENDA_MAPPING.keys())
    for cat in categories:
        if cat in df.columns:
            df[cat] = pd.to_numeric(df[cat], errors='coerce')
    
    # Obtener moda
    df['TIPO_VIVIENDA_2024'] = 1.0
    for idx, row in df.iterrows():
        max_val = 0
        moda_code = 1
        for cat in categories:
            if cat in df.columns:
                val = row[cat]
                if pd.notna(val) and val > max_val:
                    max_val = val
                    moda_code = TIPO_VIVIENDA_MAPPING[cat]
        df.at[idx, 'TIPO_VIVIENDA_2024'] = float(moda_code)
    
    return df[['CODIGO_COMUNA', 'TIPO_VIVIENDA_2024']]


def load_2024_data_bedrooms() -> pd.DataFrame:
    """Carga cantidad de dormitorios 2024 y calcula promedio."""
    filepath = 'data/raw/2024/Censo/csv/Cant Dormitorios.xlsx - Output.csv'
    df = pd.read_csv(filepath, skiprows=9)
    df.columns = ['col0', 'CODIGO_COMUNA', 'COMUNA_NOMBRE'] + list(df.columns[3:])
    
    df['CODIGO_COMUNA'] = pd.to_numeric(df['CODIGO_COMUNA'], errors='coerce').astype('Int64')
    df = df[(df['CODIGO_COMUNA'] >= 13101) & (df['CODIGO_COMUNA'] <= 13605)].copy()
    
    # Convertir columnas a numéricas
    dormitory_cols = ['0', '1', '2', '3', '4', '5', '6 o más']
    for col in dormitory_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    
    df['DORMITORIOS_PROMEDIO_2024'] = 0.0
    for idx, row in df.iterrows():
        total = 0
        weighted_sum = 0
        for i, col in enumerate(dormitory_cols):
            if col in df.columns:
                val = row[col]
                if pd.notna(val):
                    dormitory_num = 6 if i == 6 else i
                    total += val
                    weighted_sum += val * dormitory_num
        if total > 0:
            df.at[idx, 'DORMITORIOS_PROMEDIO_2024'] = round(weighted_sum / total, 2)
    
    return df[['CODIGO_COMUNA', 'DORMITORIOS_PROMEDIO_2024']]


def load_2024_data_roof() -> pd.DataFrame:
    """Carga material de techo 2024."""
    filepath = 'data/raw/2024/Censo/csv/Material Techo.xlsx - Output.csv'
    df = pd.read_csv(filepath, skiprows=9)
    df.columns = ['col0', 'CODIGO_COMUNA', 'COMUNA_NOMBRE'] + list(df.columns[3:])
    
    df['CODIGO_COMUNA'] = pd.to_numeric(df['CODIGO_COMUNA'], errors='coerce').astype('Int64')
    df = df[(df['CODIGO_COMUNA'] >= 13101) & (df['CODIGO_COMUNA'] <= 13605)].copy()
    
    # Convertir categorías a numéricas
    categories = list(MATERIAL_TECHO_MAPPING.keys())
    for cat in categories:
        if cat in df.columns:
            df[cat] = pd.to_numeric(df[cat], errors='coerce')
    
    # Obtener moda
    df['MATERIAL_TECHO_2024'] = 1.0
    for idx, row in df.iterrows():
        max_val = 0
        moda_code = 1
        for cat in categories:
            if cat in df.columns:
                val = row[cat]
                if pd.notna(val) and val > max_val:
                    max_val = val
                    moda_code = MATERIAL_TECHO_MAPPING[cat]
        df.at[idx, 'MATERIAL_TECHO_2024'] = float(moda_code)
    
    return df[['CODIGO_COMUNA', 'MATERIAL_TECHO_2024']]


def load_2024_data_water() -> pd.DataFrame:
    """Carga origen del agua 2024."""
    filepath = 'data/raw/2024/Censo/csv/Agua proveniente de.xlsx - Output.csv'
    df = pd.read_csv(filepath, skiprows=9)
    df.columns = ['col0', 'CODIGO_COMUNA', 'COMUNA_NOMBRE'] + list(df.columns[3:])
    
    df['CODIGO_COMUNA'] = pd.to_numeric(df['CODIGO_COMUNA'], errors='coerce').astype('Int64')
    df = df[(df['CODIGO_COMUNA'] >= 13101) & (df['CODIGO_COMUNA'] <= 13605)].copy()
    
    # Convertir categorías a numéricas
    categories = list(ORIGEN_AGUA_MAPPING.keys())
    for cat in categories:
        if cat in df.columns:
            df[cat] = pd.to_numeric(df[cat], errors='coerce')
    
    # Obtener moda
    df['ORIGEN_AGUA_2024'] = 1.0
    for idx, row in df.iterrows():
        max_val = 0
        moda_code = 1
        for cat in categories:
            if cat in df.columns:
                val = row[cat]
                if pd.notna(val) and val > max_val:
                    max_val = val
                    moda_code = ORIGEN_AGUA_MAPPING[cat]
        df.at[idx, 'ORIGEN_AGUA_2024'] = float(moda_code)
    
    return df[['CODIGO_COMUNA', 'ORIGEN_AGUA_2024']]


def load_2024_data_households() -> pd.DataFrame:
    """Carga cantidad de hogares y personas 2024."""
    filepath = 'data/raw/2024/Censo/csv/Num de Hogares x Vivienda Particular.xlsx - Output.csv'
    df_hog = pd.read_csv(filepath, skiprows=9)
    df_hog.columns = ['col0', 'CODIGO_COMUNA', 'COMUNA_NOMBRE'] + list(df_hog.columns[3:])
    df_hog['CODIGO_COMUNA'] = pd.to_numeric(df_hog['CODIGO_COMUNA'], errors='coerce').astype('Int64')
    df_hog = df_hog[(df_hog['CODIGO_COMUNA'] >= 13101) & (df_hog['CODIGO_COMUNA'] <= 13605)].copy()
    
    # Convertir columnas a numéricas y sumar
    numeric_cols = df_hog.iloc[:, 3:-1]
    for col in numeric_cols.columns:
        df_hog[col] = pd.to_numeric(df_hog[col], errors='coerce')
    df_hog['TOTAL_HOGARES_2024'] = df_hog.iloc[:, 3:-1].sum(axis=1)
    
    filepath_per = 'data/raw/2024/Censo/csv/Num de Personas x Vivienda Particular.xlsx - Output.csv'
    df_per = pd.read_csv(filepath_per, skiprows=9)
    df_per.columns = ['col0', 'CODIGO_COMUNA', 'COMUNA_NOMBRE'] + list(df_per.columns[3:])
    df_per['CODIGO_COMUNA'] = pd.to_numeric(df_per['CODIGO_COMUNA'], errors='coerce').astype('Int64')
    df_per = df_per[(df_per['CODIGO_COMUNA'] >= 13101) & (df_per['CODIGO_COMUNA'] <= 13605)].copy()
    
    numeric_cols_per = df_per.iloc[:, 3:-1]
    for col in numeric_cols_per.columns:
        df_per[col] = pd.to_numeric(df_per[col], errors='coerce')
    df_per['TOTAL_PERSONAS_2024'] = df_per.iloc[:, 3:-1].sum(axis=1)
    
    result = df_hog[['CODIGO_COMUNA']].copy()
    result['TOTAL_HOGARES_2024'] = df_hog['TOTAL_HOGARES_2024'].values
    result['TOTAL_PERSONAS_2024'] = df_per['TOTAL_PERSONAS_2024'].values
    
    return result


def standardize_data() -> pd.DataFrame:
    """Pipeline de estandarización completa."""
    print("\n" + "="*80)
    print("ESTANDARIZACIÓN DE DATOS CENSO 2017-2024")
    print("="*80)
    
    # Cargar datos 2017
    df_2017 = load_2017_data()
    
    # Cargar datos 2024
    print("\nCargando Censo 2024...")
    df_2024_tipo = load_2024_data_type_dwelling()
    df_2024_dorm = load_2024_data_bedrooms()
    df_2024_techo = load_2024_data_roof()
    df_2024_agua = load_2024_data_water()
    df_2024_hogar = load_2024_data_households()
    
    # Fusionar datos 2024
    df_2024 = df_2024_hogar.copy()
    for df in [df_2024_tipo, df_2024_dorm, df_2024_techo, df_2024_agua]:
        df_2024 = df_2024.merge(df, on='CODIGO_COMUNA', how='left')
    
    print(f"Datos 2024 consolidados: {len(df_2024)} comunas")
    
    # Fusionar 2017 y 2024
    df_unified = df_2017.merge(df_2024, on='CODIGO_COMUNA', how='outer').sort_values('CODIGO_COMUNA')
    
    print(f"\nDatos unificados: {len(df_unified)} comunas")
    
    return df_unified


def save_standardized_data(df_unified: pd.DataFrame, output_dir: str = 'data/output') -> str:
    """Guarda datos estandarizados."""
    output_path = Path(output_dir)
    output_file = output_path / 'CENSO_2017_2024_RM_standardized.csv'
    
    df_unified.to_csv(output_file, index=False, sep=',')
    print(f"\nGuardado: {output_file}")
    
    return str(output_file)


def print_comparison_summary(df_unified: pd.DataFrame) -> None:
    """Imprime resumen comparativo."""
    print("\n" + "="*80)
    print("RESUMEN COMPARATIVO 2017 vs 2024")
    print("="*80)
    
    print("\nHogares y Personas:")
    print(f"  2017: {df_unified['TOTAL_HOGARES_2017'].sum():,.0f} hogares, "
          f"{df_unified['TOTAL_PERSONAS_2017'].sum():,.0f} personas")
    print(f"  2024: {df_unified['TOTAL_HOGARES_2024'].sum():,.0f} hogares, "
          f"{df_unified['TOTAL_PERSONAS_2024'].sum():,.0f} personas")
    
    print("\nPromedio de Dormitorios:")
    print(f"  2017: {df_unified['DORMITORIOS_PROMEDIO_2017'].mean():.2f}")
    print(f"  2024: {df_unified['DORMITORIOS_PROMEDIO_2024'].mean():.2f}")
    
    print("\nCrecimiento de población:")
    diff = df_unified['TOTAL_PERSONAS_2024'].sum() - df_unified['TOTAL_PERSONAS_2017'].sum()
    pct = (diff / df_unified['TOTAL_PERSONAS_2017'].sum()) * 100
    print(f"  {diff:+,.0f} personas ({pct:+.1f}%)")
    
    print("\nComunas con más crecimiento:")
    df_unified['CRECIMIENTO'] = df_unified['TOTAL_PERSONAS_2024'] - df_unified['TOTAL_PERSONAS_2017']
    top_growth = df_unified.nlargest(5, 'CRECIMIENTO')[['COMUNA_NOMBRE', 'CRECIMIENTO']]
    for idx, row in top_growth.iterrows():
        print(f"  {row['COMUNA_NOMBRE']}: {row['CRECIMIENTO']:+,.0f}")


def main() -> pd.DataFrame:
    """Ejecuta pipeline completo de estandarización."""
    try:
        df_unified = standardize_data()
        save_standardized_data(df_unified)
        print_comparison_summary(df_unified)
        
        print("\n" + "="*80)
        print("ESTANDARIZACIÓN COMPLETADA EXITOSAMENTE")
        print("="*80)
        
        return df_unified
        
    except Exception as e:
        print(f"\nERROR: {str(e)}")
        raise


if __name__ == "__main__":
    df = main()
