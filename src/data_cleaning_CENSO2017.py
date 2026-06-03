"""Limpieza y procesamiento de datos del Censo 2017.
Filtra datos de la Región Metropolitana y agrega por comuna.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Tuple

# Códigos y nombres de comunas de la Región Metropolitana
COMUNAS_RM = {
    13101: 'Santiago',
    13102: 'Cerrillos',
    13103: 'Cerro Navia',
    13104: 'Conchalí',
    13105: 'El Bosque',
    13106: 'Estación Central',
    13107: 'Huechuraba',
    13108: 'Independencia',
    13109: 'La Cisterna',
    13110: 'La Florida',
    13111: 'La Granja',
    13112: 'La Pintana',
    13113: 'La Reina',
    13114: 'Las Condes',
    13115: 'Lo Barnechea',
    13116: 'Lo Espejo',
    13117: 'Lo Prado',
    13118: 'Macul',
    13119: 'Maipú',
    13120: 'Ñuñoa',
    13121: 'Pedro Aguirre Cerda',
    13122: 'Peñalolén',
    13123: 'Providencia',
    13124: 'Pudahuel',
    13125: 'Quilicura',
    13126: 'Quinta Normal',
    13127: 'Recoleta',
    13128: 'Renca',
    13129: 'San Joaquín',
    13130: 'San Miguel',
    13131: 'San Ramón',
    13132: 'Vitacura',
    13201: 'Puente Alto',
    13202: 'Pirque',
    13203: 'San José de Maipo',
    13301: 'Colina',
    13302: 'Lampa',
    13303: 'Tiltil',
    13401: 'San Bernardo',
    13402: 'Buin',
    13403: 'Calera de Tango',
    13404: 'Paine',
    13501: 'Melipilla',
    13502: 'Alhué',
    13503: 'Curacaví',
    13504: 'María Pinto',
    13505: 'San Pedro',
    13601: 'Talagante',
    13602: 'El Monte',
    13603: 'Isla de Maipo',
    13604: 'Padre Hurtado',
    13605: 'Peñaflor',
}

# Columnas a mantener de los datos crudos
COLUMNS_TO_KEEP = ['REGION', 'PROVINCIA', 'COMUNA', 'AREA', 'P01', 'P03A', 'P03B', 'P03C', 'P04', 'P05', 'CANT_HOG', 'CANT_PER']

# Columnas importantes para análisis
IMPORTANT_COLUMNS = ['P01', 'P03A', 'P03B', 'P03C', 'P04', 'P05', 'CANT_HOG']


def load_raw_data_2017(filepath: str) -> pd.DataFrame:
    """Carga datos crudos del Censo 2017 desde CSV."""
    print(f"Cargando datos desde {filepath}...")
    df = pd.read_csv(filepath, sep=';')
    print(f"Se cargaron {len(df)} filas con {len(df.columns)} columnas")
    return df


def filter_region_13(df: pd.DataFrame) -> pd.DataFrame:
    """Filtra datos para Región 13 con comunas válidas."""
    print("\nFiltrando para Región Metropolitana (Región 13)...")
    
    df_region13 = df[df['REGION'] == 13].copy()
    print(f"Registros en Región 13: {len(df_region13)}")
    
    valid_comunas = set(COMUNAS_RM.keys())
    df_filtered = df_region13[df_region13['COMUNA'].isin(valid_comunas)].copy()
    print(f"Registros con comunas válidas: {len(df_filtered)}")
    
    return df_filtered


def clean_and_prepare_data(df: pd.DataFrame) -> pd.DataFrame:
    """Limpia datos: selecciona columnas, maneja valores inválidos (98, 99) y agrega nombres de comunas."""
    print("\nLimpiando datos...")
    
    df_clean = df[COLUMNS_TO_KEEP].copy()
    df_clean['COMUNA_NOMBRE'] = df_clean['COMUNA'].map(COMUNAS_RM)
    
    for col in IMPORTANT_COLUMNS:
        if col in df_clean.columns:
            df_clean.loc[df_clean[col].isin([98, 99]), col] = np.nan
    
    print(f"Datos limpios: {df_clean.shape}")
    print(f"Valores faltantes:\n{df_clean[IMPORTANT_COLUMNS].isnull().sum()}")
    
    return df_clean


def aggregate_by_commune(df: pd.DataFrame) -> pd.DataFrame:
    """Agrega datos por comuna calculando estadísticas de variables clave."""
    print("\nAgregando datos por comuna...")
    
    aggregations = {
        'REGION': 'first',
        'PROVINCIA': 'first',
        'AREA': 'sum',
        'P01': lambda x: x.mode()[0] if len(x.mode()) > 0 else x.iloc[0],
        'P03A': lambda x: x.mode()[0] if len(x.mode()) > 0 else x.iloc[0],
        'P03B': lambda x: x.mode()[0] if len(x.mode()) > 0 else x.iloc[0],
        'P03C': lambda x: x.mode()[0] if len(x.mode()) > 0 else x.iloc[0],
        'P04': 'mean',
        'P05': lambda x: x.mode()[0] if len(x.mode()) > 0 else x.iloc[0],
        'CANT_HOG': 'sum',
        'CANT_PER': 'sum',
    }
    
    df_aggregated = df.groupby(['COMUNA', 'COMUNA_NOMBRE'], as_index=False).agg(aggregations)
    
    df_aggregated['P04'] = df_aggregated['P04'].round(2)
    df_aggregated = df_aggregated.rename(columns={
        'P01': 'P01_TIPO_VIVIENDA_MODA',
        'P03A': 'P03A_TECHO_MODA',
        'P03B': 'P03B_PAREDES_MODA',
        'P03C': 'P03C_PISO_MODA',
        'P04': 'P04_DORMITORIOS_PROMEDIO',
        'P05': 'P05_AGUA_MODA',
        'CANT_HOG': 'CANT_HOGARES',
        'CANT_PER': 'CANT_PERSONAS',
        'AREA': 'AREA_TOTAL',
    })
    
    print(f"Datos agregados: {df_aggregated.shape}")
    print(f"\nVista previa:\n{df_aggregated.head()}")
    
    return df_aggregated


def save_processed_data(df_filtered: pd.DataFrame, df_aggregated: pd.DataFrame, 
                       output_dir: str = 'data/output') -> Tuple[str, str]:
    """Guarda datos procesados en archivos CSV."""
    print(f"\nGuardando datos en {output_dir}...")
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    filtered_file = output_path / 'CENSO2017_RM_cleaned.csv'
    df_filtered.to_csv(filtered_file, index=False, sep=',')
    print(f"Guardado: {filtered_file}")
    
    aggregated_file = output_path / 'CENSO2017_RM_by_commune.csv'
    df_aggregated.to_csv(aggregated_file, index=False, sep=',')
    print(f"Guardado: {aggregated_file}")
    
    return str(filtered_file), str(aggregated_file)
