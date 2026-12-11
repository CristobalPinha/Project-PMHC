"""Censo 2024 (tablas comunales Redatam): consolidación exploratoria.

EXPLORATORIO, NO INTEGRADO AL MODELO. Ningún módulo de ``src/``, ``dashboard/`` ni
``main.py`` importa este archivo. Se ejecuta aparte con
``python -m src.exploratorio.censo2024`` y escribe
``data/processed/censo2024_rm_matrices_comunales.csv``, que nadie lee.
"""

import re
import unicodedata
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

from src.data_cleaning import diagnosticar_dataframe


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


if __name__ == "__main__":
    from src.config import DIR_PROCESADOS

    df_censo2024 = procesar_censo2024()
    DIR_PROCESADOS.mkdir(parents=True, exist_ok=True)
    ruta = DIR_PROCESADOS / "censo2024_rm_matrices_comunales.csv"
    df_censo2024.to_csv(ruta, index=False)
    print(f"[OK] Guardado: {ruta}")
