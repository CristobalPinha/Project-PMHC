import pandas as pd
import csv
from pathlib import Path
from typing import List, Tuple


def limpiar_csv_sin_ceros(input_file: Path, output_file: Path) -> Tuple[int, int]:
    """
    Elimina filas que contengan valores '0' en cualquier columna de datos preservando el encabezado.
    """
    rows_removed = 0
    rows_kept = 0
    
    with open(input_file, 'r', encoding='utf-8') as inp, \
         open(output_file, 'w', newline='', encoding='utf-8') as out:
        
        reader = csv.reader(inp)
        writer = csv.writer(out)
        
        for idx, row in enumerate(reader):
            # Preservar encabezado
            if idx == 0:
                writer.writerow(row)
                rows_kept += 1
                continue
            
            # Verificar si alguna columna tiene "0"
            has_zero = any(str(cell).strip() == "0" for cell in row[2:])  # Ignorar código y nombre
            
            if not has_zero:
                writer.writerow(row)
                rows_kept += 1
            else:
                rows_removed += 1
    
    return rows_removed, rows_kept


def consolidar_csv(csv_files: List[Path], output_file: Path, skip_rows: int = 9) -> None:
    """
    Consolida múltiples CSV limpiados en un único archivo uniendo por el código de la comuna.
    """
    consolidated_df = None
    archivos_validos = []
    
    # Primero validar archivos
    for csv_file in csv_files:
        df = pd.read_csv(csv_file, skiprows=skip_rows)
        
        # Si el archivo tiene muy pocas filas, saltarlo
        if len(df) < 5:
            print(f" Saltando (insuficientes datos): {csv_file.name}")
            continue
        
        archivos_validos.append(csv_file)
    
    if not archivos_validos:
        print("No hay archivos con datos suficientes para consolidar")
        return
    
    # Procesar archivos válidos
    for csv_file in archivos_validos:
        print(f"  Leyendo: {csv_file.name}")
        
        # Leer CSV saltando metadatos
        df = pd.read_csv(csv_file, skiprows=skip_rows)
        
        # Limpiar nombres de columnas
        df.columns = df.columns.str.strip()
        
        # Eliminar columnas sin nombre
        df = df.loc[:, ~df.columns.str.contains('^Unnamed', na=False)]
        df.columns = df.columns.str.strip()
        
        print(f"    Estructura: {len(df)} filas × {len(df.columns)} columnas")
        
        if consolidated_df is None:
            # Primer archivo como base
            consolidated_df = df.copy()
            print(f"    Establecido como base")
        else:
            # Unir por Código
            file_prefix = csv_file.stem.replace('_LIMPIO', '').replace(' ', '_')[:20]
            
            # Verificar que 'Código' existe
            if 'Código' not in df.columns:
                print(f" No se encontró columna 'Código'. Saltando este archivo.")
                print(f" El archivo omitido es: {csv_file.name}")
                continue
            
            # Renombrar columnas excepto Código y Nombre de Comuna
            rename_dict = {col: f"{col}_{file_prefix}" 
                          for col in df.columns 
                          if col not in ['Código', 'Nombre de Comuna']}
            
            df_renamed = df.rename(columns=rename_dict)
            cols_to_join = ['Código'] + [col for col in df_renamed.columns 
                                         if col not in ['Código', 'Nombre de Comuna']]
            df_to_join = df_renamed[cols_to_join]
            
            # Merge
            consolidated_df = consolidated_df.merge(
                df_to_join,
                on='Código',
                how='outer'
            )
            print(f"    Unido exitosamente")
    
    # Guardar solo si hay datos
    if consolidated_df is None:
        print(f"\nNo se pudo generar consolidado (sin datos válidos)")
        return
    
    # Ordenar por código
    consolidated_df = consolidated_df.sort_values('Código').reset_index(drop=True)
    
    # Guardar
    consolidated_df.to_csv(output_file, index=False, encoding='utf-8')
    print(f"\nConsolidado guardado: {output_file.name}")
    print(f"  Dimensiones: {consolidated_df.shape[0]} filas × {consolidated_df.shape[1]} columnas")