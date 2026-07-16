# Prepara los datos de CASEN (ya limpios) para entrenar los modelos.

from pathlib import Path
from typing import Tuple

import pandas as pd

DIRECTORIO_PROCESADOS = Path("data/processed")
AÑOS_CASEN = (2017, 2022, 2024)

COLUMNA_OBJETIVO = "hh_d_hacina"
VARIABLES_CATEGORICAS = ["ten_viv", "r1a", "v1", "v2"]
VARIABLES_CONTINUAS = ["ytotcorh", "esc", "edad", "allega_int", "allega_ext"]


# Carga un año de CASEN y le agrega la columna 'año'.
def cargar_casen_año(año: int, directorio: Path = DIRECTORIO_PROCESADOS) -> pd.DataFrame:
    df = pd.read_csv(directorio / f"casen_{año}_processed_rm.csv")
    df["año"] = año
    return df


# Junta los años de CASEN (2017, 2022, 2024) en un solo DataFrame.
def cargar_casen_todos(
    años: Tuple[int, ...] = AÑOS_CASEN,
    directorio: Path = DIRECTORIO_PROCESADOS,
) -> pd.DataFrame:
    return pd.concat([cargar_casen_año(a, directorio) for a in años], ignore_index=True)


# Separa el DataFrame en X (features) e y (target).
# Las categóricas se pasan a columnas 0/1 (one-hot) antes de dividir en
# train/test, para que ambos conjuntos queden con las mismas columnas.
def construir_matriz_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    y = df[COLUMNA_OBJETIVO].astype(int)

    categoricas = [c for c in VARIABLES_CATEGORICAS if c in df.columns]
    continuas = [c for c in VARIABLES_CONTINUAS if c in df.columns]

    X_cat = pd.get_dummies(df[categoricas].astype("Int64").astype(str), prefix=categoricas)
    X_num = df[continuas].astype(float).reset_index(drop=True)
    X = pd.concat([X_num, X_cat.reset_index(drop=True)], axis=1)
    return X, y
