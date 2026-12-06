"""Convierte las bases oficiales de CASEN (STATA) al CSV que lee la limpieza.

El repositorio no incluye datos. Cada integrante descarga las bases STATA del
Observatorio Social (Ministerio de Desarrollo Social y Familia) y las convierte
con este módulo, que escribe ``data/raw/CASEN/{año}/casen_{año}.csv`` con todas
las columnas de la base oficial y verifica que estén las que usa el proyecto.

Archivos oficiales verificados contra ``reports/audit_logs``:

- 2017: ``casen_2017.dta.zip`` (no ``casen_2017_stata.rar``, que trae otra versión).
- 2022: ``casen_2022.dta``, versión original (no la «STATA_18 marzo 2024»).
- 2024: ``casen_2024.dta``.

Uso (desde la raíz del repositorio):
    python -m src.preparar_casen --anio 2017 --dta ruta/casen_2017.dta.zip
    python -m src.preparar_casen --anio 2022 --dta ruta/casen_2022.dta
    python -m src.preparar_casen --anio 2024 --dta ruta/casen_2024.dta
"""

import argparse
import zipfile
from pathlib import Path
from typing import Dict, List

import pandas as pd

from src.config import DIR_CASEN_CRUDOS

# Columnas sin las cuales el proyecto no puede reproducir la metodología.
# (nombre en la base oficial -> para qué se usa)
COLUMNAS_OBLIGATORIAS: Dict[str, str] = {
    "folio": "identificador de hogar: validación agrupada por hogar y quintil de ingreso",
    "expr": "factor de expansión regional: análisis de sensibilidad ponderado",
    "ytotcorh": "ingreso del hogar: quintil de ingreso por año",
    "estrato": "estrato muestral: de él se deriva la comuna",
    "region": "región: filtro de la Región Metropolitana",
    "hh_d_hacina_2015": "variable objetivo (hacinamiento, 2,5 o más personas por dormitorio)",
}

INSTRUCCIONES = (
    "Descarga la base STATA oficial de CASEN desde el Observatorio Social "
    "(observatorio.ministeriodesarrollosocial.gob.cl) y conviértela con:\n"
    "    python -m src.preparar_casen --anio {anio} --dta <ruta al .dta o .dta.zip>\n"
    "Un CSV reducido o preprocesado no sirve: le faltan el folio del hogar y el factor de expansión."
)


def columnas_faltantes(columnas) -> List[str]:
    """Devuelve las columnas obligatorias que no están (acepta 'hh_d_hacina' ya renombrada)."""
    presentes = set(columnas)
    if "hh_d_hacina" in presentes:
        presentes.add("hh_d_hacina_2015")
    return [c for c in COLUMNAS_OBLIGATORIAS if c not in presentes]


def mensaje_faltantes(anio: int, faltantes: List[str]) -> str:
    detalle = "\n".join(f"  - {c}: {COLUMNAS_OBLIGATORIAS[c]}" for c in faltantes)
    return (f"El CSV crudo de CASEN {anio} no es la base oficial completa. Faltan:\n{detalle}\n"
            + INSTRUCCIONES.format(anio=anio))


def leer_dta(ruta: Path) -> pd.DataFrame:
    """Lee un .dta, o el único .dta dentro de un .zip, sin convertir las categorías a texto."""
    ruta = Path(ruta)
    if ruta.suffix.lower() == ".zip":
        with zipfile.ZipFile(ruta) as z:
            internos = [n for n in z.namelist() if n.lower().endswith(".dta")]
            if len(internos) != 1:
                raise ValueError(f"{ruta.name} debe contener exactamente un .dta (tiene {len(internos)})")
            with z.open(internos[0]) as f:
                return pd.read_stata(f, convert_categoricals=False)
    return pd.read_stata(ruta, convert_categoricals=False)


def preparar(anio: int, ruta_dta: Path, dir_salida: Path = DIR_CASEN_CRUDOS) -> Path:
    """Convierte la base oficial de un año a ``{dir_salida}/{año}/casen_{año}.csv`` y la valida."""
    df = leer_dta(ruta_dta)
    faltantes = columnas_faltantes(df.columns)
    if faltantes:
        raise ValueError(f"{Path(ruta_dta).name} no parece la base oficial de CASEN {anio}.\n"
                         + mensaje_faltantes(anio, faltantes))
    salida = Path(dir_salida) / str(anio) / f"casen_{anio}.csv"
    salida.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(salida, index=False)
    print(f"[OK] CASEN {anio}: {df.shape[0]} filas y {df.shape[1]} columnas -> {salida}")
    return salida


def main() -> None:
    parser = argparse.ArgumentParser(description="Convierte la base STATA oficial de CASEN al CSV del proyecto.")
    parser.add_argument("--anio", type=int, required=True, choices=[2017, 2022, 2024])
    parser.add_argument("--dta", type=Path, required=True, help="Ruta al .dta o .dta.zip oficial")
    args = parser.parse_args()
    preparar(args.anio, args.dta)


if __name__ == "__main__":
    main()
