"""Exporta los datos del dashboard según su contrato (esquema ``pmhc.dashboard/1``).

Une la agregación comunal del modelo (``data/output/riesgo_comunal.csv``) con
la geometría de las comunas (``dashboard/data/comunas_rm.geojson``) y produce
un único objeto JSON que el dashboard consume. El contrato está en formato
largo (una fila por comuna y año) e indexado por el código CUT, de modo que
un año, censo o fuente nueva se agrega sin tocar el código del dashboard.

Estructura del contrato::

    {
      "esquema": "pmhc.dashboard/1",
      "meta":     {generado, anios, unidad, nivel_confianza, n_minimo_confiable, ...},
      "comunas":  [{cut, nombre, rings: [[[lon, lat], ...], ...]}],
      "series":   [{cut, anio, riesgo, observado, n, ic_inf, ic_sup, baja_precision}],
      "regional": [{anio, riesgo, observado, n}],
      "modelo":   {...}   // opcional: data/output/modelo_dashboard.json (src.exportar_modelo)
    }

- ``riesgo``: riesgo predicho (probabilidad calibrada media).
- ``observado``: tasa observada en CASEN, con su intervalo de Wilson
  (``ic_inf``, ``ic_sup``). El intervalo supone muestreo aleatorio simple de
  personas: no corrige por el efecto de diseño de CASEN ni por la correlación
  entre personas del mismo hogar, así que la incertidumbre real es mayor.
- ``regional``: promedios de la RM ponderados por personas encuestadas.

Uso: python -m src.exportar_dashboard [--salida ruta.json]
"""

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from src.config import (
    N_COMUNAS_RM,
    N_MINIMO_CONFIABLE,
    NIVEL_CONFIANZA,
    RUTA_GEOMETRIA_COMUNAL,
    RUTA_MODELO_DASHBOARD,
    RUTA_RIESGO_COMUNAL,
)

ESQUEMA = "pmhc.dashboard/1"
COLUMNAS_REQUERIDAS = ["comuna", "anio", "n_personas", "tasa_observada", "riesgo_predicho"]
DECIMALES = 4
Z_95 = 1.959963984540054


class ContratoInvalido(ValueError):
    """Los datos de entrada no cumplen el contrato del dashboard."""


def intervalo_wilson(p: float, n: int, z: float = Z_95) -> tuple:
    """Intervalo de confianza de Wilson para una proporción ``p`` observada en ``n`` casos."""
    if n <= 0:
        raise ValueError("n debe ser positivo")
    z2 = z * z
    denominador = 1 + z2 / n
    centro = (p + z2 / (2 * n)) / denominador
    margen = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / denominador
    # En p = 0 y p = 1 el límite correspondiente es exacto; se fija para evitar residuos de punto flotante.
    inferior = 0.0 if p == 0 else max(0.0, centro - margen)
    superior = 1.0 if p == 1 else min(1.0, centro + margen)
    return inferior, superior


def cargar_geometria(ruta: Path = RUTA_GEOMETRIA_COMUNAL) -> List[dict]:
    """Lee el GeoJSON comunal y devuelve ``[{cut, nombre, rings}]`` ordenado por CUT."""
    with open(ruta, encoding="utf-8") as f:
        geo = json.load(f)

    comunas = []
    for feature in geo["features"]:
        props, geom = feature["properties"], feature["geometry"]
        if geom["type"] == "Polygon":
            rings = geom["coordinates"]
        elif geom["type"] == "MultiPolygon":
            rings = [ring for poligono in geom["coordinates"] for ring in poligono]
        else:
            raise ContratoInvalido(f"Geometría no soportada para CUT {props.get('cut')}: {geom['type']}")
        comunas.append({"cut": int(props["cut"]), "nombre": props["nombre"], "rings": rings})

    cuts = [c["cut"] for c in comunas]
    if len(cuts) != len(set(cuts)):
        raise ContratoInvalido("La geometría tiene códigos CUT duplicados")
    return sorted(comunas, key=lambda c: c["cut"])


def validar_riesgo(agg: pd.DataFrame) -> pd.DataFrame:
    """Verifica columnas, tipos, rangos y unicidad de la tabla comuna-año."""
    faltantes = [c for c in COLUMNAS_REQUERIDAS if c not in agg.columns]
    if faltantes:
        raise ContratoInvalido(f"Faltan columnas en riesgo_comunal: {faltantes}")

    agg = agg.dropna(subset=COLUMNAS_REQUERIDAS).copy()
    agg["comuna"] = agg["comuna"].astype(int)
    agg["anio"] = agg["anio"].astype(int)
    agg["n_personas"] = agg["n_personas"].astype(int)

    duplicados = agg.duplicated(subset=["comuna", "anio"])
    if duplicados.any():
        raise ContratoInvalido(f"Hay {int(duplicados.sum())} pares comuna-año duplicados")
    for col in ("tasa_observada", "riesgo_predicho"):
        fuera = ~agg[col].between(0, 1)
        if fuera.any():
            raise ContratoInvalido(f"{col} fuera de [0, 1] en {int(fuera.sum())} filas")
    if (agg["n_personas"] <= 0).any():
        raise ContratoInvalido("n_personas debe ser positivo")
    return agg


def construir_contrato(
    agg: pd.DataFrame,
    comunas: List[dict],
    generado: Optional[str] = None,
) -> Dict:
    """Arma el objeto del contrato a partir de la tabla comuna-año y la geometría."""
    agg = validar_riesgo(agg)

    cuts_geo = {c["cut"] for c in comunas}
    sin_geometria = sorted(set(agg["comuna"]) - cuts_geo)
    if sin_geometria:
        raise ContratoInvalido(f"Comunas con datos pero sin geometría: {sin_geometria}")

    anios = sorted(int(a) for a in agg["anio"].unique())
    avisos = []
    if len(cuts_geo) != N_COMUNAS_RM:
        avisos.append(f"La geometría tiene {len(cuts_geo)} comunas (se esperaban {N_COMUNAS_RM}).")
    for anio, g in agg.groupby("anio"):
        faltan = sorted(cuts_geo - set(g["comuna"]))
        if faltan:
            avisos.append(f"{anio}: {len(faltan)} comunas sin dato ({faltan}).")

    # Si el CSV trae nombres, prevalecen sobre los de la geometría.
    if "comuna_nombre" in agg.columns:
        nombres = agg.drop_duplicates("comuna").set_index("comuna")["comuna_nombre"].to_dict()
        comunas = [{**c, "nombre": nombres.get(c["cut"], c["nombre"])} for c in comunas]

    series = []
    for fila in agg.sort_values(["comuna", "anio"]).itertuples(index=False):
        ic_inf, ic_sup = intervalo_wilson(float(fila.tasa_observada), int(fila.n_personas))
        series.append({
            "cut": int(fila.comuna),
            "anio": int(fila.anio),
            "riesgo": round(float(fila.riesgo_predicho), DECIMALES),
            "observado": round(float(fila.tasa_observada), DECIMALES),
            "n": int(fila.n_personas),
            "ic_inf": round(ic_inf, DECIMALES),
            "ic_sup": round(ic_sup, DECIMALES),
            "baja_precision": bool(fila.n_personas < N_MINIMO_CONFIABLE),
        })

    regional = []
    for anio, g in agg.groupby("anio"):
        peso = g["n_personas"].sum()
        regional.append({
            "anio": int(anio),
            "riesgo": round(float((g["riesgo_predicho"] * g["n_personas"]).sum() / peso), DECIMALES),
            "observado": round(float((g["tasa_observada"] * g["n_personas"]).sum() / peso), DECIMALES),
            "n": int(peso),
        })

    return {
        "esquema": ESQUEMA,
        "meta": {
            "generado": generado or datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "anios": anios,
            "unidad": "personas",
            "factor_expansion": False,
            "nivel_confianza": NIVEL_CONFIANZA,
            "n_minimo_confiable": N_MINIMO_CONFIABLE,
            "modelo": "Random Forest · predicción fuera de muestra (5 folds) · calibración isotónica",
            "avisos": avisos,
        },
        "comunas": comunas,
        "series": series,
        "regional": regional,
    }


def cargar_modelo(ruta: Path = RUTA_MODELO_DASHBOARD) -> Optional[Dict]:
    """Lee la sección opcional ``modelo`` (de ``src.exportar_modelo``); None si el archivo no existe."""
    ruta = Path(ruta)
    if not ruta.exists():
        print(f"[ADVERTENCIA] Sin {ruta.name}: el dashboard mostrará la pestaña del modelo sin datos "
              "(corre python main.py o python -m src.exportar_modelo).")
        return None
    with open(ruta, encoding="utf-8") as f:
        modelo = json.load(f)
    if not isinstance(modelo, dict):
        raise ContratoInvalido(f"{ruta.name} debe contener un objeto JSON")
    return modelo


def exportar(
    ruta_riesgo: Path = RUTA_RIESGO_COMUNAL,
    ruta_geometria: Path = RUTA_GEOMETRIA_COMUNAL,
    ruta_modelo: Optional[Path] = RUTA_MODELO_DASHBOARD,
) -> Dict:
    """Lee las entradas desde disco y devuelve el contrato listo para serializar.

    Si existe ``ruta_modelo`` se agrega la clave opcional ``modelo``; con
    ``ruta_modelo=None`` se omite.
    """
    agg = pd.read_csv(ruta_riesgo)
    contrato = construir_contrato(agg, cargar_geometria(ruta_geometria))
    modelo = cargar_modelo(ruta_modelo) if ruta_modelo is not None else None
    if modelo is not None:
        contrato["modelo"] = modelo
    for aviso in contrato["meta"]["avisos"]:
        print(f"[ADVERTENCIA] {aviso}")
    print(f"[OK] Contrato {ESQUEMA}: {len(contrato['comunas'])} comunas, "
          f"{len(contrato['series'])} filas, años {contrato['meta']['anios']}"
          f"{', con sección modelo' if modelo is not None else ''}")
    return contrato


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--riesgo", type=Path, default=RUTA_RIESGO_COMUNAL)
    parser.add_argument("--geometria", type=Path, default=RUTA_GEOMETRIA_COMUNAL)
    parser.add_argument("--modelo", type=Path, default=RUTA_MODELO_DASHBOARD)
    parser.add_argument("--salida", type=Path, required=True, help="Ruta del JSON a escribir")
    args = parser.parse_args()

    contrato = exportar(args.riesgo, args.geometria, args.modelo)
    args.salida.parent.mkdir(parents=True, exist_ok=True)
    args.salida.write_text(json.dumps(contrato, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"[OK] Guardado: {args.salida}")


if __name__ == "__main__":
    main()
