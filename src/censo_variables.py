"""Catálogo de las 58 variables del Censo 2017 que entran al modelo (anexo de la memoria).

Cada columna de ``censo2017_rm_distribucion_comunal.csv`` (salvo ``COMUNA`` y
``COMUNA_NOMBRE``) se documenta con su pregunta de origen en el microdato de
Viviendas, qué mide y si mide hacinamiento, dormitorios o personas por vivienda.

Uso: python -m src.censo_variables
"""

import re
from pathlib import Path

import pandas as pd

from src.config import DIR_FASE6, DIR_PROCESADOS

RUTA_CENSO = DIR_PROCESADOS / "censo2017_rm_distribucion_comunal.csv"
DIR_SALIDA_DEFECTO = DIR_FASE6

# columna base -> (variable del microdato, descripción de la pregunta)
# Nota: P03A son los muros exteriores y P03B la cubierta del techo (confirmado en la Fase 6 con
# verificar_materiales), pero data_cleaning los nombra al revés (MAT_TECHO = P03A); se conservan los
# nombres de columna por compatibilidad y las descripciones dicen lo que miden.
ORIGEN = {
    "N_VIVIENDAS": ("(conteo de filas)", "Número de registros de vivienda del microdato en la comuna (particulares y colectivas)"),
    "N_DORMITORIOS": ("P04", "Número de piezas usadas como dormitorio en la vivienda"),
    "N_HOGARES": ("CANT_HOG", "Cantidad de hogares que residen en la vivienda"),
    "N_PERSONAS": ("CANT_PER", "Cantidad de personas que residen en la vivienda"),
    "TIPO_VIVIENDA": ("P01", "Tipo de vivienda (casa, departamento, pieza, mediagua, etc.)"),
    "OCUPACION_VIVIENDA": ("P02", "Condición de ocupación de la vivienda"),
    "MAT_TECHO": ("P03A", "Material de construcción de los muros exteriores (la columna se llama MAT_TECHO por un nombre invertido)"),
    "MAT_PAREDES": ("P03B", "Material de construcción de la cubierta del techo (la columna se llama MAT_PAREDES por un nombre invertido)"),
    "MAT_PISO": ("P03C", "Material de construcción del piso"),
    "ORIGEN_AGUA": ("P05", "Origen del agua de la vivienda"),
}
ESTADISTICOS = {
    "MEDIA": "media de las viviendas de la comuna", "MEDIANA": "mediana de las viviendas de la comuna",
    "STD": "desviación estándar entre las viviendas de la comuna",
    "P10": "percentil 10", "P25": "percentil 25", "P75": "percentil 75", "P90": "percentil 90",
}
MIDE_HACINAMIENTO = {
    "N_DORMITORIOS": "Sí: dormitorios por vivienda (denominador del hacinamiento)",
    "N_PERSONAS": "Sí: personas por vivienda (numerador del hacinamiento)",
    "N_HOGARES": "Parcial: hogares por vivienda (allegamiento externo)",
}


def construir_catalogo(ruta: Path = RUTA_CENSO) -> pd.DataFrame:
    """Una fila por columna predictiva del Censo (todas menos la llave y el nombre de comuna)."""
    columnas = [c for c in pd.read_csv(ruta, nrows=0).columns if c not in ("COMUNA", "COMUNA_NOMBRE")]
    filas = []
    for col in columnas:
        m = re.match(r"^(.*)_PROP_(\d+)$", col)
        if col == "N_VIVIENDAS":
            base, detalle = "N_VIVIENDAS", "conteo"
        elif m:
            base, detalle = m.group(1), f"proporción de viviendas con la categoría {m.group(2)} del código"
        else:
            base, estad = col.rsplit("_", 1)
            detalle = ESTADISTICOS[estad]
        origen, pregunta = ORIGEN[base]
        mide = MIDE_HACINAMIENTO.get(base, "No")
        filas.append({"columna": col, "variable_origen": origen, "pregunta_origen": pregunta,
                      "que_mide": f"{pregunta}: {detalle}", "mide_hacinamiento_dormitorios_personas": mide})
    return pd.DataFrame(filas)


def main(dir_salida: Path = DIR_SALIDA_DEFECTO) -> pd.DataFrame:
    """Guarda ``censo_variables.csv`` y ``censo_variables.md`` en ``dir_salida``."""
    cat = construir_catalogo()
    dir_salida.mkdir(parents=True, exist_ok=True)
    cat.to_csv(dir_salida / "censo_variables.csv", index=False, encoding="utf-8-sig")
    lineas = ["| N.° | Columna | Variable de origen | Qué mide | Mide hacinamiento, dormitorios o personas por vivienda |",
              "|---|---|---|---|---|"]
    for i, r in enumerate(cat.itertuples(index=False), start=1):
        lineas.append(f"| {i} | {r.columna} | {r.variable_origen} | {r.que_mide} | {r.mide_hacinamiento_dormitorios_personas} |")
    (dir_salida / "censo_variables.md").write_text("\n".join(lineas) + "\n", encoding="utf-8")
    print(f"[OK] {len(cat)} variables del Censo documentadas en {dir_salida}")
    return cat


if __name__ == "__main__":
    main()


def verificar_materiales() -> pd.DataFrame:
    """Compara las proporciones comunales de P03A y P03B del Censo 2017 con el material de muros (v2) de CASEN.

    CASEN ``v2`` (material de los muros) comparte categorías con el Censo: 1 hormigón, 2 albañilería,
    3 tabique forrado, 4 tabique sin forro, 5 adobe, 6 precario. Si ``MAT_TECHO`` (P03A) fueran los
    techos, no seguiría a ``v2`` entre comunas; sigue con correlaciones de 0,74 a 0,96 en las categorías
    1 a 5 (sobre 0,85 en las categorías 1, 2, 3 y 5), mientras ``MAT_PAREDES`` (P03B) no. Devuelve la correlación comunal de cada categoría
    ``k`` de ``MAT_TECHO`` y ``MAT_PAREDES`` con la proporción de hogares CASEN con ``v2 = k``.
    """
    censo = pd.read_csv(RUTA_CENSO).set_index("COMUNA")
    casen = pd.concat([pd.read_csv(DIR_PROCESADOS / f"casen_{a}_processed_rm.csv", usecols=["comuna", "v2"])
                       for a in (2017, 2022, 2024)])
    v2 = pd.crosstab(casen["comuna"], casen["v2"], normalize="index")
    filas = []
    for columna in ("MAT_TECHO", "MAT_PAREDES"):
        for k in range(1, 7):
            col = f"{columna}_PROP_{k}"
            if col in censo.columns and k in v2.columns:
                filas.append({"columna": columna, "categoria": k, "correlacion_con_v2": float(censo[col].corr(v2[k]))})
    return pd.DataFrame(filas)
