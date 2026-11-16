"""Evidencia del hacinamiento por categoría oficial de CASEN (RM, 2017, 2022 y 2024).

La variable objetivo ``hh_d_hacina`` equivale a 2,5 o más personas por
dormitorio (ver ``src.config.UMBRAL_HACINAMIENTO``). Este módulo calcula, con
los microdatos crudos, cuántas personas y hogares caen en cada categoría
oficial (sin hacinamiento, medio, alto y crítico) para respaldar la decisión
sobre el nombre de la variable.

Variables CASEN (RM, ``region == 13``):

- ``ind_hacina``: categoría oficial (1 sin, 2 medio bajo de 2,5 a 3,49, 3 medio
  alto de 3,5 a 4,9, 4 crítico de 5 o más; otro valor = sin dato). En el libro
  de códigos 2017 se llama ``hacinamiento``.
- Reconstrucción (sintaxis del libro de códigos 2017): ``npersxdorm = numper / v27a``
  si ``v28 == 1`` (dormitorios de la vivienda); si ``v28 > 1`` (hogares que comparten
  la vivienda) se usan los dormitorios que ocupa el hogar (``v30a`` en 2017, ``v29a`` en 2022 y 2024).
  Sin dormitorios (``v27a = 0`` o dormitorios del hogar = 0) es crítico. En 2022 y 2024
  ``v28`` viene vacío en la mayoría de los hogares: se trata como una vivienda de un hogar.

Uso: python -m src.evidencia_hacinamiento
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import ANIOS_CASEN, CODIGO_REGION_RM, DIR_CASEN_CRUDOS

DIR_SALIDA_DEFECTO = Path(r"C:\pmhc_doc\fase6")
CATEGORIAS = {1: "sin_hacinamiento", 2: "medio_2.5_a_3.49", 3: "alto_3.5_a_4.9", 4: "critico_5_o_mas"}
VAR_DORM_HOGAR = {2017: "v30a", 2022: "v29a", 2024: "v29a"}
COLUMNAS = ["folio", "region", "estrato", "numper", "ind_hacina", "hh_d_hacina_2015", "v27a", "v28"]


def categoria_desde_personas_por_dormitorio(numper, dorm_vivienda, v28, dorm_hogar) -> pd.Series:
    """Reconstruye la categoría oficial (1 a 4) con la sintaxis del libro de códigos 2017; 9 = sin dato."""
    dorm = np.where(v28 > 1, dorm_hogar, dorm_vivienda)
    dorm = pd.Series(dorm, index=numper.index, dtype="float64")
    valido = dorm.notna() & (dorm != 99) & (dorm != -88) & (dorm >= 0) & numper.notna()
    razon = numper / dorm.where(dorm > 0)
    cat = pd.Series(9, index=numper.index)
    cat[valido & (razon < 2.5)] = 1
    cat[valido & (razon >= 2.5) & (razon < 3.5)] = 2
    cat[valido & (razon >= 3.5) & (razon < 5)] = 3
    cat[valido & ((razon >= 5) | (dorm == 0))] = 4
    return cat


def cargar_rm(anio: int) -> pd.DataFrame:
    """Lee del CSV crudo las columnas necesarias de la RM y deriva la comuna desde ``estrato``."""
    ruta = DIR_CASEN_CRUDOS / str(anio) / f"casen_{anio}.csv"
    usar = COLUMNAS + [VAR_DORM_HOGAR[anio]]
    df = pd.read_csv(ruta, usecols=usar, low_memory=False)
    df = df[df["region"] == CODIGO_REGION_RM].copy()
    df["comuna"] = df["estrato"].astype("int64").astype(str).str[:5].astype(int)
    df["cat_reconstruida"] = categoria_desde_personas_por_dormitorio(
        df["numper"], df["v27a"], df["v28"], df[VAR_DORM_HOGAR[anio]])
    df["cat_oficial"] = df["ind_hacina"].where(df["ind_hacina"].isin(CATEGORIAS), 9)
    return df


def resumen_anio(df: pd.DataFrame) -> dict:
    """Personas, hogares y comunas con pocos casos críticos para un año (solo categorías válidas)."""
    # Mismo universo que el modelo: categoría oficial válida y hh_d_hacina informado.
    valido = df[df["cat_oficial"].isin(CATEGORIAS) & df["hh_d_hacina_2015"].notna()]
    hogares = valido.drop_duplicates("folio")
    salida = {"personas_rm_total": int(len(df)), "hogares_rm_total": int(df["folio"].nunique()),
              "personas_con_dato": int(len(valido)), "hogares_con_dato": int(len(hogares)),
              "personas_sin_dato": int(len(df) - len(valido))}
    for unidad, base in (("personas", valido), ("hogares", hogares)):
        conteo = base["cat_oficial"].value_counts()
        salida[unidad] = {CATEGORIAS[c]: {"n": int(conteo.get(c, 0)),
                                          "pct": round(100 * conteo.get(c, 0) / len(base), 3)}
                          for c in CATEGORIAS}
        crit = base[base["cat_oficial"] == 4].groupby("comuna").size().reindex(
            sorted(df["comuna"].unique()), fill_value=0)
        salida[f"comunas_criticas_{unidad}"] = {
            "cero_casos": int((crit == 0).sum()), "menos_de_5": int((crit < 5).sum()),
            "menos_de_10": int((crit < 10).sum()), "n_comunas": int(len(crit)),
            "maximo": int(crit.max()), "mediana": float(crit.median())}
    salida["cruce_hh_d_hacina_vs_ind_hacina"] = (
        pd.crosstab(df["cat_oficial"], df["hh_d_hacina_2015"].fillna(-1)).astype(int)
        .rename(index=lambda c: CATEGORIAS.get(c, "sin_dato"), columns=lambda c: f"hh_d_hacina={c:g}")
        .to_dict(orient="index"))
    r = df["cat_reconstruida"]
    comparables = df["cat_oficial"].isin(CATEGORIAS) & r.isin(CATEGORIAS)
    salida["reconstruccion_numper_dormitorios"] = {
        "coincide_con_ind_hacina_pct": round(100 * float((r[comparables] == df.loc[comparables, "cat_oficial"]).mean()), 2),
        "n_comparables": int(comparables.sum())}
    return salida


def main(dir_salida: Path = DIR_SALIDA_DEFECTO) -> dict:
    """Calcula la evidencia por año y total y la guarda en ``hacinamiento_critico.json``."""
    dfs = {a: cargar_rm(a) for a in ANIOS_CASEN}
    for a, d in dfs.items():
        d["anio"] = a
    resultado = {str(a): resumen_anio(d) for a, d in dfs.items()}
    total = pd.concat(
        [d.assign(folio=d["anio"].astype(str) + "-" + d["folio"].astype(str)) for d in dfs.values()])
    resultado["total"] = resumen_anio(total.drop(columns="comuna").assign(comuna=0))
    for k in ("comunas_criticas_personas", "comunas_criticas_hogares"):
        resultado["total"].pop(k, None)
    dir_salida.mkdir(parents=True, exist_ok=True)
    ruta = dir_salida / "hacinamiento_critico.json"
    ruta.write_text(json.dumps(resultado, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] Guardado: {ruta}")
    return resultado


if __name__ == "__main__":
    main()
