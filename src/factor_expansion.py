"""Factor de expansión de CASEN: verificación del cruce y prevalencias ponderadas.

La limpieza (:func:`src.data_cleaning.renombrar_factor_expansion`) deja ``expr``
(factor de expansión regional de la persona) como ``factor_expansion`` en los
CSV procesados, columna NO predictiva. Este módulo comprueba contra los
microdatos crudos que el cruce por folio y persona es completo y compara la
prevalencia sin ponderar (la que usa el modelo y el tablero) con la ponderada.

Cómo usarlo: la prevalencia poblacional de un grupo (comuna, año) es
``(factor_expansion * hh_d_hacina).sum() / factor_expansion.sum()``.

Limitaciones: CASEN solo trae el factor regional (``expr``), no el comunal
(``expc``, que se publica aparte), por lo que las cifras comunales ponderadas
con ``expr`` son aproximadas; y el factor es de persona, así que para hogares
corresponde usar el de un integrante o el factor de hogar.

Uso: python -m src.factor_expansion
"""

import json
from pathlib import Path

import pandas as pd

from src.config import ANIOS_CASEN, CODIGO_REGION_RM, DIR_CASEN_CRUDOS
from src.features import RUTAS_CASEN

DIR_SALIDA_DEFECTO = Path(r"C:\pmhc_doc\fase6")


def verificar_cruce(anio: int) -> dict:
    """Compara el procesado con el crudo: hogares, personas por hogar y suma del factor."""
    crudo = pd.read_csv(DIR_CASEN_CRUDOS / str(anio) / f"casen_{anio}.csv",
                        usecols=["folio", "region", "expr", "hh_d_hacina_2015"], low_memory=False)
    crudo = crudo[(crudo["region"] == CODIGO_REGION_RM) & crudo["hh_d_hacina_2015"].notna()]
    proc = pd.read_csv(RUTAS_CASEN[anio])
    n_crudo = crudo.groupby("folio").size()
    n_proc = proc.groupby("id_hogar").size()
    comunes = n_proc.index.intersection(n_crudo.index)
    return {
        "personas_procesadas": int(len(proc)), "personas_crudo_rm_con_objetivo": int(len(crudo)),
        "hogares_procesados": int(n_proc.size), "hogares_con_cruce": int(len(comunes)),
        "tasa_cruce_hogares": round(len(comunes) / n_proc.size, 6),
        "hogares_con_igual_n_personas": int((n_proc.loc[comunes] == n_crudo.loc[comunes]).sum()),
        "personas_con_factor": int(proc["factor_expansion"].notna().sum()),
        "tasa_cruce_personas": round(float(proc["factor_expansion"].notna().mean()), 6),
        "suma_factor_procesado": float(proc["factor_expansion"].sum()),
        "suma_factor_crudo": float(crudo["expr"].sum()),
        "personas_expandidas_millones": round(float(proc["factor_expansion"].sum()) / 1e6, 3),
    }


def prevalencias(anio: int) -> dict:
    """Prevalencia de hh_d_hacina sin ponderar y ponderada, total y por comuna (resumen)."""
    proc = pd.read_csv(RUTAS_CASEN[anio])
    w, y = proc["factor_expansion"], proc["hh_d_hacina"]
    por_comuna = proc.groupby("comuna").apply(
        lambda g: pd.Series({"sin_ponderar": g["hh_d_hacina"].mean(),
                             "ponderada": (g["hh_d_hacina"] * g["factor_expansion"]).sum() / g["factor_expansion"].sum()}),
        include_groups=False)
    dif = (por_comuna["ponderada"] - por_comuna["sin_ponderar"]).abs()
    return {"sin_ponderar": round(float(y.mean()), 5), "ponderada": round(float((y * w).sum() / w.sum()), 5),
            "comunas_dif_abs_media_pts": round(float(dif.mean() * 100), 3),
            "comunas_dif_abs_max_pts": round(float(dif.max() * 100), 3),
            "corr_comunal": round(float(por_comuna["sin_ponderar"].corr(por_comuna["ponderada"])), 4)}


def main(dir_salida: Path = DIR_SALIDA_DEFECTO) -> dict:
    """Guarda ``factor_expansion.json`` con la tasa de cruce y las prevalencias por año."""
    resultado = {str(a): {"cruce": verificar_cruce(a), "prevalencia": prevalencias(a)} for a in ANIOS_CASEN}
    dir_salida.mkdir(parents=True, exist_ok=True)
    (dir_salida / "factor_expansion.json").write_text(json.dumps(resultado, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(resultado, ensure_ascii=False, indent=1))
    return resultado


if __name__ == "__main__":
    main()
