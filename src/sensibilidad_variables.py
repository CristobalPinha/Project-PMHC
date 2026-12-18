"""Sensibilidad a las variables de CASEN que no entraron al modelo.

El modelo usa diez variables de CASEN. Otras seis están en las tres rondas, no participan en el
cálculo de la variable objetivo y no se incluyeron: sexo, estado civil (``ecivil``), parentesco con
el jefe de hogar (``pco1``), zona urbana o rural (``area``), pertenencia a un pueblo indígena
(``r3``) y condición de actividad (``activ``). Este módulo mide qué pasa si se agregan, con el
mismo diseño del modelo final: validación cruzada de 5 particiones agrupada por hogar, las mismas
particiones, la semilla 42 y los hiperparámetros del Random Forest final.

Variantes: el modelo final (68 variables), el modelo con las seis variables y el modelo con cada
una por separado, para el Random Forest y para la Regresión Logística con indicadoras. Como control,
el Random Forest con las seis variables recibe además las nominales sin orden como indicadoras. Para el Random Forest se informan AUC-ROC, precisión promedio, ajuste comunal y
la diferencia de AUC-ROC global frente al modelo final (bootstrap pareado por hogar). La Regresión
Logística con variables indicadoras se evalúa sin y con las seis variables.

Las variables se leen de los microdatos crudos (``data/raw/CASEN``) con los mismos filtros de la
limpieza (objetivo con dato y Región Metropolitana), que conservan el orden de las filas; el
módulo verifica fila a fila que el folio y la edad coincidan con los datos procesados.

Homologación: ``r3`` cambia de códigos entre rondas («no pertenece» es 10 en 2017, 11 en 2022 y
12 en 2024), por lo que se usa como indicador de pertenencia a un pueblo indígena; el código 99
(sin dato) se trata como no perteneciente. ``ecivil`` y ``activ`` no se preguntan a los menores:
el vacío se codifica como 0 («no aplica»).

Segunda parte (``--parte vivienda``): nueve preguntas del módulo de vivienda que tienen el mismo
enunciado y los mismos códigos en las tres rondas (verificado contra los libros de códigos de 2017 y
2024 y las distribuciones de 2022): estado de muros, piso y techo (``v3``, ``v5``, ``v7``), material
del piso y del techo (``v4``, ``v6``), metros cuadrados por tramo (``v12``), distribución del agua
(``v22``), energía eléctrica (``v24``) y número de baños (``v27b``). Se agregan juntas y por grupo
(materialidad, servicios y tamaño). Los códigos sin dato (9 o 99 en 2017, -88 en 2022 y 2024) se
reemplazan por la moda de la ronda.

Es una verificación posterior: no cambia el modelo final.

Uso: python -m src.sensibilidad_variables [--parte todo|vivienda] [--salida reports/fase6/sensibilidad_variables.json] [--n-jobs 6]
"""

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.analisis_complementarios import NOMINALES, construir_pipeline_lr_indicadoras
from src.config import DIR_CASEN_CRUDOS, DIR_FASE6
from src.corrida_unificada import (
    ANIOS,
    N_BOOT,
    Datos,
    a_json,
    candidatas_tuning,
    cargar_datos,
    fabrica_rf,
    oof,
    resumen_modelo,
)
from src.evaluacion_robusta import bootstrap_por_hogar
from src.features import RUTAS_CASEN
from src.models import LR_C

RUTA_JSON = DIR_FASE6 / "sensibilidad_variables.json"
EXCLUIDAS = ["sexo", "ecivil", "pco1", "area", "r3", "activ"]
NOMBRES = {"sexo": "Sexo", "ecivil": "Estado civil", "pco1": "Parentesco con el jefe de hogar",
           "area": "Zona urbana o rural", "r3": "Pueblo indígena", "activ": "Condición de actividad"}
# Nominales sin orden: entran como indicadoras en la Regresión Logística.
NOMINALES_EXTRA = ["ecivil", "pco1", "activ"]
NO_PERTENECE_R3 = {2017: 10, 2022: 11, 2024: 12}
CODIGO_REGION_RM = 13

VIVIENDA = ["v3", "v4", "v5", "v6", "v7", "v12", "v22", "v24", "v27b"]
GRUPOS_VIVIENDA = {"materialidad": ["v3", "v4", "v5", "v6", "v7"], "servicios": ["v22", "v24"], "tamano": ["v12", "v27b"]}
NOMBRES_VIVIENDA = {"v3": "Estado de los muros", "v4": "Material del piso", "v5": "Estado del piso",
                    "v6": "Material del techo", "v7": "Estado del techo", "v12": "Metros cuadrados (tramo)",
                    "v22": "Distribución del agua", "v24": "Energía eléctrica", "v27b": "Número de baños"}
# Categorías sin orden: entran como indicadoras en la Regresión Logística.
NOMINALES_VIVIENDA = ["v4", "v6", "v24"]
SIN_DATO = {2017: [9, 99], 2022: [-88, -99], 2024: [-88, -99]}


def homologar(df: pd.DataFrame, anio: int) -> pd.DataFrame:
    """Lleva las seis variables a una codificación común entre rondas."""
    out = pd.DataFrame(index=df.index)
    out["sexo"] = df["sexo"].astype(int)
    out["area"] = df["area"].astype(int)
    out["pco1"] = df["pco1"].astype(int)
    out["ecivil"] = df["ecivil"].fillna(0).astype(int)
    out["activ"] = df["activ"].fillna(0).astype(int)
    out["r3"] = (~df["r3"].isin([NO_PERTENECE_R3[anio], 99]) & df["r3"].notna()).astype(int)
    return out


def homologar_vivienda(df: pd.DataFrame, anio: int) -> pd.DataFrame:
    """Reemplaza los códigos sin dato de las preguntas de vivienda por la moda de la ronda."""
    out = pd.DataFrame(index=df.index)
    for v in VIVIENDA:
        col = df[v].where(~df[v].isin(SIN_DATO[anio]))
        out[v] = col.fillna(col.mode().iloc[0]).astype(int)
    return out


def leer_excluidas(anios=ANIOS, columnas=EXCLUIDAS, homologador=homologar) -> pd.DataFrame:
    """Variables excluidas de cada ronda, en el mismo orden de filas que los datos procesados."""
    partes = []
    for anio in anios:
        pid = "o" if anio == 2017 else "id_persona"
        crudo = pd.read_csv(DIR_CASEN_CRUDOS / str(anio) / f"casen_{anio}.csv",
                            usecols=["folio", pid, "region", "edad", "hh_d_hacina_2015", *columnas], low_memory=False)
        crudo = crudo[crudo["hh_d_hacina_2015"].notna() & (crudo["region"] == CODIGO_REGION_RM)].reset_index(drop=True)
        proc = pd.read_csv(RUTAS_CASEN[anio], usecols=["id_hogar", "edad"])
        if len(crudo) != len(proc) or not (crudo["folio"].astype(str).values == proc["id_hogar"].astype(str).values).all() \
                or not (crudo["edad"].values == proc["edad"].values).all():
            raise ValueError(f"CASEN {anio}: las filas crudas no coinciden con las procesadas")
        h = homologador(crudo, anio)
        folio = pd.to_numeric(crudo["folio"]).astype("int64").astype(str)   # 2017 trae el folio como decimal
        h.insert(0, "grupo", f"{anio}-" + folio)
        partes.append(h)
    return pd.concat(partes, ignore_index=True)


def agregar_a_datos(datos: Datos, extra: pd.DataFrame, columnas=EXCLUIDAS) -> Datos:
    """Devuelve una copia de ``datos`` con las columnas excluidas agregadas (verifica el orden por hogar)."""
    if not (datos.grupos.astype(str).values == extra["grupo"].values).all():
        raise ValueError("El orden de las filas de la matriz de modelado no coincide con el de CASEN")
    X = pd.concat([datos.X, extra[list(columnas)].set_index(datos.X.index)], axis=1)
    return Datos(X, datos.y, datos.meta, datos.grupos, datos.fold, datos.folds)


def fabrica_lr_ind(nominales: List[str]):
    return lambda: construir_pipeline_lr_indicadoras(LR_C, nominales)


def fabrica_rf_indicadoras(base: Dict, balanceo: str, n_jobs: int, nominales: List[str]):
    """El Random Forest final precedido de indicadoras para ``nominales`` (las demás columnas pasan igual)."""
    crear_rf = fabrica_rf(base, balanceo, n_jobs)
    def crear():
        ind = ColumnTransformer([("nominales", OneHotEncoder(handle_unknown="ignore", sparse_output=False), list(nominales))],
                                remainder="passthrough", verbose_feature_names_out=False)
        return Pipeline([("indicadoras", ind), ("rf", crear_rf())])
    return crear


def evaluar(datos: Datos, extra: pd.DataFrame, base: Dict, balanceo: str, n_jobs: int, n_rep: int) -> Dict:
    ampliado = agregar_a_datos(datos, extra)
    base_cols = list(datos.X.columns)
    variantes = {"final": base_cols, "todas": base_cols + EXCLUIDAS,
                 **{f"mas_{v}": base_cols + [v] for v in EXCLUIDAS}}
    rf, probas = {}, {}
    for nombre, cols in variantes.items():
        t0 = time.time()
        res = oof(fabrica_rf(base, balanceo, n_jobs), ampliado, columnas=cols, nombre=f"rf_{nombre}")
        probas[nombre] = res["proba"]
        rf[nombre] = {"n_variables": len(cols), **resumen_modelo(res, ampliado), "segundos": time.time() - t0}
        c = rf[nombre]["comunal"]
        print(f"[OK] RF {nombre}: AUC {rf[nombre]['auc_global']:.4f} | error comunal "
              + " / ".join(f"{c[a]['error_medio_pts']:.2f}" for a in ANIOS), flush=True)
    # Control: las mismas seis variables, con las nominales sin orden como indicadoras, como las recibe la RL.
    t0 = time.time()
    res = oof(fabrica_rf_indicadoras(base, balanceo, n_jobs, NOMINALES_EXTRA), ampliado, columnas=variantes["todas"],
              nombre="rf_todas_indicadoras")
    probas["todas_indicadoras"] = res["proba"]
    rf["todas_indicadoras"] = {"n_variables": len(variantes["todas"]), **resumen_modelo(res, ampliado), "segundos": time.time() - t0}
    print(f"[OK] RF todas_indicadoras: AUC {rf['todas_indicadoras']['auc_global']:.4f}", flush=True)
    boot = bootstrap_por_hogar(datos.y.to_numpy(), probas, datos.grupos, n_rep=n_rep,
                               pares=[(n, "final") for n in probas if n != "final"], metricas=("auc",))
    lr, probas_lr = {}, {}
    variantes_lr = [("final", base_cols, list(NOMINALES)), ("todas", base_cols + EXCLUIDAS, list(NOMINALES) + NOMINALES_EXTRA)]
    variantes_lr += [(f"mas_{v}", base_cols + [v], list(NOMINALES) + ([v] if v in NOMINALES_EXTRA else [])) for v in EXCLUIDAS]
    for nombre, cols, nom in variantes_lr:
        res = oof(fabrica_lr_ind(nom), ampliado, columnas=cols, nombre=f"rl_{nombre}")
        probas_lr[nombre] = res["proba"]
        lr[nombre] = resumen_modelo(res, ampliado)
        print(f"[OK] RL indicadoras {nombre}: AUC {lr[nombre]['auc_global']:.4f}", flush=True)
    boot_lr = bootstrap_por_hogar(datos.y.to_numpy(), probas_lr, datos.grupos, n_rep=n_rep,
                                  pares=[(n, "final") for n in probas_lr if n != "final"], metricas=("auc",))
    distribucion = {v: {str(k): int(n) for k, n in extra[v].value_counts().sort_index().items()} for v in EXCLUIDAS}
    return {"random_forest": rf, "bootstrap_rf": boot, "regresion_logistica_indicadoras": lr,
            "bootstrap_rl": boot_lr, "distribucion": distribucion}


def evaluar_vivienda(datos: Datos, extra: pd.DataFrame, base: Dict, balanceo: str, n_jobs: int, n_rep: int) -> Dict:
    """Random Forest y Regresión Logística con indicadoras, con las nueve preguntas de vivienda juntas y por grupo."""
    ampliado = agregar_a_datos(datos, extra, VIVIENDA)
    base_cols = list(datos.X.columns)
    variantes = {"final": [], "vivienda": VIVIENDA, **{f"mas_{g}": cols for g, cols in GRUPOS_VIVIENDA.items()}}
    rf, lr, probas, probas_lr = {}, {}, {}, {}
    for nombre, extra_cols in variantes.items():
        cols = base_cols + extra_cols
        t0 = time.time()
        res = oof(fabrica_rf(base, balanceo, n_jobs), ampliado, columnas=cols, nombre=f"rf_viv_{nombre}")
        probas[nombre] = res["proba"]
        rf[nombre] = {"n_variables": len(cols), **resumen_modelo(res, ampliado), "segundos": time.time() - t0}
        nominales = list(NOMINALES) + [v for v in extra_cols if v in NOMINALES_VIVIENDA]
        res = oof(fabrica_lr_ind(nominales), ampliado, columnas=cols, nombre=f"rl_viv_{nombre}")
        probas_lr[nombre] = res["proba"]
        lr[nombre] = resumen_modelo(res, ampliado)
        print(f"[OK] vivienda {nombre}: RF {rf[nombre]['auc_global']:.4f} | RL {lr[nombre]['auc_global']:.4f}", flush=True)
    pares = [(n, "final") for n in variantes if n != "final"]
    return {"variables": VIVIENDA, "grupos": GRUPOS_VIVIENDA, "nombres": NOMBRES_VIVIENDA,
            "random_forest": rf, "regresion_logistica_indicadoras": lr,
            "bootstrap_rf": bootstrap_por_hogar(datos.y.to_numpy(), probas, datos.grupos, n_rep=n_rep, pares=pares, metricas=("auc",)),
            "bootstrap_rl": bootstrap_por_hogar(datos.y.to_numpy(), probas_lr, datos.grupos, n_rep=n_rep, pares=pares, metricas=("auc",)),
            "distribucion": {v: {str(k): int(n) for k, n in extra[v].value_counts().sort_index().items()} for v in VIVIENDA}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--salida", type=Path, default=RUTA_JSON)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--n-boot", type=int, default=N_BOOT)
    parser.add_argument("--parte", choices=["todo", "vivienda"], default="todo",
                        help="vivienda: solo la segunda parte, agregada a la salida existente")
    args = parser.parse_args()
    t0 = time.time()
    tuning = candidatas_tuning()
    if not tuning:
        raise SystemExit("Falta reports/tuning_resultados.json: corre antes python -m src.tuning")
    base, balanceo = dict(tuning["rf"]["hiperparametros"]), tuning["rf"]["balanceo"]
    datos = cargar_datos()
    if args.parte == "vivienda":
        salida = json.loads(args.salida.read_text(encoding="utf-8"))
    else:
        salida = {"excluidas": EXCLUIDAS, "nombres": NOMBRES, "hiperparametros_rf": base, "balanceo": balanceo,
                  **evaluar(datos, leer_excluidas(), base, balanceo, args.n_jobs, args.n_boot)}
    viv = leer_excluidas(columnas=VIVIENDA, homologador=homologar_vivienda)
    salida["vivienda"] = evaluar_vivienda(datos, viv, base, balanceo, args.n_jobs, args.n_boot)
    salida["segundos"] = time.time() - t0
    args.salida.parent.mkdir(parents=True, exist_ok=True)
    args.salida.write_text(json.dumps(a_json(salida), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] {args.salida} ({salida['segundos']:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
