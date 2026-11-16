"""Generación de gráficos de resultados: métricas, ROC, matrices de confusión y SHAP."""

import os
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import RocCurveDisplay

NOMBRES_ES: Dict[str, str] = {
    "ten_viv": "Tenencia de vivienda",
    "allega_int": "Allegados internos",
    "allega_ext": "Allegados externos",
    "ytotcorh": "Ingreso hogar corregido",
    "quintil_ingreso": "Quintil de ingreso del hogar (por año)",
    "r1a": "Nacionalidad",
    # esc y edad son de cada persona (CASEN tiene una fila por persona), no del jefe de hogar.
    "esc": "Años de escolaridad (persona)",
    "edad": "Edad (persona)",
    "esc_no_aplica": "Escolaridad no aplica (menor de 15)",
    "v1": "Tipo de vivienda",
    "v2": "Materialidad muros",
}


def _nombre_es(col: str) -> str:
    """Traduce un nombre de columna al español; las columnas del Censo mantienen su nombre original."""
    return NOMBRES_ES.get(col, col)


def _graficar_comparativa_metricas(resultados: Dict, output_dir: str) -> None:
    metricas = ["auc_roc", "f1", "precision", "recall"]
    etiquetas = ["AUC-ROC", "F1-Score", "Precisión", "Recall"]

    modelos = list(resultados.keys())
    x = np.arange(len(metricas))
    ancho = 0.8 / len(modelos)

    fig, ax = plt.subplots(figsize=(8, 5))
    for i, modelo in enumerate(modelos):
        valores = [resultados[modelo][m] for m in metricas]
        ax.bar(x + i * ancho, valores, ancho, label=modelo)

    ax.set_xticks(x + ancho * (len(modelos) - 1) / 2)
    ax.set_xticklabels(etiquetas)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Valor")
    ax.set_title("Comparativa de métricas: Random Forest vs Regresión Logística")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "comparativa_metricas.png"), dpi=150)
    plt.close(fig)


def _graficar_curvas_roc(resultados: Dict, output_dir: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 6))
    for nombre, metricas in resultados.items():
        RocCurveDisplay.from_predictions(metricas["y_true"], metricas["y_proba"], name=nombre, ax=ax)

    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Azar")
    ax.set_title("Curvas ROC")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "curvas_roc.png"), dpi=150)
    plt.close(fig)


def _graficar_matrices_confusion(resultados: Dict, output_dir: str) -> None:
    for nombre, metricas in resultados.items():
        cm = metricas["confusion_matrix"]
        cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

        fig, ax = plt.subplots(figsize=(5, 4))
        im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(
                    j, i, f"{cm[i, j]}\n({cm_norm[i, j] * 100:.1f}%)",
                    ha="center", va="center",
                    color="white" if cm_norm[i, j] > 0.5 else "black",
                )

        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["No hacinado", "Hacinado"])
        ax.set_yticklabels(["No hacinado", "Hacinado"])
        ax.set_xlabel("Predicción")
        ax.set_ylabel("Real")
        ax.set_title(f"Matriz de confusión — {nombre}")
        fig.colorbar(im, ax=ax)
        fig.tight_layout()
        fig.savefig(os.path.join(output_dir, f"matriz_confusion_{nombre}.png"), dpi=150)
        plt.close(fig)


def _graficar_shap_summary(shap_values: np.ndarray, X_muestra: pd.DataFrame, output_dir: str) -> None:
    X_es = X_muestra.rename(columns=_nombre_es)
    fig = plt.figure(figsize=(8, 6))
    shap.summary_plot(shap_values, X_es, show=False)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "shap_summary.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def _graficar_shap_importancia(
    shap_values: np.ndarray, feature_names: List[str], output_dir: str
) -> None:
    importancia = np.abs(shap_values).mean(axis=0)
    nombres_es = [_nombre_es(f) for f in feature_names]

    orden = np.argsort(importancia)
    fig, ax = plt.subplots(figsize=(8, max(4, len(orden) * 0.35)))
    ax.barh(np.array(nombres_es)[orden], importancia[orden], color="#4C72B0")
    ax.set_xlabel("Importancia media |SHAP value|")
    ax.set_title("Importancia global de features (SHAP)")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "shap_importancia_global.png"), dpi=150)
    plt.close(fig)


def generar_graficos(
    resultados: Dict,
    shap_values: np.ndarray,
    X_muestra: pd.DataFrame,
    feature_names: List[str],
    output_dir: str = "reports/figures",
) -> None:
    """Genera y guarda los gráficos de resultados en ``output_dir``.

    ``resultados`` debe ser el dict retornado por ``evaluar_modelos`` (incluye
    ``y_true``/``y_proba`` por modelo, usados para las curvas ROC).
    """
    try:
        os.makedirs(output_dir, exist_ok=True)

        _graficar_comparativa_metricas(resultados, output_dir)
        _graficar_curvas_roc(resultados, output_dir)
        _graficar_matrices_confusion(resultados, output_dir)
        _graficar_shap_summary(shap_values, X_muestra, output_dir)
        _graficar_shap_importancia(shap_values, feature_names, output_dir)

        print(f"[OK] Gráficos guardados en: {output_dir}")

    except Exception as error:
        print(f"[ERROR] Falló la generación de gráficos: {error}")
        raise
