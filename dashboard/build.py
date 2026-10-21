"""Construye el dashboard como un único HTML autocontenido.

Toma la plantilla ``dashboard/src/index.html``, incrusta los estilos, los
scripts y el contrato de datos generado por ``src.exportar_dashboard``, y
escribe ``dashboard/dist/Dashboard_PMHC.html``. El resultado se abre con doble
clic, sin servidor; la app local (Streamlit) embebe este mismo archivo.

Reemplaza a ``actualizar_dashboard.py``: el diseño vive en ``dashboard/src`` y
los datos se regeneran desde el CSV en cada build, sin editar el HTML a mano.

Uso (desde la raíz del repo):
    python -m dashboard.build
    python -m dashboard.build --riesgo otra/ruta.csv --salida reports/informes/Dashboard_PMHC.html
"""

import argparse
import json
from pathlib import Path

from src.config import DIR_DASHBOARD, RUTA_DASHBOARD_HTML, RUTA_GEOMETRIA_COMUNAL, RUTA_RIESGO_COMUNAL
from src.exportar_dashboard import exportar

DIR_FUENTE = DIR_DASHBOARD / "src"

# El orden importa: cada script registra su parte en window.PMHC y app.js arranca al final.
ESTILOS = ["estilos/tokens.css", "estilos/base.css", "estilos/componentes.css"]
SCRIPTS = [
    "js/formato.js",
    "js/datos.js",
    "js/estado.js",
    "js/niveles.js",
    "js/mapa.js",
    "js/paneles.js",
    "js/asistente.js",
    "js/app.js",
]

MARCA_ESTILOS = "/*@@ESTILOS@@*/"
MARCA_DATOS = "/*@@DATOS@@*/"
MARCA_SCRIPTS = "/*@@SCRIPTS@@*/"


def _leer(relativa: str) -> str:
    return (DIR_FUENTE / relativa).read_text(encoding="utf-8")


def _json_para_html(contrato: dict) -> str:
    """Serializa el contrato para un <script type="application/json"> sin poder cerrarlo antes de tiempo."""
    texto = json.dumps(contrato, ensure_ascii=False, separators=(",", ":"))
    return texto.replace("</", "<\\/")


def ensamblar(contrato: dict) -> str:
    """Devuelve el HTML final con estilos, datos y scripts incrustados."""
    plantilla = _leer("index.html")
    for marca in (MARCA_ESTILOS, MARCA_DATOS, MARCA_SCRIPTS):
        if plantilla.count(marca) != 1:
            raise ValueError(f"La plantilla debe contener exactamente un marcador {marca}")

    estilos = "\n".join(f"/* --- {r} --- */\n{_leer(r)}" for r in ESTILOS)
    scripts = "\n".join(f"// --- {r} ---\n{_leer(r)}" for r in SCRIPTS)
    return (plantilla
            .replace(MARCA_ESTILOS, estilos)
            .replace(MARCA_DATOS, _json_para_html(contrato))
            .replace(MARCA_SCRIPTS, scripts))


def construir(
    ruta_riesgo: Path = RUTA_RIESGO_COMUNAL,
    ruta_geometria: Path = RUTA_GEOMETRIA_COMUNAL,
    ruta_salida: Path = RUTA_DASHBOARD_HTML,
) -> Path:
    """Exporta el contrato de datos y escribe el HTML autocontenido."""
    html = ensamblar(exportar(ruta_riesgo, ruta_geometria))
    ruta_salida = Path(ruta_salida)
    ruta_salida.parent.mkdir(parents=True, exist_ok=True)
    ruta_salida.write_text(html, encoding="utf-8")
    print(f"[OK] Dashboard generado: {ruta_salida} ({len(html.encode('utf-8')) / 1024:.0f} KB)")
    return ruta_salida


def main() -> None:
    parser = argparse.ArgumentParser(description="Construye el dashboard PMHC autocontenido.")
    parser.add_argument("--riesgo", type=Path, default=RUTA_RIESGO_COMUNAL)
    parser.add_argument("--geometria", type=Path, default=RUTA_GEOMETRIA_COMUNAL)
    parser.add_argument("--salida", type=Path, default=RUTA_DASHBOARD_HTML)
    args = parser.parse_args()
    construir(args.riesgo, args.geometria, args.salida)


if __name__ == "__main__":
    main()
