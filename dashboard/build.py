"""Construye el tablero como un único HTML autocontenido.

Toma la plantilla ``dashboard/src/index.html``, incrusta los estilos (con las
fuentes IBM Plex como data URI), los scripts y el contrato de datos generado
por ``src.exportar_dashboard``, y escribe ``dashboard/dist/Dashboard_PMHC.html``.
El resultado se abre con doble clic, sin servidor ni internet; la app local
(Streamlit) embebe este mismo archivo.

El asistente (minichat) fue descartado del alcance del proyecto (ver la sección
"Decisión sobre el asistente conversacional" del Avance 1): queda fuera del HTML
y solo se conserva como módulo opcional, que se añade con ``--con-asistente``.

Uso (desde la raíz del repo):
    python -m dashboard.build
    python -m dashboard.build --con-asistente
    python -m dashboard.build --riesgo otra/ruta.csv --salida reports/informes/Dashboard_PMHC.html
"""

import argparse
import base64
import json
import re
from pathlib import Path

from src.config import DIR_DASHBOARD, RUTA_DASHBOARD_HTML, RUTA_GEOMETRIA_COMUNAL, RUTA_RIESGO_COMUNAL
from src.exportar_dashboard import exportar

DIR_FUENTE = DIR_DASHBOARD / "src"

ESTILOS = [
    "estilos/fuentes.css",
    "estilos/tokens.css",
    "estilos/base.css",
    "estilos/componentes.css",
    "estilos/navegacion.css",
    "estilos/modelo.css",
    "estilos/mov-mapa.css",
    "estilos/mov-paneles.css",
    "estilos/mov-graficos.css",
    "estilos/mov-modelo.css",
]
# El orden importa: cada script registra su parte en window.PMHC y app.js arranca al final.
# modelo.js usa utilidades de graficos.js; navegacion.js solo necesita estar antes de app.js.
SCRIPTS = [
    "js/formato.js",
    "js/datos.js",
    "js/estado.js",
    "js/niveles.js",
    "js/preferencias.js",
    "js/movimiento.js",
    "js/mapa.js",
    "js/paneles.js",
    "js/graficos.js",
    "js/modelo.js",
    "js/navegacion.js",
    "js/app.js",
]
SCRIPT_ASISTENTE = "js/asistente.js"
PARCIAL_ASISTENTE = "asistente.html"

MARCA_ESTILOS = "/*@@ESTILOS@@*/"
MARCA_DATOS = "/*@@DATOS@@*/"
MARCA_SCRIPTS = "/*@@SCRIPTS@@*/"
MARCA_ASISTENTE = "<!--@@ASISTENTE@@-->"

PATRON_FUENTE = re.compile(r'url\("(fuentes/[^"]+\.woff2)"\)')


def _leer(relativa: str) -> str:
    return (DIR_FUENTE / relativa).read_text(encoding="utf-8")


def _incrustar_fuentes(css: str) -> str:
    """Reemplaza cada url("fuentes/x.woff2") por un data URI con el archivo en base64."""
    def a_data_uri(m: re.Match) -> str:
        datos = base64.b64encode((DIR_FUENTE / m.group(1)).read_bytes()).decode("ascii")
        return f'url("data:font/woff2;base64,{datos}")'
    return PATRON_FUENTE.sub(a_data_uri, css)


def _json_para_html(contrato: dict) -> str:
    """Serializa el contrato para un <script type="application/json"> sin poder cerrarlo antes de tiempo."""
    texto = json.dumps(contrato, ensure_ascii=False, separators=(",", ":"))
    return texto.replace("</", "<\\/")


def ensamblar(contrato: dict, con_asistente: bool = False) -> str:
    """Devuelve el HTML final con estilos, datos y scripts incrustados."""
    plantilla = _leer("index.html")
    for marca in (MARCA_ESTILOS, MARCA_DATOS, MARCA_SCRIPTS, MARCA_ASISTENTE):
        if plantilla.count(marca) != 1:
            raise ValueError(f"La plantilla debe contener exactamente un marcador {marca}")

    estilos = _incrustar_fuentes("\n".join(f"/* --- {r} --- */\n{_leer(r)}" for r in ESTILOS))
    scripts_usados = SCRIPTS[:-1] + ([SCRIPT_ASISTENTE] if con_asistente else []) + SCRIPTS[-1:]
    scripts = "\n".join(f"// --- {r} ---\n{_leer(r)}" for r in scripts_usados)
    asistente = _leer(PARCIAL_ASISTENTE) if con_asistente else ""

    # El HTML de la plantilla se reemplaza antes que el contenido incrustado, para
    # que un marcador que aparezca dentro de los scripts o los datos no se toque.
    return (plantilla
            .replace(MARCA_ASISTENTE, asistente)
            .replace(MARCA_ESTILOS, estilos)
            .replace(MARCA_SCRIPTS, scripts)
            .replace(MARCA_DATOS, _json_para_html(contrato)))


def construir(
    ruta_riesgo: Path = RUTA_RIESGO_COMUNAL,
    ruta_geometria: Path = RUTA_GEOMETRIA_COMUNAL,
    ruta_salida: Path = RUTA_DASHBOARD_HTML,
    con_asistente: bool = False,
) -> Path:
    """Exporta el contrato de datos y escribe el HTML autocontenido."""
    html = ensamblar(exportar(ruta_riesgo, ruta_geometria), con_asistente=con_asistente)
    ruta_salida = Path(ruta_salida)
    ruta_salida.parent.mkdir(parents=True, exist_ok=True)
    ruta_salida.write_text(html, encoding="utf-8")
    print(f"[OK] Tablero generado: {ruta_salida} ({len(html.encode('utf-8')) / 1024:.0f} KB"
          f"{', con asistente' if con_asistente else ''})")
    return ruta_salida


def main() -> None:
    parser = argparse.ArgumentParser(description="Construye el tablero PMHC autocontenido.")
    parser.add_argument("--riesgo", type=Path, default=RUTA_RIESGO_COMUNAL)
    parser.add_argument("--geometria", type=Path, default=RUTA_GEOMETRIA_COMUNAL)
    parser.add_argument("--salida", type=Path, default=RUTA_DASHBOARD_HTML)
    parser.add_argument("--con-asistente", action="store_true",
                        help="Incluye el módulo opcional del asistente (minichat), descartado del alcance del proyecto.")
    args = parser.parse_args()
    construir(args.riesgo, args.geometria, args.salida, con_asistente=args.con_asistente)


if __name__ == "__main__":
    main()
