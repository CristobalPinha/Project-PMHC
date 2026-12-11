"""Reglas de arquitectura (docs/ARQUITECTURA.md, sección 7).

Verifican que lo exploratorio (Censo 2024) no llegue al modelo y que el
repositorio no dependa de rutas personales.
"""

import re
from pathlib import Path

from src import features
from src.config import RAIZ

DIR_EXPLORATORIO = RAIZ / "src" / "exploratorio"
EXTENSIONES = {".py", ".js", ".html", ".css"}
IGNORAR_PARTES = {"__pycache__", "dist", "fuentes", "data"}

# "Censo 2024", "censo2024", "CENSO_2024" o "2024 censo". No coincide con
# "CASEN 2017, 2022 y 2024 y Censo 2017" porque exige solo espacios o guion bajo
# entre las dos palabras.
PATRON_CENSO_2024 = re.compile(r"censo[ _]*2024|2024[ _]*censo", re.IGNORECASE)
PATRON_IMPORT_EXPLORATORIO = re.compile(
    r"^\s*(?:from\s+(?:src\.)?exploratorio\b|from\s+src\.exploratorio\b|from\s+src\s+import\s+[^\n]*\bexploratorio\b"
    r"|import\s+(?:src\.)?exploratorio\b)",
    re.MULTILINE,
)


def _archivos_del_modelo(extensiones=EXTENSIONES):
    """Archivos de src/, dashboard/ y main.py, sin src/exploratorio ni artefactos."""
    candidatos = [RAIZ / "main.py"]
    for carpeta in ("src", "dashboard"):
        candidatos += sorted((RAIZ / carpeta).rglob("*"))
    for ruta in candidatos:
        if not ruta.is_file() or ruta.suffix not in extensiones:
            continue
        if DIR_EXPLORATORIO in ruta.parents:
            continue
        if IGNORAR_PARTES & set(ruta.relative_to(RAIZ).parts):
            continue
        yield ruta


def test_patron_censo_2024_no_da_falsos_positivos():
    assert PATRON_CENSO_2024.search("Censo 2024")
    assert PATRON_CENSO_2024.search("procesar_censo2024")
    assert PATRON_CENSO_2024.search("2024 censo")
    assert not PATRON_CENSO_2024.search("CASEN 2017, 2022 y 2024 y Censo 2017")
    assert not PATRON_CENSO_2024.search("CASEN 2024\nCenso 2017")
    assert not PATRON_CENSO_2024.search("casen_2024_processed_rm.csv")


def test_nadie_fuera_de_exploratorio_importa_exploratorio():
    infractores = [
        str(r.relative_to(RAIZ))
        for r in _archivos_del_modelo({".py"})
        if PATRON_IMPORT_EXPLORATORIO.search(r.read_text(encoding="utf-8"))
    ]
    assert not infractores, f"Importan src.exploratorio: {infractores}"


def test_nadie_fuera_de_exploratorio_menciona_el_censo_2024():
    infractores = [
        str(r.relative_to(RAIZ))
        for r in _archivos_del_modelo()
        if PATRON_CENSO_2024.search(r.read_text(encoding="utf-8"))
    ]
    assert not infractores, f"Mencionan el Censo 2024 fuera de src/exploratorio: {infractores}"


def test_fuente_censal_del_modelo_es_censo_2017():
    assert Path(features.RUTA_CENSO2017).name == "censo2017_rm_distribucion_comunal.csv"


def test_no_hay_rutas_personales_pmhc_doc():
    infractores = []
    carpetas = [RAIZ / "src", RAIZ / "dashboard", RAIZ / "tests"]
    for ruta in [RAIZ / "main.py", RAIZ / "README.md", *(f for c in carpetas for f in c.rglob("*"))]:
        if not ruta.is_file() or ruta.suffix not in EXTENSIONES | {".md", ".yml", ".txt"}:
            continue
        if IGNORAR_PARTES & set(ruta.relative_to(RAIZ).parts) or ruta.name == "test_arquitectura.py":
            continue
        if "pmhc_doc" in ruta.read_text(encoding="utf-8", errors="ignore"):
            infractores.append(str(ruta.relative_to(RAIZ)))
    assert not infractores, f"Rutas fuera del repositorio (pmhc_doc): {infractores}"
