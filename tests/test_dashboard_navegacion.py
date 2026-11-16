"""Pruebas de la navegación por pestañas y del panel "Modelo y explicación".

Revisan el HTML ensamblado por ``dashboard.build`` con datos sintéticos (sin
navegador): estructura ARIA de las pestañas, contenedores que dibuja
``modelo.js``, textos visibles y orden de los scripts y estilos.
"""

import re
from html.parser import HTMLParser

import pandas as pd
import pytest

from dashboard.build import ESTILOS, SCRIPTS, ensamblar
from src.exportar_dashboard import construir_contrato

ANILLO = [[-70.6, -33.4], [-70.5, -33.4], [-70.5, -33.5], [-70.6, -33.4]]

IDS_MODELO = [
    "modelo-resumen", "modelo-desempeno", "modelo-validacion", "modelo-roc", "modelo-umbral",
    "modelo-shap", "modelo-dependencia", "modelo-descriptivo", "modelo-correlacion", "modelo-variables",
]
VACIOS = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr"}


class Nodo:
    def __init__(self, tag, attrs, padre):
        self.tag, self.attrs, self.padre, self.hijos, self.texto = tag, dict(attrs), padre, [], []

    def ancestros(self):
        n = self.padre
        while n is not None:
            yield n
            n = n.padre

    def dentro_de(self, id_):
        return any(a.attrs.get("id") == id_ for a in self.ancestros())


class Arbol(HTMLParser):
    """Árbol mínimo del documento y texto visible (fuera de <script>, <style> y comentarios)."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.raiz = Nodo("#doc", [], None)
        self.actual = self.raiz
        self.nodos = []
        self.texto_visible = []

    def handle_starttag(self, tag, attrs):
        nodo = Nodo(tag, attrs, self.actual)
        self.actual.hijos.append(nodo)
        self.nodos.append(nodo)
        if tag not in VACIOS:
            self.actual = nodo

    def handle_startendtag(self, tag, attrs):
        nodo = Nodo(tag, attrs, self.actual)
        self.actual.hijos.append(nodo)
        self.nodos.append(nodo)

    def handle_endtag(self, tag):
        n = self.actual
        while n is not None and n.tag != tag:
            n = n.padre
        if n is not None and n.padre is not None:
            self.actual = n.padre

    def handle_data(self, data):
        self.actual.texto.append(data)
        if self.actual.tag not in ("script", "style") and data.strip():
            self.texto_visible.append(data.strip())

    def por_id(self, id_):
        return next((n for n in self.nodos if n.attrs.get("id") == id_), None)


def _contrato():
    agg = pd.DataFrame([(13101, 2017, 300, 0.1, 0.1), (13101, 2024, 200, 0.12, 0.11)],
                       columns=["comuna", "anio", "n_personas", "tasa_observada", "riesgo_predicho"])
    return construir_contrato(agg, [{"cut": 13101, "nombre": "Santiago", "rings": [ANILLO]}])


@pytest.fixture(scope="module", params=[False, True], ids=["sin_asistente", "con_asistente"])
def html(request):
    return ensamblar(_contrato(), con_asistente=request.param)


@pytest.fixture(scope="module")
def arbol(html):
    a = Arbol()
    a.feed(html)
    return a


# --- pestañas -----------------------------------------------------------------

def test_tablist_con_dos_pestanas(arbol):
    listas = [n for n in arbol.nodos if n.attrs.get("role") == "tablist"]
    assert len(listas) == 1
    assert listas[0].attrs.get("aria-label")
    tabs = [n for n in arbol.nodos if n.attrs.get("role") == "tab"]
    assert len(tabs) == 2
    assert all(listas[0] in t.ancestros() for t in tabs)
    assert [t.attrs.get("data-pestana") for t in tabs] == ["mapa", "modelo"]
    assert ["".join(t.texto).strip() for t in tabs] == ["Mapa comunal", "Modelo y explicación"]
    assert all(t.tag == "button" and t.attrs.get("type") == "button" for t in tabs)


def test_cada_pestana_controla_un_tabpanel(arbol):
    tabs = [n for n in arbol.nodos if n.attrs.get("role") == "tab"]
    for t in tabs:
        panel = arbol.por_id(t.attrs["aria-controls"])
        assert panel is not None, t.attrs["aria-controls"]
        assert panel.attrs.get("role") == "tabpanel"
        assert panel.attrs.get("aria-labelledby") == t.attrs["id"]
    assert len([n for n in arbol.nodos if n.attrs.get("role") == "tabpanel"]) == 2


def test_estado_inicial_solo_el_mapa_activo(arbol):
    tabs = {t.attrs["data-pestana"]: t for t in arbol.nodos if t.attrs.get("role") == "tab"}
    assert tabs["mapa"].attrs["aria-selected"] == "true" and tabs["mapa"].attrs["tabindex"] == "0"
    assert tabs["modelo"].attrs["aria-selected"] == "false" and tabs["modelo"].attrs["tabindex"] == "-1"
    assert "hidden" not in arbol.por_id("panel-mapa").attrs
    assert "hidden" in arbol.por_id("panel-modelo").attrs


def test_hashes_de_pestanas_no_chocan_con_ids(arbol):
    # #mapa y #modelo los resuelve navegacion.js; si existiera un elemento con ese id,
    # el navegador además se desplazaría hasta él al abrir el enlace.
    assert arbol.por_id("mapa") is None
    assert arbol.por_id("modelo") is None


def test_ids_unicos(arbol):
    ids = [n.attrs["id"] for n in arbol.nodos if "id" in n.attrs]
    repetidos = {i for i in ids if ids.count(i) > 1}
    assert not repetidos


# --- contenido de los paneles -----------------------------------------------------

def test_contenedores_del_modelo_dentro_de_su_panel(arbol):
    for id_ in IDS_MODELO:
        nodo = arbol.por_id(id_)
        assert nodo is not None, id_
        assert nodo.dentro_de("panel-modelo"), id_
    assert arbol.por_id("modelo-sin-datos").dentro_de("panel-modelo")


def test_contenido_del_mapa_dentro_de_su_panel(arbol):
    for id_ in ("ctl-anio", "ctl-escala", "indicadores", "mapa-lienzo", "detalle", "ranking",
                "grafico-evolucion", "grafico-dispersion", "notas"):
        assert arbol.por_id(id_).dentro_de("panel-mapa"), id_
    asistente = arbol.por_id("asistente")
    if asistente is not None:
        assert asistente.dentro_de("panel-mapa")


def test_bloques_del_modelo_tienen_titulo_y_explicacion(arbol):
    for id_ in IDS_MODELO:
        if id_ == "modelo-resumen":
            continue
        bloque = next(a for a in arbol.por_id(id_).ancestros() if a.tag == "section")
        etiqueta = arbol.por_id(bloque.attrs["aria-labelledby"])
        assert etiqueta is not None and etiqueta.tag in ("h2", "h3"), id_
        explica = next(h for h in bloque.hijos if "explica" in h.attrs.get("class", ""))
        textos = [" ".join(" ".join(s.texto) for s in p.hijos) for p in explica.hijos]
        assert any("Qué muestra" in t for t in textos) and any("Cómo leerlo" in t for t in textos), id_


def test_jerarquia_de_titulos_del_modelo(arbol):
    # Un h1 en la cabecera; en el panel del modelo, secciones h2 y bloques h3 (sin saltos).
    assert len([n for n in arbol.nodos if n.tag == "h1"]) == 1
    niveles = [int(n.tag[1]) for n in arbol.nodos if n.tag in ("h2", "h3", "h4") and n.dentro_de("panel-modelo")]
    assert niveles[0] == 2
    assert all(b - a <= 1 for a, b in zip(niveles, niveles[1:]))


def test_textos_visibles_sin_raya_larga(arbol):
    assert not [t for t in arbol.texto_visible if "—" in t]


def test_panel_modelo_sin_cifras_de_resultados(arbol):
    # Las cifras de resultados las dibuja modelo.js; en el texto fijo solo se aceptan
    # definiciones (0,5 es el azar, 2,5 personas por dormitorio) y los años de CASEN.
    panel = arbol.por_id("panel-modelo")
    texto = []

    def juntar(n):
        texto.extend(n.texto)
        for h in n.hijos:
            juntar(h)
    juntar(panel)
    cifras = set(re.findall(r"\d+(?:,\d+)?%?", " ".join(texto)))
    # "5" viene de la definición de la variable objetivo ("hacinamiento crítico oficial (5 o más)").
    assert cifras <= {"0,5", "1", "2,5", "5", "2017", "2022", "2024"}, cifras


# --- nombre de la variable objetivo -------------------------------------------------
# La variable objetivo es "hacinamiento" (2,5 o más personas por dormitorio). "Hacinamiento
# crítico" es la categoría oficial de 5 o más, que el tablero no mide: solo puede nombrarse en
# la aclaración de la definición. El cuarto nivel del mapa se rotula "Muy alto".

ACLARACION = "No equivale al umbral oficial de 5 o más personas por dormitorio."
DEFINICION = ("Hacinamiento: hogares con 2,5 o más personas por dormitorio de uso exclusivo, según el indicador de "
              "carencia de hacinamiento de la pobreza multidimensional de CASEN. " + ACLARACION)
ATRIBUTOS_DE_TEXTO = ("aria-label", "title", "alt", "placeholder", "content", "data-q")


def _texto_de(nodo):
    partes = []

    def juntar(n):
        partes.extend(n.texto)
        for h in n.hijos:
            juntar(h)
    juntar(nodo)
    return " ".join(" ".join(partes).split())


def test_titulo_del_tablero(arbol):
    assert _texto_de(next(n for n in arbol.nodos if n.tag == "h1")) == "Riesgo de hacinamiento por comuna"
    assert "Riesgo de hacinamiento por comuna" in _texto_de(next(n for n in arbol.nodos if n.tag == "title"))


def test_definicion_de_la_variable_en_ambas_pestanas(arbol):
    definiciones = [n for n in arbol.nodos if n.attrs.get("class") == "definicion"]
    assert len(definiciones) == 2
    for d in definiciones:
        # El término va en <strong> y el resto es texto del párrafo (el árbol no guarda el orden entre ambos).
        assert [(h.tag, _texto_de(h)) for h in d.hijos] == [("strong", "Hacinamiento:")]
        assert "Hacinamiento: " + " ".join("".join(d.texto).split()) == DEFINICION
    assert definiciones[0].dentro_de("notas") and definiciones[0].dentro_de("panel-mapa")
    assert definiciones[1].dentro_de("panel-modelo")


def test_textos_sin_hacinamiento_critico(arbol):
    visibles = " ".join(arbol.texto_visible)
    assert visibles.count(ACLARACION) == 2
    textos = [visibles.replace(ACLARACION, "")]
    textos += [n.attrs[a] or "" for n in arbol.nodos for a in ATRIBUTOS_DE_TEXTO if a in n.attrs]
    con_critico = [t for t in textos if re.search(r"cr[ií]tic", t, re.IGNORECASE)]
    assert not con_critico, con_critico


def test_textos_generados_por_js_sin_critico(html):
    # Lo que escriben los scripts (leyenda, tooltip, tabla, detalle, anuncios) no pasa por el árbol:
    # se revisa el código incrustado. La clave interna "critico" (sin tilde) sí se conserva.
    scripts = html[html.index("// --- js/formato.js ---"):]
    assert not re.search(r"cr[ií]tic[oa]s?\b", scripts.replace("critico", ""), re.IGNORECASE)
    assert re.search(r"critico:\s*'Muy alto'", scripts)


def test_textos_visibles_sin_dashboard(arbol):
    textos = arbol.texto_visible + [n.attrs[a] or "" for n in arbol.nodos for a in ATRIBUTOS_DE_TEXTO if a in n.attrs]
    # Se aceptan los nombres de archivo y de módulo (src/exportar_dashboard.py, dashboard.build).
    restantes = [t for t in textos if re.search(r"dashboard", re.sub(r"[\w/.]*dashboard[./_]\w+", "", t), re.IGNORECASE)]
    assert not restantes, restantes


# --- scripts y estilos ------------------------------------------------------------

def test_orden_de_scripts(html):
    pos = {s: html.index(f"// --- {s} ---") for s in SCRIPTS}
    assert pos["js/graficos.js"] < pos["js/modelo.js"]
    assert pos["js/navegacion.js"] < pos["js/app.js"]
    marcas = [i for i in range(len(html)) if html.startswith("// --- js/", i)]
    assert max(marcas) == pos["js/app.js"], "app.js debe ser el último script"


def test_estilos_nuevos_incluidos(html):
    assert "estilos/navegacion.css" in ESTILOS and "estilos/modelo.css" in ESTILOS
    for e in ESTILOS:
        assert f"/* --- {e} --- */" in html
    assert "PMHC.navegacion" in html and "PMHC.vistas.modelo" in html


def test_seccion_modelo_del_contrato_llega_al_html():
    contrato = _contrato()
    contrato["modelo"] = {"generado": "2026-10-22T00:00:00", "avisos": ["</script> de prueba"]}
    html = ensamblar(contrato)
    assert '"modelo":{"generado":"2026-10-22T00:00:00"' in html
    assert "<\\/script> de prueba" in html
