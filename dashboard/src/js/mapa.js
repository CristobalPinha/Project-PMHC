/**
 * Mapa coroplético en SVG: proyecta los anillos (lon, lat) con corrección por
 * coseno de la latitud media, colorea cada comuna según su nivel y maneja el
 * tooltip, la selección y el teclado (Tab recorre las comunas, Enter o Espacio
 * fija una, Esc la quita). No usa librerías de mapas.
 */
(function (PMHC) {
  'use strict';

  const SVG_NS = 'http://www.w3.org/2000/svg';
  const VB_W = 780, VB_H = 660, PAD = 12;

  function crearProyeccion(comunas) {
    let minLon = Infinity, maxLon = -Infinity, minLat = Infinity, maxLat = -Infinity;
    comunas.forEach(c => c.rings.forEach(ring => ring.forEach(([lon, lat]) => {
      if (lon < minLon) minLon = lon; if (lon > maxLon) maxLon = lon;
      if (lat < minLat) minLat = lat; if (lat > maxLat) maxLat = lat;
    })));
    const cosLat = Math.cos((minLat + maxLat) / 2 * Math.PI / 180);
    const escala = Math.min((VB_W - PAD * 2) / ((maxLon - minLon) * cosLat), (VB_H - PAD * 2) / (maxLat - minLat));
    const offX = (VB_W - (maxLon - minLon) * cosLat * escala) / 2;
    const offY = (VB_H - (maxLat - minLat) * escala) / 2;
    return ([lon, lat]) => [(lon - minLon) * cosLat * escala + offX, (maxLat - lat) * escala + offY];
  }

  function trazo(rings, proyectar) {
    return rings.map(ring =>
      ring.map((pt, i) => (i === 0 ? 'M' : 'L') + proyectar(pt).map(v => v.toFixed(1)).join(',')).join(' ') + ' Z'
    ).join(' ');
  }

  /** :focus-visible con respaldo para navegadores antiguos que no lo reconocen (ahí se asume foco de teclado). */
  function focoVisible(el) {
    try { return el.matches(':focus-visible'); } catch (e) { return true; }
  }

  /** Tooltip compartido por el mapa y los gráficos. La entrada y salida (opacidad y desplazamiento) están en mov-mapa.css. */
  function crearTooltip(nodo) {
    /** Mantiene el tooltip dentro de la ventana: centrado sobre (x, y) salvo en los bordes, con 8 px de margen. */
    function colocar(x, y) {
      const margen = 8;
      nodo.style.left = '0px';   // medir con el ancho natural: un left grande lo encogería (elemento fixed)
      const ancho = nodo.offsetWidth;
      const alto = nodo.offsetHeight;
      const minX = ancho / 2 + margen;
      const maxX = Math.max(minX, document.documentElement.clientWidth - ancho / 2 - margen);
      nodo.style.left = Math.min(Math.max(x, minX), maxX) + 'px';
      nodo.style.top = Math.max(y, alto + 12 + margen) + 'px';
    }
    return {
      mostrar(html, x, y) {
        nodo.innerHTML = html;
        colocar(x, y);
        nodo.classList.add('visible');
      },
      mover(x, y) { colocar(x, y); },
      ocultar() { nodo.classList.remove('visible'); },
    };
  }

  function contenidoTooltip(comuna, anio, anioBase, nivelDe) {
    const f = PMHC.formato;
    const s = PMHC.datos.valor(comuna, anio);
    let html = `<div class="tt-titulo">${f.escapar(comuna.nombre)}</div>`;
    if (!s) return html + `<div class="tt-sec">Sin personas encuestadas en ${anio}</div>`;
    html += `<div>Riesgo predicho ${anio}: <strong>${f.porcentaje(s.riesgo)}</strong> · ${PMHC.niveles.ETIQUETA[nivelDe(s.riesgo, anio)]}</div>` +
      `<div class="tt-sec">Observado ${f.porcentaje(s.observado)} · ${f.entero(s.n)} personas${s.baja_precision ? ' · n bajo' : ''}</div>`;
    const base = PMHC.datos.valor(comuna, anioBase);
    if (base && anio !== anioBase) {
      html += `<div class="tt-sec">${f.puntosConSigno(s.riesgo - base.riesgo)} frente a ${anioBase}</div>`;
    }
    return html;
  }

  function etiquetaAccesible(comuna, anio, nivelDe) {
    const s = PMHC.datos.valor(comuna, anio);
    if (!s) return `${comuna.nombre}: sin dato en ${anio}`;
    return `${comuna.nombre}: riesgo predicho ${PMHC.formato.porcentaje(s.riesgo)}, nivel ${PMHC.niveles.ETIQUETA[nivelDe(s.riesgo, anio)]}`;
  }

  function crear({ host, tooltip, modelo, estado, clasificador }) {
    const proyectar = crearProyeccion(modelo.comunas);
    const anioBase = modelo.anios[0];
    const nivelActual = (valor, anio) => clasificador.nivel(valor, anio, estado.get().escala);

    const svg = document.createElementNS(SVG_NS, 'svg');
    svg.setAttribute('viewBox', `0 0 ${VB_W} ${VB_H}`);
    svg.setAttribute('role', 'group');
    svg.setAttribute('aria-label', 'Mapa de las comunas de la Región Metropolitana coloreadas por nivel de riesgo');
    host.appendChild(svg);

    // Clic en el fondo del mapa: quita la selección.
    svg.addEventListener('click', ev => { if (ev.target === svg) estado.set({ seleccion: null }); });

    const pathPorCut = new Map();
    const alternar = cut => estado.set({ seleccion: estado.get().seleccion === cut ? null : cut });

    // Capa de resalte (cursor y foco de teclado): se dibuja encima de todas las comunas, sin reordenar
    // el SVG ni el orden de tabulación, para que el contorno no lo tapen las vecinas. Aparece y se
    // desvanece por opacidad (ver mov-mapa.css); al pasar de una comuna a otra solo cambia el trazo.
    const resalte = document.createElementNS(SVG_NS, 'path');
    resalte.setAttribute('class', 'comuna-resalte');
    resalte.setAttribute('aria-hidden', 'true');
    const sobre = { hover: null, foco: null };   // el foco de teclado tiene prioridad sobre el cursor

    function actualizarResalte() {
      const p = sobre.foco || sobre.hover;
      if (!p) { resalte.classList.remove('activo'); return; }   // se conserva el trazo mientras se desvanece
      const d = p.getAttribute('d');
      if (resalte.getAttribute('d') !== d) resalte.setAttribute('d', d);
      resalte.setAttribute('data-modo', sobre.foco ? 'foco' : 'hover');
      resalte.classList.add('activo');
    }

    modelo.comunas.forEach(c => {
      const path = document.createElementNS(SVG_NS, 'path');
      path.setAttribute('d', trazo(c.rings, proyectar));
      path.setAttribute('class', 'comuna');
      path.setAttribute('tabindex', '0');
      path.setAttribute('role', 'button');
      svg.appendChild(path);
      pathPorCut.set(c.cut, path);

      const mostrar = (x, y) => tooltip.mostrar(contenidoTooltip(c, estado.get().anio, anioBase, nivelActual), x, y);
      const centro = () => { const r = path.getBoundingClientRect(); return [r.left + r.width / 2, r.top + r.height / 2]; };

      path.addEventListener('mouseenter', ev => {
        sobre.hover = path; actualizarResalte();
        mostrar(ev.clientX, ev.clientY);
      });
      path.addEventListener('mousemove', ev => tooltip.mover(ev.clientX, ev.clientY));
      path.addEventListener('mouseleave', () => {
        if (sobre.hover === path) sobre.hover = null;
        actualizarResalte();
        tooltip.ocultar();
      });
      path.addEventListener('focus', () => {
        // El anillo de foco solo con teclado (igual que :focus-visible); un clic de ratón no lo muestra.
        if (focoVisible(path)) { sobre.foco = path; actualizarResalte(); }
        // Con el cursor encima, el tooltip ya está junto al cursor: no se reubica al centro de la comuna.
        if (sobre.hover !== path) mostrar(...centro());
      });
      path.addEventListener('blur', () => {
        if (sobre.foco === path) { sobre.foco = null; actualizarResalte(); }
        tooltip.ocultar();
      });
      path.addEventListener('click', () => alternar(c.cut));
      path.addEventListener('keydown', ev => {
        if (ev.key === 'Enter' || ev.key === ' ') { ev.preventDefault(); alternar(c.cut); }
      });
    });

    svg.appendChild(resalte);

    const borde = document.createElementNS(SVG_NS, 'path');
    borde.setAttribute('class', 'comuna-borde');
    borde.setAttribute('aria-hidden', 'true');
    svg.appendChild(borde);

    let seleccionMostrada = null;

    function render({ anio, seleccion }) {
      // El color de cada comuna lo anima el CSS (transición de fill al cambiar data-nivel): se reasigna
      // el valor final de inmediato y, si cambia de nuevo a mitad de camino, la transición parte del color actual.
      modelo.comunas.forEach(c => {
        const s = PMHC.datos.valor(c, anio);
        const path = pathPorCut.get(c.cut);
        path.dataset.nivel = nivelActual(s ? s.riesgo : null, anio);
        path.setAttribute('aria-pressed', String(c.cut === seleccion));
        path.setAttribute('aria-label', etiquetaAccesible(c, anio, nivelActual));
      });
      // El borde de la comuna seleccionada va en una capa aparte, encima de todo,
      // para que no lo tapen las vecinas sin alterar el orden de tabulación.
      // Aparece y se desvanece por opacidad; al quitar la selección se conserva el trazo mientras se desvanece.
      if (seleccion !== seleccionMostrada) {
        seleccionMostrada = seleccion;
        const sel = seleccion != null ? pathPorCut.get(seleccion) : null;
        if (sel) {
          borde.setAttribute('d', sel.getAttribute('d'));
          borde.classList.add('activo');
        } else {
          borde.classList.remove('activo');
        }
      }
      // Si el cursor ya no está sobre la comuna resaltada (p. ej. se cambió de pestaña con el cursor encima),
      // se libera el resalte en vez de dejarlo pegado.
      if (sobre.hover && !sobre.hover.matches(':hover')) { sobre.hover = null; actualizarResalte(); }
    }

    // Primer dibujo dentro de crear(): los niveles quedan asignados antes de que otra vista (o el navegador)
    // calcule estilos por primera vez; así el color inicial no se anima (solo se animan los cambios posteriores).
    render(estado.get());

    return { render };
  }

  PMHC.vistas = PMHC.vistas || {};
  PMHC.vistas.mapa = { crear, crearTooltip };
})(window.PMHC = window.PMHC || {});
