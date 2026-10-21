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

  /** Tooltip compartido por el mapa y los gráficos. */
  function crearTooltip(nodo) {
    return {
      mostrar(html, x, y) {
        nodo.innerHTML = html;
        nodo.style.left = x + 'px';
        nodo.style.top = y + 'px';
        nodo.classList.add('visible');
      },
      mover(x, y) { nodo.style.left = x + 'px'; nodo.style.top = y + 'px'; },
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

      path.addEventListener('mouseenter', ev => mostrar(ev.clientX, ev.clientY));
      path.addEventListener('mousemove', ev => tooltip.mover(ev.clientX, ev.clientY));
      path.addEventListener('mouseleave', () => tooltip.ocultar());
      path.addEventListener('focus', () => mostrar(...centro()));
      path.addEventListener('blur', () => tooltip.ocultar());
      path.addEventListener('click', () => alternar(c.cut));
      path.addEventListener('keydown', ev => {
        if (ev.key === 'Enter' || ev.key === ' ') { ev.preventDefault(); alternar(c.cut); }
      });
    });

    const borde = document.createElementNS(SVG_NS, 'path');
    borde.setAttribute('class', 'comuna-borde');
    borde.setAttribute('aria-hidden', 'true');
    svg.appendChild(borde);

    function render({ anio, seleccion }) {
      modelo.comunas.forEach(c => {
        const s = PMHC.datos.valor(c, anio);
        const path = pathPorCut.get(c.cut);
        path.dataset.nivel = nivelActual(s ? s.riesgo : null, anio);
        path.setAttribute('aria-pressed', String(c.cut === seleccion));
        path.setAttribute('aria-label', etiquetaAccesible(c, anio, nivelActual));
      });
      // El borde de la comuna seleccionada va en una capa aparte, encima de todo,
      // para que no lo tapen las vecinas sin alterar el orden de tabulación.
      const sel = seleccion != null ? pathPorCut.get(seleccion) : null;
      borde.setAttribute('d', sel ? sel.getAttribute('d') : '');
      borde.style.display = sel ? '' : 'none';
    }

    return { render };
  }

  PMHC.vistas = PMHC.vistas || {};
  PMHC.vistas.mapa = { crear, crearTooltip };
})(window.PMHC = window.PMHC || {});
