/**
 * Mapa coroplético en SVG: proyecta los anillos (lon, lat) con corrección por
 * coseno de la latitud media, colorea cada comuna según su nivel y maneja el
 * tooltip y la selección. No usa librerías de mapas.
 */
(function (PMHC) {
  'use strict';

  const SVG_NS = 'http://www.w3.org/2000/svg';
  const VB_W = 780, VB_H = 660, PAD = 22;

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

  function crearTooltip(nodo) {
    return {
      mostrar(html) { nodo.innerHTML = html; nodo.classList.add('show'); },
      mover(ev) { nodo.style.left = ev.clientX + 'px'; nodo.style.top = ev.clientY + 'px'; },
      ocultar() { nodo.classList.remove('show'); },
    };
  }

  function contenidoTooltip(comuna, anio, anioBase) {
    const f = PMHC.formato;
    const s = PMHC.datos.valor(comuna, anio);
    let html = `<div class="t-name">${f.escapar(comuna.nombre)}</div>`;
    if (!s) return html + `<div>Sin personas encuestadas en ${anio}</div>`;
    html += `<div>Riesgo predicho ${anio}: <strong>${f.porcentaje(s.riesgo)}</strong></div>` +
      `<div class="t-delta">Observado CASEN: ${f.porcentaje(s.observado)} · ${f.entero(s.n)} personas` +
      `${s.baja_precision ? ' · n bajo' : ''}</div>`;
    const base = PMHC.datos.valor(comuna, anioBase);
    if (base && anio !== anioBase) {
      const delta = s.riesgo - base.riesgo;
      html += `<div class="t-delta">${f.flecha(delta)} ${f.puntos(delta)} vs. ${anioBase}</div>`;
    }
    return html;
  }

  function crear({ host, nodoTooltip, modelo, estado, nivel }) {
    const proyectar = crearProyeccion(modelo.comunas);
    const tooltip = crearTooltip(nodoTooltip);
    const anioBase = modelo.anios[0];

    const svg = document.createElementNS(SVG_NS, 'svg');
    svg.setAttribute('viewBox', `0 0 ${VB_W} ${VB_H}`);
    svg.setAttribute('role', 'img');
    svg.setAttribute('aria-label', 'Mapa de riesgo de hacinamiento crítico por comuna, Región Metropolitana');
    host.appendChild(svg);

    // Clic en el fondo del mapa: quita la selección.
    svg.addEventListener('click', () => { estado.set({ seleccion: null }); tooltip.ocultar(); });

    const pathPorCut = new Map();
    modelo.comunas.forEach(c => {
      const path = document.createElementNS(SVG_NS, 'path');
      path.setAttribute('d', trazo(c.rings, proyectar));
      path.setAttribute('class', 'comuna-path');
      svg.appendChild(path);
      pathPorCut.set(c.cut, path);

      path.addEventListener('mouseenter', () => tooltip.mostrar(contenidoTooltip(c, estado.get().anio, anioBase)));
      path.addEventListener('mousemove', ev => tooltip.mover(ev));
      path.addEventListener('mouseleave', () => { if (estado.get().seleccion !== c.cut) tooltip.ocultar(); });
      path.addEventListener('click', ev => {
        ev.stopPropagation();
        const nueva = estado.get().seleccion === c.cut ? null : c.cut;
        estado.set({ seleccion: nueva });
        if (nueva) { tooltip.mostrar(contenidoTooltip(c, estado.get().anio, anioBase)); tooltip.mover(ev); }
        else tooltip.ocultar();
      });
    });

    function render({ anio, seleccion }) {
      modelo.comunas.forEach(c => {
        const s = PMHC.datos.valor(c, anio);
        const path = pathPorCut.get(c.cut);
        path.dataset.nivel = nivel(s ? s.riesgo : null, anio);
        path.classList.toggle('pinned', c.cut === seleccion);
      });
      if (seleccion == null) tooltip.ocultar();
    }

    return { render, ocultarTooltip: tooltip.ocultar };
  }

  PMHC.vistas = PMHC.vistas || {};
  PMHC.vistas.mapa = { crear };
})(window.PMHC = window.PMHC || {});
