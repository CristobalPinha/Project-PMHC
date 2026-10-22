/**
 * Gráficos en SVG dibujados al ancho real del contenedor (sin escalar el
 * viewBox), para que el texto respete el control de tamaño de texto. Se
 * redibujan al cambiar el estado, el tamaño del contenedor o las preferencias.
 *
 *  - Evolución regional: predicho y observado por año (dos series, un eje).
 *  - Predicho frente a observado: una comuna por punto, diagonal y = x.
 */
(function (PMHC) {
  'use strict';

  const f = PMHC.formato;
  const SVG_NS = 'http://www.w3.org/2000/svg';

  /** Alto común de los dos gráficos, para que sus tarjetas queden parejas. */
  function altoGrafico(ancho, r) {
    return Math.round(Math.min(Math.max(ancho * 0.7, 14 * r), 22 * r));
  }

  function rem() {
    return parseFloat(getComputedStyle(document.documentElement).fontSize) || 16;
  }

  /** Máximo "redondo" y paso de las marcas del eje, para proporciones. */
  function ejeProporcion(maximo, maxMarcas = 5) {
    const pasos = [0.01, 0.02, 0.025, 0.05, 0.1, 0.2, 0.25];
    const paso = pasos.find(p => maximo / p <= maxMarcas) || 0.25;
    const tope = Math.max(paso, Math.ceil(maximo / paso) * paso);
    const marcas = [];
    for (let v = 0; v <= tope + 1e-9; v += paso) marcas.push(+v.toFixed(4));
    return { tope, marcas, digitos: paso < 0.01 ? 1 : 0 };
  }

  function el(nombre, attrs = {}, texto) {
    const nodo = document.createElementNS(SVG_NS, nombre);
    Object.entries(attrs).forEach(([k, v]) => nodo.setAttribute(k, v));
    if (texto != null) nodo.textContent = texto;
    return nodo;
  }

  /** Base común: observa el tamaño del contenedor y redibuja con el último estado. */
  function crearGrafico(host, dibujar) {
    let ultimo = null;
    const render = st => {
      if (st) ultimo = st;
      if (!ultimo || host.clientWidth === 0) return;
      host.replaceChildren();
      dibujar(ultimo, host.clientWidth, rem());
    };
    if ('ResizeObserver' in window) {
      let ancho = host.clientWidth;
      new ResizeObserver(() => { if (host.clientWidth !== ancho) { ancho = host.clientWidth; render(); } }).observe(host);
    }
    return { render, redibujar: () => render() };
  }

  // ---- evolución regional -------------------------------------------------------
  function crearEvolucion({ host, modelo, estado, tooltip }) {
    const anios = modelo.anios.filter(a => modelo.regional[a]);

    return crearGrafico(host, ({ anio }, ancho, r) => {
      const alto = altoGrafico(ancho, r);
      const m = { izq: 3 * r, der: 6.5 * r, arr: 0.75 * r, aba: 1.75 * r };
      const w = ancho - m.izq - m.der, h = alto - m.arr - m.aba;
      const pred = anios.map(a => modelo.regional[a].riesgo);
      const obs = anios.map(a => modelo.regional[a].observado);
      const eje = ejeProporcion(Math.max(...pred, ...obs) * 1.1, 4);
      const x = i => m.izq + (anios.length === 1 ? w / 2 : (i / (anios.length - 1)) * w);
      const y = v => m.arr + h - (v / eje.tope) * h;

      const svg = el('svg', { width: ancho, height: alto, role: 'img',
        'aria-label': 'Evolución regional. ' + anios.map((a, i) => `${a}: predicho ${f.porcentaje(pred[i])}, observado ${f.porcentaje(obs[i])}`).join('; ') });

      eje.marcas.forEach(v => {
        svg.appendChild(el('line', { x1: m.izq, x2: m.izq + w, y1: y(v), y2: y(v), class: v === 0 ? 'base' : 'rejilla' }));
        svg.appendChild(el('text', { x: m.izq - 0.5 * r, y: y(v), dy: '0.32em', 'text-anchor': 'end', class: 'eje-texto' }, f.porcentaje(v, eje.digitos)));
      });
      anios.forEach((a, i) => {
        svg.appendChild(el('text', { x: x(i), y: alto - 0.4 * r, 'text-anchor': 'middle', class: 'eje-texto' }, a));
      });

      const iActual = anios.indexOf(anio);
      if (iActual >= 0) svg.appendChild(el('line', { x1: x(iActual), x2: x(iActual), y1: m.arr, y2: m.arr + h, class: 'marca-anio' }));

      [[pred, 'serie-1', 'Predicho'], [obs, 'serie-2', 'Observado']].forEach(([vals, clase]) => {
        svg.appendChild(el('path', { d: vals.map((v, i) => `${i ? 'L' : 'M'}${x(i).toFixed(1)},${y(v).toFixed(1)}`).join(' '), class: `linea ${clase}` }));
        vals.forEach((v, i) => svg.appendChild(el('circle', { cx: x(i), cy: y(v), r: i === iActual ? 5 : 4, class: `punto ${clase}` })));
      });

      // Rótulos directos al final de cada serie, separados si quedan muy juntos.
      const ult = anios.length - 1;
      let yp = y(pred[ult]), yo = y(obs[ult]);
      const sep = 1.1 * r;
      if (Math.abs(yp - yo) < sep) { const medio = (yp + yo) / 2, s = yp <= yo ? -1 : 1; yp = medio + s * sep / 2; yo = medio - s * sep / 2; }
      svg.appendChild(el('text', { x: x(ult) + 0.6 * r, y: yp, dy: '0.32em', class: 'rotulo' }, `Predicho ${f.porcentaje(pred[ult])}`));
      svg.appendChild(el('text', { x: x(ult) + 0.6 * r, y: yo, dy: '0.32em', class: 'rotulo' }, `Observado ${f.porcentaje(obs[ult])}`));

      // Zonas por año: tooltip al pasar y cambio de año al hacer clic.
      anios.forEach((a, i) => {
        const izq = i === 0 ? m.izq - 0.5 * r : (x(i - 1) + x(i)) / 2;
        const der = i === ult ? m.izq + w + 0.5 * r : (x(i) + x(i + 1)) / 2;
        const zona = el('rect', { x: izq, y: m.arr, width: der - izq, height: h, class: 'zona' });
        const html = `<div class="tt-titulo">${a}</div><div>Predicho <strong>${f.porcentaje(pred[i])}</strong></div><div>Observado <strong>${f.porcentaje(obs[i])}</strong></div><div class="tt-sec">Clic para ver ${a}</div>`;
        zona.addEventListener('mouseenter', ev => tooltip.mostrar(html, ev.clientX, ev.clientY));
        zona.addEventListener('mousemove', ev => tooltip.mover(ev.clientX, ev.clientY));
        zona.addEventListener('mouseleave', () => tooltip.ocultar());
        zona.addEventListener('click', () => estado.set({ anio: a }));
        svg.appendChild(zona);
      });

      host.appendChild(svg);
    });
  }

  // ---- predicho frente a observado ----------------------------------------------
  function crearDispersion({ host, subtitulo, modelo, estado, tooltip }) {
    let puntos = [];

    return crearGrafico(host, ({ anio, seleccion }, ancho, r) => {
      const alto = altoGrafico(ancho, r);
      const m = { izq: 3 * r, der: 1 * r, arr: 1.5 * r, aba: 2.75 * r };
      const w = ancho - m.izq - m.der, h = alto - m.arr - m.aba;
      const datos = modelo.comunas.map(c => ({ c, s: PMHC.datos.valor(c, anio) })).filter(d => d.s);
      const maxTodos = Math.max(...modelo.anios.flatMap(a => modelo.comunas.map(c => PMHC.datos.valor(c, a)).filter(Boolean).flatMap(s => [s.riesgo, s.observado])));
      const eje = ejeProporcion(maxTodos * 1.02, 5);   // escala común a todos los años
      const x = v => m.izq + (v / eje.tope) * w;
      const y = v => m.arr + h - (v / eje.tope) * h;

      subtitulo.textContent = `${anio} · cada punto es una comuna; sobre la diagonal, el modelo predice más de lo observado`;
      const svg = el('svg', { width: ancho, height: alto, role: 'img',
        'aria-label': `Riesgo predicho frente a tasa observada por comuna en ${anio}. Los valores están en la tabla de comunas.` });

      eje.marcas.forEach(v => {
        svg.appendChild(el('line', { x1: m.izq, x2: m.izq + w, y1: y(v), y2: y(v), class: v === 0 ? 'base' : 'rejilla' }));
        svg.appendChild(el('text', { x: m.izq - 0.5 * r, y: y(v), dy: '0.32em', 'text-anchor': 'end', class: 'eje-texto' }, f.porcentaje(v, eje.digitos)));
        if (v > 0) svg.appendChild(el('text', { x: x(v), y: m.arr + h + 1.25 * r, 'text-anchor': 'middle', class: 'eje-texto' }, f.porcentaje(v, eje.digitos)));
      });
      svg.appendChild(el('line', { x1: x(0), y1: y(0), x2: x(eje.tope), y2: y(eje.tope), class: 'diagonal' }));
      svg.appendChild(el('text', { x: m.izq + w, y: alto - 0.3 * r, 'text-anchor': 'end', class: 'eje-texto' }, 'Tasa observada →'));
      svg.appendChild(el('text', { x: m.izq, y: m.arr - 0.6 * r, class: 'eje-texto' }, '↑ Riesgo predicho'));

      puntos = datos.map(d => ({ ...d, px: x(d.s.observado), py: y(d.s.riesgo) }));
      puntos.forEach(p => {
        svg.appendChild(el('circle', { cx: p.px, cy: p.py, r: 4.5, class: p.s.baja_precision ? 'punto-hueco serie-1' : 'punto serie-1' }));
      });

      // Rótulos selectivos: la comuna de mayor riesgo y la seleccionada.
      const mayor = puntos.reduce((a, b) => (b.s.riesgo > a.s.riesgo ? b : a), puntos[0]);
      const sel = puntos.find(p => p.c.cut === seleccion);
      [mayor, sel].filter((p, i, arr) => p && arr.indexOf(p) === i).forEach(p => {
        const izquierda = p.px > m.izq + w * 0.7;
        svg.appendChild(el('text', { x: p.px + (izquierda ? -0.7 : 0.7) * r, y: p.py, dy: '0.32em', 'text-anchor': izquierda ? 'end' : 'start', class: 'rotulo' }, p.c.nombre));
      });
      if (sel) svg.appendChild(el('circle', { cx: sel.px, cy: sel.py, r: 8, class: 'punto-sel' }));

      // Capa de interacción: punto más cercano dentro de un radio generoso.
      const capa = el('rect', { x: m.izq, y: m.arr, width: w, height: h, class: 'zona' });
      const cercano = ev => {
        const caja = svg.getBoundingClientRect();
        const mx = ev.clientX - caja.left, my = ev.clientY - caja.top;
        let mejor = null, dMin = 1.25 * r;
        puntos.forEach(p => { const d = Math.hypot(p.px - mx, p.py - my); if (d < dMin) { dMin = d; mejor = p; } });
        return mejor;
      };
      capa.addEventListener('mousemove', ev => {
        const p = cercano(ev);
        capa.style.cursor = p ? 'pointer' : 'default';
        if (!p) { tooltip.ocultar(); return; }
        tooltip.mostrar(`<div class="tt-titulo">${f.escapar(p.c.nombre)}</div><div>Predicho <strong>${f.porcentaje(p.s.riesgo)}</strong> · observado <strong>${f.porcentaje(p.s.observado)}</strong></div><div class="tt-sec">${f.entero(p.s.n)} personas${p.s.baja_precision ? ' · n bajo' : ''}</div>`, ev.clientX, ev.clientY);
      });
      capa.addEventListener('mouseleave', () => tooltip.ocultar());
      capa.addEventListener('click', ev => {
        const p = cercano(ev);
        if (p) estado.set({ seleccion: estado.get().seleccion === p.c.cut ? null : p.c.cut });
      });
      svg.appendChild(capa);

      host.appendChild(svg);
    });
  }

  PMHC.vistas = PMHC.vistas || {};
  Object.assign(PMHC.vistas, { crearEvolucion, crearDispersion });
  // Utilidades compartidas con otras vistas (p. ej. modelo.js).
  PMHC.graficos = { el, ejeProporcion, crearGrafico, rem, altoGrafico };
})(window.PMHC = window.PMHC || {});
