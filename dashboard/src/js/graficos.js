/**
 * Gráficos en SVG dibujados al ancho real del contenedor (sin escalar el
 * viewBox), para que el texto respete el control de tamaño de texto. Se
 * redibujan al cambiar el estado, el tamaño del contenedor o las preferencias.
 *
 *  - Evolución regional: predicho y observado por año (dos series, un eje).
 *  - Predicho frente a observado: una comuna por punto, diagonal y = x.
 *
 * Movimiento (ver js/movimiento.js): como cada dibujo reconstruye el SVG, el
 * estado visible anterior se lee del SVG previo (info.anterior) y el nuevo se
 * anima desde ahí con una sola animación por gráfico. Eso la hace interrumpible
 * y evita repetir la entrada cuando el redibujado es de tema, texto o ancho.
 *  - Evolución: las líneas se trazan la primera vez que el gráfico se ve; al
 *    cambiar de año, la marca y el punto activo se desplazan.
 *  - Dispersión: al cambiar de año los puntos se desplazan a su nueva posición.
 */
(function (PMHC) {
  'use strict';

  const f = PMHC.formato;
  const M = PMHC.movimiento;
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

  /**
   * Base común: observa el tamaño del contenedor y redibuja con el último estado.
   * `dibujar(estado, ancho, rem, info)`: `info` es opcional para quien llama y trae
   *  - anterior: el SVG que se acaba de quitar (para leer lo que se veía), o null
   *  - omitido: true si hubo renders que no se dibujaron (contenedor oculto) desde el último dibujo
   */
  function crearGrafico(host, dibujar) {
    let ultimo = null;
    let omitido = false;
    const render = st => {
      if (st) ultimo = st;
      if (!ultimo) return;
      if (host.clientWidth === 0) { omitido = true; return; }
      const info = { anterior: host.firstElementChild, omitido };
      omitido = false;
      host.replaceChildren();
      dibujar(ultimo, host.clientWidth, rem(), info);
    };
    if ('ResizeObserver' in window) {
      let ancho = host.clientWidth;
      new ResizeObserver(() => { if (host.clientWidth !== ancho) { ancho = host.clientWidth; render(); } }).observe(host);
    }
    return { render, redibujar: () => render() };
  }

  // ---- utilidades de movimiento (solo graficos de este archivo) -------------------
  const salida = (M.CURVAS && M.CURVAS.salida) || (t => 1 - Math.pow(1 - t, 3));
  /** Interpolación que termina exactamente en `b` (sin error de coma flotante en el último cuadro). */
  const mez = (a, b, t) => (t >= 1 ? b : M.mezclar(a, b, t));
  const casi = (a, b) => Math.abs(a - b) < 0.01;
  const num = (nodo, attr) => parseFloat(nodo.getAttribute(attr));
  const opacidadDe = nodo => { const v = nodo.getAttribute('opacity'); return v == null ? 1 : parseFloat(v); };
  /** Opacidad por atributo; en 1 se quita el atributo para que el estado final sea el de siempre. */
  function ponerOpacidad(nodo, v) {
    if (v >= 1) nodo.removeAttribute('opacity');
    else nodo.setAttribute('opacity', +Math.max(v, 0).toFixed(3));
  }

  /** true si al menos una quinta parte del nodo está en la ventana (con un pequeño margen inferior). */
  function enPantalla(nodo) {
    const c = nodo.getBoundingClientRect();
    if (c.height === 0) return false;
    const alto = window.innerHeight || document.documentElement.clientHeight;
    return Math.min(c.bottom, alto + 40) - Math.max(c.top, 0) >= c.height * 0.2;
  }

  // ---- evolución regional -------------------------------------------------------
  const DUR_LINEA = 560;      // trazo de las líneas
  const DUR_PUNTOS = 200;     // fundido de puntos y rótulos al terminar el trazo
  const DUR_ENTRADA = DUR_LINEA + DUR_PUNTOS;
  const FRAC_LINEA = DUR_LINEA / DUR_ENTRADA;

  /** Estado de la entrada para el progreso global p (0 a 1); en p = 1 deja el SVG sin atributos de animación. */
  function aplicarEntrada(refs, p) {
    const pl = salida(Math.min(p / FRAC_LINEA, 1));
    const pp = p <= FRAC_LINEA ? 0 : salida((p - FRAC_LINEA) / (1 - FRAC_LINEA));
    refs.lineas.forEach(l => {
      if (pl >= 1) { l.removeAttribute('stroke-dasharray'); l.removeAttribute('stroke-dashoffset'); } else {
        l.setAttribute('stroke-dasharray', '1 2');                       // largo normalizado con pathLength = 1
        l.setAttribute('stroke-dashoffset', +(1.02 * (1 - pl)).toFixed(4));
      }
    });
    refs.fundidos.forEach(n => ponerOpacidad(n, pp));
  }

  /** Año de cada punto de la evolución: la lectura previa trae la marca (x) y el radio de cada año. */
  function leerPrevioEvolucion(svg, ancho, alto) {
    if (!svg || num(svg, 'width') !== ancho || num(svg, 'height') !== alto) return null;
    const marca = svg.querySelector('.marca-anio');
    const radios = {};
    svg.querySelectorAll('circle[data-i]').forEach(c => { radios[c.getAttribute('data-i')] = num(c, 'r'); });
    return { x: marca ? num(marca, 'x1') : null, r: radios };
  }

  function crearEvolucion({ host, modelo, estado, tooltip }) {
    const anios = modelo.anios.filter(a => modelo.regional[a]);
    const claveEntrada = {}, claveMarca = {};
    const entrada = { fase: 'pendiente', p: 0, refs: null };   // pendiente, esperando, curso, hecha
    let marcaAnim = null;
    let circulos = [];          // por año: [círculo predicho, círculo observado]
    let focoAnio = null;        // año con énfasis por el cursor (sobrevive al redibujado)

    const resaltar = idx => {
      if (idx === focoAnio) return;
      if (focoAnio != null && circulos[focoAnio]) circulos[focoAnio].forEach(c => c.classList.remove('resalte'));
      focoAnio = idx;
      if (idx != null && circulos[idx]) circulos[idx].forEach(c => c.classList.add('resalte'));
    };

    /** Entrada de las líneas; sigue sobre los elementos vigentes si el SVG se reconstruye a mitad. */
    const correr = () => {
      entrada.fase = 'curso';
      entrada.p = 0;
      if (!M.reducido()) aplicarEntrada(entrada.refs, 0);
      M.animar({
        clave: claveEntrada, ms: DUR_ENTRADA, curva: 'lineal',
        alCuadro: q => { entrada.p = q; aplicarEntrada(entrada.refs, q); },
        alTerminar: () => { entrada.fase = 'hecha'; },
      });
    };

    /** La entrada se reproduce cuando el gráfico se ve; mientras tanto queda dibujado completo. */
    const esperar = () => {
      entrada.fase = 'esperando';
      if (!('IntersectionObserver' in window)) { correr(); return; }
      const io = new IntersectionObserver(es => {
        if (!es.some(e => e.isIntersecting)) return;
        io.disconnect();
        correr();
      }, { rootMargin: '0px 0px 40px 0px', threshold: 0.2 });
      io.observe(host);
    };

    return crearGrafico(host, ({ anio }, ancho, r, info = {}) => {
      if (marcaAnim) { marcaAnim.cancelar(); marcaAnim = null; }
      const alto = altoGrafico(ancho, r);
      const m = { izq: 3 * r, der: 6.5 * r, arr: 0.75 * r, aba: 1.75 * r };
      const w = ancho - m.izq - m.der, h = alto - m.arr - m.aba;
      const pred = anios.map(a => modelo.regional[a].riesgo);
      const obs = anios.map(a => modelo.regional[a].observado);
      const eje = ejeProporcion(Math.max(...pred, ...obs) * 1.1, 4);
      const x = i => m.izq + (anios.length === 1 ? w / 2 : (i / (anios.length - 1)) * w);
      const y = v => m.arr + h - (v / eje.tope) * h;

      // Marca y radios: se dibujan donde estaban y se animan al año nuevo.
      const previo = info.omitido ? null : leerPrevioEvolucion(info.anterior, ancho, alto);
      const iActual = anios.indexOf(anio);
      const xFin = iActual >= 0 ? x(iActual) : null;
      const rFin = i => (i === iActual ? 5 : 4);
      const rIni = i => (previo && previo.r[i] != null && !casi(previo.r[i], rFin(i)) ? previo.r[i] : rFin(i));
      const xIni = previo && previo.x != null && xFin != null && !casi(previo.x, xFin) ? previo.x : xFin;

      const svg = el('svg', { width: ancho, height: alto, role: 'img',
        'aria-label': 'Evolución regional. ' + anios.map((a, i) => `${a}: predicho ${f.porcentaje(pred[i])}, observado ${f.porcentaje(obs[i])}`).join('; ') });

      eje.marcas.forEach(v => {
        svg.appendChild(el('line', { x1: m.izq, x2: m.izq + w, y1: y(v), y2: y(v), class: v === 0 ? 'base' : 'rejilla' }));
        svg.appendChild(el('text', { x: m.izq - 0.5 * r, y: y(v), dy: '0.32em', 'text-anchor': 'end', class: 'eje-texto' }, f.porcentaje(v, eje.digitos)));
      });
      anios.forEach((a, i) => {
        svg.appendChild(el('text', { x: x(i), y: alto - 0.4 * r, 'text-anchor': 'middle', class: 'eje-texto' }, a));
      });

      let marca = null;
      if (iActual >= 0) {
        marca = el('line', { x1: xIni, x2: xIni, y1: m.arr, y2: m.arr + h, class: 'marca-anio' });
        svg.appendChild(marca);
      }

      const refs = { lineas: [], fundidos: [] };
      circulos = anios.map(() => []);
      [[pred, 'serie-1', 'Predicho'], [obs, 'serie-2', 'Observado']].forEach(([vals, clase]) => {
        const linea = el('path', { d: vals.map((v, i) => `${i ? 'L' : 'M'}${x(i).toFixed(1)},${y(v).toFixed(1)}`).join(' '), class: `linea ${clase}`, pathLength: 1 });
        svg.appendChild(linea);
        refs.lineas.push(linea);
        vals.forEach((v, i) => {
          const punto = el('circle', { cx: x(i), cy: y(v), r: rIni(i), class: `punto ${clase} pt-ev${i === focoAnio ? ' resalte' : ''}`, 'data-i': i });
          svg.appendChild(punto);
          circulos[i].push(punto);
          refs.fundidos.push(punto);
        });
      });

      // Rótulos directos al final de cada serie, separados si quedan muy juntos.
      const ult = anios.length - 1;
      let yp = y(pred[ult]), yo = y(obs[ult]);
      const sep = 1.1 * r;
      if (Math.abs(yp - yo) < sep) { const medio = (yp + yo) / 2, s = yp <= yo ? -1 : 1; yp = medio + s * sep / 2; yo = medio - s * sep / 2; }
      [[yp, `Predicho ${f.porcentaje(pred[ult])}`], [yo, `Observado ${f.porcentaje(obs[ult])}`]].forEach(([yy, texto]) => {
        const rotulo = el('text', { x: x(ult) + 0.6 * r, y: yy, dy: '0.32em', class: 'rotulo' }, texto);
        svg.appendChild(rotulo);
        refs.fundidos.push(rotulo);
      });

      // Zonas por año: tooltip al pasar y cambio de año al hacer clic.
      anios.forEach((a, i) => {
        const izq = i === 0 ? m.izq - 0.5 * r : (x(i - 1) + x(i)) / 2;
        const der = i === ult ? m.izq + w + 0.5 * r : (x(i) + x(i + 1)) / 2;
        const zona = el('rect', { x: izq, y: m.arr, width: der - izq, height: h, class: 'zona' });
        const html = `<div class="tt-titulo">${a}</div><div>Predicho <strong>${f.porcentaje(pred[i])}</strong></div><div>Observado <strong>${f.porcentaje(obs[i])}</strong></div><div class="tt-sec">Clic para ver ${a}</div>`;
        zona.addEventListener('mouseenter', ev => { resaltar(i); tooltip.mostrar(html, ev.clientX, ev.clientY); });
        zona.addEventListener('mousemove', ev => tooltip.mover(ev.clientX, ev.clientY));
        zona.addEventListener('mouseleave', () => { resaltar(null); tooltip.ocultar(); });
        zona.addEventListener('click', () => estado.set({ anio: a }));
        svg.appendChild(zona);
      });

      host.appendChild(svg);

      // Marca y punto del año activo: 200 ms desde donde estaban.
      if (xIni !== xFin || anios.some((_, i) => rIni(i) !== rFin(i))) {
        marcaAnim = M.animar({
          clave: claveMarca, ms: 200, curva: 'salida',
          alCuadro: t => {
            if (marca) { const xm = mez(xIni, xFin, t); marca.setAttribute('x1', xm); marca.setAttribute('x2', xm); }
            circulos.forEach((par, i) => par.forEach(c => c.setAttribute('r', mez(rIni(i), rFin(i), t))));
          },
          alTerminar: () => { marcaAnim = null; },
        });
      }

      // Entrada de las líneas: solo la primera vez que el gráfico se ve.
      entrada.refs = refs;
      if (entrada.fase === 'curso') aplicarEntrada(refs, entrada.p);
      else if (entrada.fase === 'pendiente') {
        if (enPantalla(host)) correr();
        else esperar();
      }
    });
  }

  // ---- predicho frente a observado ----------------------------------------------
  /** Lo que se veía en la dispersión (por comuna): puntos, rótulos y anillos, con posición y opacidad. */
  function leerPrevioDispersion(svg, ancho, alto) {
    if (!svg || num(svg, 'width') !== ancho || num(svg, 'height') !== alto) return null;
    const previo = { pts: new Map(), etq: new Map(), anillos: new Map() };
    svg.querySelectorAll('[data-cut]').forEach(n => {
      const cut = n.getAttribute('data-cut'), k = n.getAttribute('data-k');
      if (k === 'p') previo.pts.set(cut, { x: num(n, 'cx'), y: num(n, 'cy'), op: opacidadDe(n), hueco: n.classList.contains('punto-hueco') });
      else if (k === 'e') previo.etq.set(cut, { x: num(n, 'x'), y: num(n, 'y'), op: opacidadDe(n), ancla: n.getAttribute('text-anchor'), texto: n.textContent });
      else if (k === 'a') previo.anillos.set(cut, { x: num(n, 'cx'), y: num(n, 'cy'), op: opacidadDe(n) });
    });
    return previo.pts.size ? previo : null;
  }

  function crearDispersion({ host, subtitulo, modelo, estado, tooltip }) {
    const clave = {};
    let animacion = null;
    let puntos = [];
    let focoCut = null;         // comuna con énfasis por el cursor (sobrevive al redibujado)

    const clasePunto = (hueco, cut) =>
      (hueco ? 'punto-hueco serie-1' : 'punto serie-1') + ' p-disp' + (String(cut) === focoCut ? ' resalte' : '');

    const enfocar = p => {
      const cut = p ? String(p.c.cut) : null;
      if (cut === focoCut) return;
      const anterior = focoCut != null ? puntos.find(q => String(q.c.cut) === focoCut) : null;
      if (anterior) anterior.el.classList.remove('resalte');
      focoCut = cut;
      if (p) p.el.classList.add('resalte');
    };

    return crearGrafico(host, ({ anio, seleccion }, ancho, r, info = {}) => {
      if (animacion) { animacion.cancelar(); animacion = null; }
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

      // Cambios respecto de lo que se veía: cada elemento nace en su estado anterior y se anima al nuevo.
      const previo = info.omitido ? null : leerPrevioDispersion(info.anterior, ancho, alto);
      let anima = false, hayMovimiento = false;

      puntos = datos.map(d => ({ ...d, px: x(d.s.observado), py: y(d.s.riesgo) }));
      const filas = new Map();
      puntos.forEach(p => {
        const cut = String(p.c.cut), hueco = !!p.s.baja_precision;
        const de = previo && previo.pts.get(cut);
        let x0 = p.px, y0 = p.py, op0 = 1, hueco0 = hueco;
        if (de) {
          if (!casi(de.x, p.px) || !casi(de.y, p.py)) { x0 = de.x; y0 = de.y; hayMovimiento = true; }
          op0 = de.op; hueco0 = de.hueco;
        } else if (previo) op0 = 0;     // comuna que no estaba el año anterior: aparece con un fundido
        if (op0 < 1 || hueco0 !== hueco || hayMovimiento) anima = true;
        filas.set(cut, { p, cut, hueco, hueco0, x0, y0, op0, el: null });
        p.vx = x0; p.vy = y0;           // posición visible, para ubicar el punto más cercano al cursor
      });

      // Comunas que ya no están: se desvanecen donde estaban.
      const salientes = [];
      if (previo) previo.pts.forEach((de, cut) => {
        if (filas.has(cut)) return;
        anima = true;
        const nodo = el('circle', { cx: de.x, cy: de.y, r: 4.5, class: clasePunto(de.hueco, cut), 'data-k': 'p', 'data-cut': cut });
        ponerOpacidad(nodo, de.op);
        svg.appendChild(nodo);
        salientes.push({ el: nodo, op0: de.op });
      });

      filas.forEach(fl => {
        fl.el = el('circle', { cx: fl.x0, cy: fl.y0, r: 4.5, class: clasePunto(fl.hueco0, fl.cut), 'data-k': 'p', 'data-cut': fl.cut });
        if (fl.op0 < 1) ponerOpacidad(fl.el, fl.op0);
        fl.p.el = fl.el;
        svg.appendChild(fl.el);
      });

      // Rótulos selectivos: la comuna de mayor riesgo y la seleccionada.
      const mayor = puntos.reduce((a, b) => (b.s.riesgo > a.s.riesgo ? b : a), puntos[0]);
      const sel = puntos.find(p => p.c.cut === seleccion);
      const etiquetas = [mayor, sel].filter((p, i, arr) => p && arr.indexOf(p) === i).map(p => {
        const cut = String(p.c.cut), fila = filas.get(cut);
        const izquierda = p.px > m.izq + w * 0.7;
        const dx = (izquierda ? -0.7 : 0.7) * r;
        const de = previo && previo.etq.get(cut);
        const op0 = de ? de.op : (previo ? 0 : 1);
        if (op0 < 1) anima = true;
        const nodo = el('text', { x: fila.x0 + dx, y: fila.y0, dy: '0.32em', 'text-anchor': izquierda ? 'end' : 'start', class: 'rotulo', 'data-k': 'e', 'data-cut': cut }, p.c.nombre);
        if (op0 < 1) ponerOpacidad(nodo, op0);
        svg.appendChild(nodo);
        return { el: nodo, fila, dx, op0 };
      });
      // Rótulos que se quitan: siguen a su punto mientras se desvanecen.
      const etiquetasSal = [];
      if (previo) previo.etq.forEach((de, cut) => {
        if (etiquetas.some(l => String(l.fila.p.c.cut) === cut)) return;
        anima = true;
        const nodo = el('text', { x: de.x, y: de.y, dy: '0.32em', 'text-anchor': de.ancla || 'start', class: 'rotulo', 'data-k': 'e', 'data-cut': cut }, de.texto);
        ponerOpacidad(nodo, de.op);
        svg.appendChild(nodo);
        const dpt = previo.pts.get(cut);
        etiquetasSal.push({ el: nodo, fila: filas.get(cut), dx: dpt ? de.x - dpt.x : 0, dy: dpt ? de.y - dpt.y : 0, x: de.x, y: de.y, op0: de.op });
      });

      // Anillo de la comuna seleccionada: fundido de entrada; el anterior se desvanece.
      let anillo = null;
      if (sel) {
        const cut = String(sel.c.cut), fila = filas.get(cut);
        const de = previo && previo.anillos.get(cut);
        const op0 = de ? de.op : (previo ? 0 : 1);
        if (op0 < 1) anima = true;
        const nodo = el('circle', { cx: fila.x0, cy: fila.y0, r: 8, class: 'punto-sel', 'data-k': 'a', 'data-cut': cut });
        if (op0 < 1) ponerOpacidad(nodo, op0);
        svg.appendChild(nodo);
        anillo = { el: nodo, fila, op0 };
      }
      const anillosSal = [];
      if (previo) previo.anillos.forEach((de, cut) => {
        if (sel && String(sel.c.cut) === cut) return;
        anima = true;
        const nodo = el('circle', { cx: de.x, cy: de.y, r: 8, class: 'punto-sel', 'data-k': 'a', 'data-cut': cut });
        ponerOpacidad(nodo, de.op);
        svg.appendChild(nodo);
        const dpt = previo.pts.get(cut);
        anillosSal.push({ el: nodo, fila: filas.get(cut), dx: dpt ? de.x - dpt.x : 0, dy: dpt ? de.y - dpt.y : 0, x: de.x, y: de.y, op0: de.op });
      });

      // Capa de interacción: punto más cercano dentro de un radio generoso.
      const capa = el('rect', { x: m.izq, y: m.arr, width: w, height: h, class: 'zona' });
      const cercano = ev => {
        const caja = svg.getBoundingClientRect();
        const mx = ev.clientX - caja.left, my = ev.clientY - caja.top;
        let mejor = null, dMin = 1.25 * r;
        puntos.forEach(p => { const d = Math.hypot(p.vx - mx, p.vy - my); if (d < dMin) { dMin = d; mejor = p; } });
        return mejor;
      };
      capa.addEventListener('mousemove', ev => {
        const p = cercano(ev);
        capa.style.cursor = p ? 'pointer' : 'default';
        enfocar(p);
        if (!p) { tooltip.ocultar(); return; }
        tooltip.mostrar(`<div class="tt-titulo">${f.escapar(p.c.nombre)}</div><div>Predicho <strong>${f.porcentaje(p.s.riesgo)}</strong> · observado <strong>${f.porcentaje(p.s.observado)}</strong></div><div class="tt-sec">${f.entero(p.s.n)} personas${p.s.baja_precision ? ' · n bajo' : ''}</div>`, ev.clientX, ev.clientY);
      });
      capa.addEventListener('mouseleave', () => { enfocar(null); tooltip.ocultar(); });
      capa.addEventListener('click', ev => {
        const p = cercano(ev);
        if (p) estado.set({ seleccion: estado.get().seleccion === p.c.cut ? null : p.c.cut });
      });
      svg.appendChild(capa);

      host.appendChild(svg);
      if (!anima) return;

      // Estilo (relleno o hueco) por transición CSS: se cambia la clase ya dibujado el estado anterior.
      void svg.getBoundingClientRect();
      filas.forEach(fl => { if (fl.hueco0 !== fl.hueco) fl.el.setAttribute('class', clasePunto(fl.hueco, fl.cut)); });

      // Una sola animación coordinada: posiciones, fundidos de rótulos y anillos.
      const sigue = (it, t) => {
        if (it.fila) { it.el.setAttribute(it.el.localName === 'text' ? 'x' : 'cx', it.fila.p.vx + it.dx); it.el.setAttribute(it.el.localName === 'text' ? 'y' : 'cy', it.fila.p.vy + it.dy); }
        ponerOpacidad(it.el, mez(it.op0, 0, t));
      };
      animacion = M.animar({
        clave, ms: hayMovimiento ? 300 : 200, curva: 'suave',
        alCuadro: t => {
          filas.forEach(fl => {
            const px = mez(fl.x0, fl.p.px, t), py = mez(fl.y0, fl.p.py, t);
            fl.p.vx = px; fl.p.vy = py;
            fl.el.setAttribute('cx', px); fl.el.setAttribute('cy', py);
            ponerOpacidad(fl.el, mez(fl.op0, 1, t));
          });
          salientes.forEach(s => ponerOpacidad(s.el, mez(s.op0, 0, t)));
          etiquetas.forEach(l => {
            l.el.setAttribute('x', l.fila.p.vx + l.dx); l.el.setAttribute('y', l.fila.p.vy);
            ponerOpacidad(l.el, mez(l.op0, 1, t));
          });
          etiquetasSal.forEach(l => sigue(l, t));
          if (anillo) {
            anillo.el.setAttribute('cx', anillo.fila.p.vx); anillo.el.setAttribute('cy', anillo.fila.p.vy);
            ponerOpacidad(anillo.el, mez(anillo.op0, 1, t));
          }
          anillosSal.forEach(a => sigue(a, t));
        },
        alTerminar: () => {
          [...salientes, ...etiquetasSal, ...anillosSal].forEach(s => s.el.remove());
          animacion = null;
        },
      });
    });
  }

  PMHC.vistas = PMHC.vistas || {};
  Object.assign(PMHC.vistas, { crearEvolucion, crearDispersion });
  // Utilidades compartidas con otras vistas (p. ej. modelo.js).
  PMHC.graficos = { el, ejeProporcion, crearGrafico, rem, altoGrafico };
})(window.PMHC = window.PMHC || {});
