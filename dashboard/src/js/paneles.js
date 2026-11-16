/**
 * Paneles del tablero: filtros (año y escala), indicadores regionales,
 * leyenda del mapa, detalle de la comuna seleccionada y tabla de comunas.
 * Cada fábrica devuelve { render(estado) } y no modifica el estado salvo por
 * acciones del usuario (estado.set).
 */
(function (PMHC) {
  'use strict';

  const f = PMHC.formato;
  const valor = (c, anio) => PMHC.datos.valor(c, anio);

  /** Comunas con dato en el año, ordenadas por riesgo predicho (mayor primero). */
  function ranking(modelo, anio) {
    return modelo.comunas.filter(c => valor(c, anio)).sort((a, b) => valor(b, anio).riesgo - valor(a, anio).riesgo);
  }

  function correlacion(xs, ys) {
    const n = xs.length;
    if (n < 3) return null;
    const mx = xs.reduce((a, b) => a + b, 0) / n, my = ys.reduce((a, b) => a + b, 0) / n;
    let sxy = 0, sxx = 0, syy = 0;
    for (let i = 0; i < n; i++) {
      const dx = xs[i] - mx, dy = ys[i] - my;
      sxy += dx * dy; sxx += dx * dx; syy += dy * dy;
    }
    return sxx && syy ? sxy / Math.sqrt(sxx * syy) : null;
  }

  // ---- control segmentado genérico --------------------------------------------
  function sincronizarSegmentado(grupo, valorActivo) {
    grupo.querySelectorAll('button').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.valor === valorActivo)));
  }

  /**
   * Indicador que se desliza hasta la opción activa del control segmentado (solo transform: translateX
   * para la posición y scaleX para el ancho de cada opción). Es decorativo (aria-hidden): los botones,
   * sus roles, aria-pressed y el foco no cambian. Mientras el grupo no se pueda medir (por ejemplo
   * oculto en otra pestaña) no se activa y cada botón conserva su propio resaltado.
   */
  function crearDeslizante(grupo) {
    const ind = document.createElement('span');
    ind.className = 'segmentado-indicador';
    ind.setAttribute('aria-hidden', 'true');
    grupo.prepend(ind);

    let base = 1;       // ancho sobre el que se calcula la escala (el de la opción más ancha)
    let ultima = null;  // geometría de la opción a la que apunta el indicador

    function medir() {
      const activo = grupo.querySelector('button[aria-pressed="true"]');
      if (!activo || !activo.offsetWidth) return null;
      return { x: activo.offsetLeft, y: activo.offsetTop, ancho: activo.offsetWidth, alto: activo.offsetHeight };
    }
    const transformar = g => `translateX(${g.x}px) scaleX(${g.ancho / base})`;

    /** Coloca el indicador sin animar: primera vez, cambio de tamaño del texto o panel que vuelve a verse. */
    function ajustar() {
      const g = medir();
      if (!g) { grupo.classList.remove('segmentado-desliza'); ultima = null; return; }
      base = Math.max(1, ...[...grupo.querySelectorAll('button')].map(b => b.offsetWidth));
      ind.classList.add('sin-transicion');
      ind.style.width = base + 'px';
      ind.style.height = g.alto + 'px';
      ind.style.top = g.y + 'px';
      ind.style.transform = transformar(g);
      void ind.offsetWidth;   // fija el estilo sin transición antes de reactivarla
      ind.classList.remove('sin-transicion');
      grupo.classList.add('segmentado-desliza');
      ultima = g;
    }

    /** Lleva el indicador a la opción activa con una transición de transform (interrumpible). */
    function mover() {
      const g = medir();
      if (!g || !ultima) { ajustar(); return; }
      ind.style.transform = transformar(g);
      ultima = g;
    }

    if (typeof ResizeObserver === 'function') {
      new ResizeObserver(() => {
        const g = medir();
        const igual = g && ultima && ['x', 'y', 'ancho', 'alto'].every(k => Math.abs(g[k] - ultima[k]) < 0.5);
        if (!igual) ajustar();
      }).observe(grupo);
    }
    return { mover };
  }

  function crearFiltros({ grupoAnio, grupoEscala, modelo, estado }) {
    modelo.anios.forEach(anio => {
      const b = document.createElement('button');
      b.type = 'button';
      b.dataset.valor = anio;
      b.textContent = anio;
      grupoAnio.appendChild(b);
    });
    grupoAnio.querySelectorAll('button').forEach(b => b.addEventListener('click', () => estado.set({ anio: b.dataset.valor })));
    grupoEscala.querySelectorAll('button').forEach(b => b.addEventListener('click', () => estado.set({ escala: b.dataset.valor })));
    const deslizanteAnio = crearDeslizante(grupoAnio);
    const deslizanteEscala = crearDeslizante(grupoEscala);
    return {
      render({ anio, escala }) {
        sincronizarSegmentado(grupoAnio, anio);
        sincronizarSegmentado(grupoEscala, escala);
        deslizanteAnio.mover();
        deslizanteEscala.mover();
      },
    };
  }

  // ---- indicadores regionales ------------------------------------------------
  const MS_CONTEO = 350;   // conteo de las cifras al cambiar de año

  function crearIndicadores({ host, modelo }) {
    const base = modelo.anios[0];
    // Los cuatro indicadores se crean una vez y después solo cambian de texto: así la cifra puede
    // contar desde el valor que se ve hasta el nuevo. No son regiones aria-live: el aviso del
    // cambio de año lo hace #anuncio (app.js) y las cifras intermedias nunca se anuncian.
    let celdas = null;

    /** Lleva la cifra de la celda desde lo que se ve hasta `hasta`; el texto final es el del formato. */
    function mostrarCifra(celda, hasta) {
      const desde = celda.mostrado;
      const el = celda.el;
      if (desde == null || hasta == null || desde === hasta) {
        // Sin conteo: aplica el valor y cancela un conteo en curso de este elemento.
        PMHC.movimiento.animar({ clave: el, ms: 0, alCuadro: () => { celda.mostrado = hasta; el.textContent = celda.formato(hasta); } });
        return;
      }
      PMHC.movimiento.contar(el, desde, hasta, v => {
        const x = Math.abs(v - hasta) < 1e-9 ? hasta : v;   // el último cuadro es exactamente el valor final
        celda.mostrado = x;
        return celda.formato(x);
      }, MS_CONTEO);
    }

    return {
      render({ anio }) {
        const reg = modelo.regional[anio], regBase = modelo.regional[base];
        const pares = modelo.comunas.map(c => valor(c, anio)).filter(Boolean);
        const r = correlacion(pares.map(s => s.observado), pares.map(s => s.riesgo));
        const frente = (clave) => (reg && regBase && anio !== base ? `${f.puntosConSigno(reg[clave] - regBase[clave])} frente a ${base}` : `Primer corte disponible`);
        const tiles = [
          { etq: 'Riesgo predicho RM', numero: reg ? reg.riesgo : null, formato: v => f.porcentaje(v), ctx: frente('riesgo') },
          { etq: 'Tasa observada RM', numero: reg ? reg.observado : null, formato: v => f.porcentaje(v), ctx: frente('observado') },
          { etq: 'Correlación entre comunas', numero: r, formato: v => f.decimal(v, 2), ctx: `Predicho frente a observado, ${pares.length} comunas` },
          { etq: 'Personas encuestadas', numero: reg ? reg.n : null, formato: v => f.entero(v == null ? v : Math.round(v)), ctx: `CASEN ${anio}` },
        ];

        if (!celdas) {   // primer dibujo: sin animación
          host.innerHTML = tiles.map(t => `<div class="indicador">
              <p class="indicador-etiqueta">${t.etq}</p>
              <p class="indicador-valor">${t.formato(t.numero)}</p>
              <p class="indicador-contexto">${t.ctx}</p>
            </div>`).join('');
          const bloques = host.querySelectorAll('.indicador');
          celdas = tiles.map((t, i) => ({
            el: bloques[i].querySelector('.indicador-valor'),
            contexto: bloques[i].querySelector('.indicador-contexto'),
            formato: t.formato,
            mostrado: t.numero,
          }));
          return;
        }

        tiles.forEach((t, i) => {
          const celda = celdas[i];
          celda.formato = t.formato;
          if (celda.contexto.textContent !== t.ctx) celda.contexto.textContent = t.ctx;
          mostrarCifra(celda, t.numero);
        });
      },
    };
  }

  // ---- leyenda del mapa ------------------------------------------------------
  const MS_LIMPIEZA_RANGO = 600;   // respaldo para retirar el texto saliente si el fundido de 150 ms (mov-paneles.css) no corre

  function crearLeyenda({ host, subtitulo, clasificador, modelo }) {
    let firma = null;   // niveles y presencia de "Sin dato" del dibujo actual
    const temporizadores = new WeakMap();

    /** Cambia el texto de un rango con un fundido cruzado corto (el texto saliente es solo visual). */
    function cruzar(el, nuevo) {
      const previo = el.dataset.texto;
      if (previo === nuevo) return;
      el.dataset.texto = nuevo;
      clearTimeout(temporizadores.get(el));
      if (previo == null || PMHC.movimiento.reducido()) { el.textContent = nuevo; return; }
      const sale = document.createElement('span');
      sale.className = 'rango-sale';
      sale.setAttribute('aria-hidden', 'true');
      sale.textContent = previo;
      const entra = document.createElement('span');
      entra.className = 'rango-entra';
      entra.textContent = nuevo;
      // El texto saliente se retira cuando termina el fundido; el temporizador cubre el caso en que no
      // hay animación (panel oculto) o el hilo principal se retrasó.
      const limpiar = () => {
        clearTimeout(temporizadores.get(el));
        if (el.dataset.texto === nuevo) el.textContent = nuevo;
      };
      entra.addEventListener('animationend', limpiar, { once: true });
      temporizadores.set(el, setTimeout(limpiar, MS_LIMPIEZA_RANGO));
      el.replaceChildren(sale, entra);
    }

    return {
      render({ anio, escala }) {
        const rangos = clasificador.rangos(anio, escala);
        const texto = r => (r.desde == null ? `hasta ${f.porcentaje(r.hasta)}` : r.hasta == null ? `sobre ${f.porcentaje(r.desde)}` : `${f.porcentaje(r.desde)}–${f.porcentaje(r.hasta)}`);
        const hayVacias = modelo.comunas.some(c => !valor(c, anio));
        const firmaNueva = rangos.map(r => r.nivel).join() + '|' + hayVacias;
        if (firmaNueva !== firma) {   // primer dibujo o cambio de estructura: se reconstruye sin animación
          firma = firmaNueva;
          host.innerHTML = rangos.map(r => `<span class="leyenda-item" data-nivel="${r.nivel}">
              <span class="leyenda-muestra"></span>${PMHC.niveles.ETIQUETA[r.nivel]} <span class="leyenda-rango cifra" data-texto="${texto(r)}">${texto(r)}</span>
            </span>`).join('') +
            (hayVacias ? `<span class="leyenda-item" data-nivel="sin-dato"><span class="leyenda-muestra"></span>Sin dato</span>` : '');
        } else {
          rangos.forEach(r => cruzar(host.querySelector(`.leyenda-item[data-nivel="${r.nivel}"] .leyenda-rango`), texto(r)));
        }
        subtitulo.textContent = escala === 'fija'
          ? `${anio} · niveles por cuartil de los ${modelo.anios.length} años juntos`
          : `${anio} · niveles por cuartil de las comunas en ${anio}`;
      },
    };
  }

  // ---- detalle de comuna -------------------------------------------------------
  function crearDetalle({ host, modelo, estado, clasificador }) {
    const primero = modelo.anios[0], ultimo = modelo.anios[modelo.anios.length - 1];
    const vacio = `<p class="detalle-vacio">Elige una comuna en el mapa o en la tabla para ver su evolución ${primero}–${ultimo}, la tasa observada con su intervalo de confianza y el número de personas encuestadas.</p>`;

    host.addEventListener('click', ev => {
      if (ev.target.closest('[data-accion="quitar"]')) estado.set({ seleccion: null });
    });

    // Movimiento: solo cuando cambia la comuna mostrada (no al cambiar de año ni al redibujar igual).
    // Entrar desde el estado vacío: fundido con 6 px de desplazamiento; cambiar o quitar: fundido corto.
    const CLASES_MOV = ['mov-detalle-entra', 'mov-detalle-cambia'];
    host.addEventListener('animationend', ev => { if (ev.target === host) host.classList.remove(...CLASES_MOV); });
    let clavePrevia;   // undefined hasta el primer dibujo; después, cut de la comuna mostrada o null

    function animarCambio(clave) {
      const previa = clavePrevia;
      clavePrevia = clave;
      if (previa === undefined || previa === clave || PMHC.movimiento.reducido()) return;
      CLASES_MOV.forEach(k => host.classList.remove(k));
      PMHC.movimiento.reiniciarClase(host, previa == null ? 'mov-detalle-entra' : 'mov-detalle-cambia');
    }

    return {
      render({ anio, escala, seleccion }) {
        const c = seleccion != null ? modelo.porCut.get(seleccion) : null;
        if (!c) { host.innerHTML = vacio; animarCambio(null); return; }

        const actual = valor(c, anio);
        const nivel = clasificador.nivel(actual ? actual.riesgo : null, anio, escala);
        const lista = ranking(modelo, anio);
        const puesto = lista.indexOf(c) + 1;

        const filas = modelo.anios.map(a => {
          const s = valor(c, a);
          const resaltar = a === anio ? ' style="font-weight:600"' : '';
          if (!s) return `<tr${resaltar}><th scope="row">${a}</th><td class="num">s/d</td><td class="num">s/d</td><td class="num">s/d</td></tr>`;
          return `<tr${resaltar}>
              <th scope="row">${a}</th>
              <td class="num">${f.porcentaje(s.riesgo)}</td>
              <td class="num">${f.porcentaje(s.observado)}<span class="ic">IC ${f.porcentaje(s.ic_inf)}–${f.porcentaje(s.ic_sup)}</span></td>
              <td class="num">${f.entero(s.n)}${s.baja_precision ? '<span class="marca-n" title="Menos de ' + modelo.meta.n_minimo_confiable + ' personas encuestadas">n bajo</span>' : ''}</td>
            </tr>`;
        }).join('');

        host.innerHTML = `
          <div class="detalle-titulo">
            <h3>${f.escapar(c.nombre)}</h3>
            <span class="chip" data-nivel="${nivel}">${PMHC.niveles.ETIQUETA[nivel]}</span>
            <button type="button" class="detalle-quitar" data-accion="quitar">Quitar selección</button>
          </div>
          <p class="detalle-meta">CUT <span class="mono">${c.cut}</span>${puesto ? ` · puesto ${puesto} de ${lista.length} en ${anio} (1 = mayor riesgo)` : ` · sin dato en ${anio}`}</p>
          <table class="tabla detalle-tabla">
            <caption class="sr-only">Evolución de ${f.escapar(c.nombre)} por año</caption>
            <thead><tr><th scope="col">Año</th><th scope="col" class="num">Predicho</th><th scope="col" class="num">Observado</th><th scope="col" class="num">Personas</th></tr></thead>
            <tbody>${filas}</tbody>
          </table>`;
        animarCambio(c.cut);
      },
    };
  }

  // ---- tabla de comunas (ordenable) --------------------------------------------
  const COLUMNAS = [
    { clave: 'nombre', titulo: 'Comuna', num: false, valor: (c) => c.nombre, inicial: 'ascending' },
    { clave: 'riesgo', titulo: 'Predicho', num: true, valor: (c, s) => (s ? s.riesgo : -1), inicial: 'descending' },
    { clave: 'observado', titulo: 'Observado', num: true, valor: (c, s) => (s ? s.observado : -1), inicial: 'descending' },
  ];

  // Reordenamiento suave (técnica FLIP): se anota dónde estaba cada fila, se redibuja la tabla y
  // las filas visibles que cambiaron de lugar parten de su posición anterior con un transform que
  // vuelve a cero. Las posiciones se miden respecto de la tabla (no de la pantalla), así el
  // desplazamiento del contenedor no cuenta como movimiento. Si había una animación a medias, la
  // posición anterior es la que se veía, por lo que el cambio continúa sin salto.
  const MS_REORDEN = 250;
  const MAX_FILAS_ANIMADAS = 15;

  function posicionesDeFilas(host) {
    const tabla = host.querySelector('table');
    if (!tabla || !host.offsetParent) return null;
    const y0 = tabla.getBoundingClientRect().top;
    const posiciones = new Map();
    tabla.querySelectorAll('tbody tr[data-cut]').forEach(tr => posiciones.set(tr.dataset.cut, tr.getBoundingClientRect().top - y0));
    return posiciones;
  }

  function reordenarSuave(host, antes) {
    const tabla = host.querySelector('table');
    if (!antes || !tabla || !host.offsetParent || PMHC.movimiento.reducido()) return;
    const marco = host.getBoundingClientRect();
    const cabeza = host.querySelector('thead').offsetHeight;
    const y0 = tabla.getBoundingClientRect().top;
    const curva = getComputedStyle(document.documentElement).getPropertyValue('--curva-salida').trim() || 'cubic-bezier(0.22, 0.7, 0.2, 1)';
    let vistas = 0;
    for (const tr of tabla.querySelectorAll('tbody tr[data-cut]')) {
      const r = tr.getBoundingClientRect();
      if (r.bottom <= marco.top + cabeza) continue;   // oculta bajo el encabezado fijo
      if (r.top >= marco.bottom) break;               // bajo el borde visible: las siguientes tampoco se ven
      if (++vistas > MAX_FILAS_ANIMADAS) break;
      const previa = antes.get(tr.dataset.cut);
      if (previa == null || typeof tr.animate !== 'function') continue;
      const dy = Math.max(-marco.height, Math.min(marco.height, previa - (r.top - y0)));
      if (Math.abs(dy) < 1) continue;
      tr.animate([{ transform: `translateY(${dy}px)` }, { transform: 'translateY(0)' }], { duration: MS_REORDEN, easing: curva });
    }
  }

  function crearTabla({ host, subtitulo, modelo, estado, clasificador }) {
    let orden = { clave: 'riesgo', dir: 'descending' };
    let seleccionPrevia = null;

    host.addEventListener('click', ev => {
      const btnOrden = ev.target.closest('[data-orden]');
      if (btnOrden) {
        const col = COLUMNAS.find(k => k.clave === btnOrden.dataset.orden);
        orden = orden.clave === col.clave
          ? { clave: col.clave, dir: orden.dir === 'ascending' ? 'descending' : 'ascending' }
          : { clave: col.clave, dir: col.inicial };
        render(estado.get());
        host.querySelector(`[data-orden="${col.clave}"]`).focus();
        return;
      }
      const fila = ev.target.closest('tr[data-cut]');
      if (fila) {
        const cut = Number(fila.dataset.cut);
        estado.set({ seleccion: estado.get().seleccion === cut ? null : cut });
      }
    });

    function render({ anio, escala, seleccion }) {
      const col = COLUMNAS.find(k => k.clave === orden.clave);
      const recien = seleccion != null && seleccion !== seleccionPrevia;   // el fondo de la fila entra con un fundido
      const antes = posicionesDeFilas(host);   // posiciones previas para el reordenamiento suave (null en el primer dibujo)
      const puestos = new Map(ranking(modelo, anio).map((c, i) => [c.cut, i + 1]));
      const filas = [...modelo.comunas].sort((a, b) => {
        const va = col.valor(a, valor(a, anio)), vb = col.valor(b, valor(b, anio));
        const cmp = typeof va === 'string' ? va.localeCompare(vb, 'es') : va - vb;
        return orden.dir === 'ascending' ? cmp : -cmp;
      });

      const cabeza = COLUMNAS.map(k => {
        const activa = k.clave === orden.clave;
        const flecha = activa ? (orden.dir === 'ascending' ? '▲' : '▼') : '▼';
        return `<th scope="col" class="${k.num ? 'num' : ''}"${activa ? ` aria-sort="${orden.dir}"` : ''}>
            <button type="button" class="orden" data-orden="${k.clave}">${k.titulo}<span class="flecha" aria-hidden="true">${flecha}</span></button>
          </th>`;
      });

      const cuerpo = filas.map(c => {
        const s = valor(c, anio);
        const n = clasificador.nivel(s ? s.riesgo : null, anio, escala);
        const sel = c.cut === seleccion;
        const clases = sel ? (recien ? 'seleccionada recien' : 'seleccionada') : '';
        return `<tr data-cut="${c.cut}"${clases ? ` class="${clases}"` : ''}>
            <td class="num ranking-pos">${puestos.get(c.cut) || 's/d'}</td>
            <td><button type="button" class="ranking-comuna" aria-pressed="${sel}">${f.escapar(c.nombre)}</button>${s && s.baja_precision ? '<span class="marca-n">n bajo</span>' : ''}</td>
            <td class="col-nivel"><span class="chip" data-nivel="${n}">${PMHC.niveles.ETIQUETA[n]}</span></td>
            <td class="num">${s ? f.porcentaje(s.riesgo) : 's/d'}</td>
            <td class="num">${s ? f.porcentaje(s.observado) : 's/d'}${s ? `<span class="ic">${f.porcentaje(s.ic_inf)}–${f.porcentaje(s.ic_sup)}</span>` : ''}</td>
          </tr>`;
      }).join('');

      // Recordar qué fila tenía el foco para devolverlo tras redibujar.
      const enfocado = host.contains(document.activeElement) ? document.activeElement.closest('tr[data-cut]') : null;
      const cutEnfocado = enfocado ? enfocado.dataset.cut : null;

      host.innerHTML = `<table class="tabla">
          <caption class="sr-only">Comunas de la Región Metropolitana en ${anio}: puesto según riesgo predicho, nivel, riesgo predicho y tasa observada con intervalo de confianza de 95%</caption>
          <thead><tr><th scope="col" class="num">#</th>${cabeza[0]}<th scope="col" class="col-nivel">Nivel</th>${cabeza[1]}${cabeza[2]}</tr></thead>
          <tbody>${cuerpo}</tbody>
        </table>`;
      subtitulo.textContent = `${anio} · ordena por columna; clic en una fila para seleccionarla`;
      if (cutEnfocado) {
        const boton = host.querySelector(`tr[data-cut="${cutEnfocado}"] .ranking-comuna`);
        if (boton) boton.focus({ preventScroll: true });
      }

      // Si la selección cambió desde otra vista, desplazar la tabla (no la página) hasta la fila.
      if (seleccion != null && seleccion !== seleccionPrevia) {
        const fila = host.querySelector(`tr[data-cut="${seleccion}"]`);
        if (fila) {
          const arriba = fila.offsetTop - host.querySelector('thead').offsetHeight;
          if (arriba < host.scrollTop || fila.offsetTop + fila.offsetHeight > host.scrollTop + host.clientHeight) {
            host.scrollTop = Math.max(0, arriba - host.clientHeight / 3);
          }
        }
      }
      seleccionPrevia = seleccion;
      reordenarSuave(host, antes);
    }

    return { render };
  }

  PMHC.vistas = PMHC.vistas || {};
  Object.assign(PMHC.vistas, { crearFiltros, crearIndicadores, crearLeyenda, crearDetalle, crearTabla, ranking, correlacion });
})(window.PMHC = window.PMHC || {});
