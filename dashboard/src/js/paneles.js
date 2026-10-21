/**
 * Paneles del dashboard: filtros (año y escala), indicadores regionales,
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
    return {
      render({ anio, escala }) {
        sincronizarSegmentado(grupoAnio, anio);
        sincronizarSegmentado(grupoEscala, escala);
      },
    };
  }

  // ---- indicadores regionales ------------------------------------------------
  function crearIndicadores({ host, modelo }) {
    const base = modelo.anios[0];
    return {
      render({ anio }) {
        const reg = modelo.regional[anio], regBase = modelo.regional[base];
        const pares = modelo.comunas.map(c => valor(c, anio)).filter(Boolean);
        const r = correlacion(pares.map(s => s.observado), pares.map(s => s.riesgo));
        const frente = (clave) => (reg && regBase && anio !== base ? `${f.puntosConSigno(reg[clave] - regBase[clave])} frente a ${base}` : `Primer corte disponible`);
        const tiles = [
          ['Riesgo predicho RM', f.porcentaje(reg && reg.riesgo), frente('riesgo')],
          ['Tasa observada RM', f.porcentaje(reg && reg.observado), frente('observado')],
          ['Correlación entre comunas', f.decimal(r, 2), `Predicho frente a observado, ${pares.length} comunas`],
          ['Personas encuestadas', f.entero(reg && reg.n), `CASEN ${anio}`],
        ];
        host.innerHTML = tiles.map(([etq, val, ctx]) => `<div class="indicador">
            <p class="indicador-etiqueta">${etq}</p>
            <p class="indicador-valor">${val}</p>
            <p class="indicador-contexto">${ctx}</p>
          </div>`).join('');
      },
    };
  }

  // ---- leyenda del mapa ------------------------------------------------------
  function crearLeyenda({ host, subtitulo, clasificador, modelo }) {
    return {
      render({ anio, escala }) {
        const rangos = clasificador.rangos(anio, escala);
        const texto = r => (r.desde == null ? `hasta ${f.porcentaje(r.hasta)}` : r.hasta == null ? `sobre ${f.porcentaje(r.desde)}` : `${f.porcentaje(r.desde)}–${f.porcentaje(r.hasta)}`);
        const hayVacias = modelo.comunas.some(c => !valor(c, anio));
        host.innerHTML = rangos.map(r => `<span class="leyenda-item" data-nivel="${r.nivel}">
            <span class="leyenda-muestra"></span>${PMHC.niveles.ETIQUETA[r.nivel]} <span class="leyenda-rango cifra">${texto(r)}</span>
          </span>`).join('') +
          (hayVacias ? `<span class="leyenda-item" data-nivel="sin-dato"><span class="leyenda-muestra"></span>Sin dato</span>` : '');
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

    return {
      render({ anio, escala, seleccion }) {
        const c = seleccion != null ? modelo.porCut.get(seleccion) : null;
        if (!c) { host.innerHTML = vacio; return; }

        const actual = valor(c, anio);
        const nivel = clasificador.nivel(actual ? actual.riesgo : null, anio, escala);
        const lista = ranking(modelo, anio);
        const puesto = lista.indexOf(c) + 1;

        const filas = modelo.anios.map(a => {
          const s = valor(c, a);
          const resaltar = a === anio ? ' style="font-weight:600"' : '';
          if (!s) return `<tr${resaltar}><th scope="row">${a}</th><td class="num">—</td><td class="num">—</td><td class="num">—</td></tr>`;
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
      },
    };
  }

  // ---- tabla de comunas (ordenable) --------------------------------------------
  const COLUMNAS = [
    { clave: 'nombre', titulo: 'Comuna', num: false, valor: (c) => c.nombre, inicial: 'ascending' },
    { clave: 'riesgo', titulo: 'Predicho', num: true, valor: (c, s) => (s ? s.riesgo : -1), inicial: 'descending' },
    { clave: 'observado', titulo: 'Observado', num: true, valor: (c, s) => (s ? s.observado : -1), inicial: 'descending' },
  ];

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
        return `<tr data-cut="${c.cut}"${sel ? ' class="seleccionada"' : ''}>
            <td class="num ranking-pos">${puestos.get(c.cut) || '—'}</td>
            <td><button type="button" class="ranking-comuna" aria-pressed="${sel}">${f.escapar(c.nombre)}</button>${s && s.baja_precision ? '<span class="marca-n">n bajo</span>' : ''}</td>
            <td class="col-nivel"><span class="chip" data-nivel="${n}">${PMHC.niveles.ETIQUETA[n]}</span></td>
            <td class="num">${s ? f.porcentaje(s.riesgo) : '—'}</td>
            <td class="num">${s ? f.porcentaje(s.observado) : '—'}${s ? `<span class="ic">${f.porcentaje(s.ic_inf)}–${f.porcentaje(s.ic_sup)}</span>` : ''}</td>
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
    }

    return { render };
  }

  PMHC.vistas = PMHC.vistas || {};
  Object.assign(PMHC.vistas, { crearFiltros, crearIndicadores, crearLeyenda, crearDetalle, crearTabla, ranking, correlacion });
})(window.PMHC = window.PMHC || {});
