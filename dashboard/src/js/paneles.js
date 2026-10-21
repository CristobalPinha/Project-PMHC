/**
 * Paneles laterales: selector de año, tendencia regional, ranking y detalle
 * de la comuna seleccionada.
 */
(function (PMHC) {
  'use strict';

  const f = PMHC.formato;
  const TOP_RANKING = 8;

  // ---- selector de año ----------------------------------------------------
  function crearSelectorAnio({ host, modelo, estado }) {
    const botones = modelo.anios.map(anio => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'year-btn';
      btn.dataset.year = anio;
      const reg = modelo.regional[anio];
      btn.innerHTML = `<span>${anio}</span><span class="avg mono">${f.porcentaje(reg ? reg.riesgo : null)}</span>`;
      btn.addEventListener('click', () => estado.set({ anio }));
      host.appendChild(btn);
      return btn;
    });
    return {
      render({ anio }) {
        botones.forEach(b => {
          const activo = b.dataset.year === anio;
          b.classList.toggle('active', activo);
          b.setAttribute('aria-pressed', String(activo));
        });
      },
    };
  }

  // ---- tendencia regional (estática) ---------------------------------------
  function dibujarTendencia({ host, modelo }) {
    const anios = modelo.anios.filter(a => modelo.regional[a]);
    if (anios.length < 2) { host.innerHTML = '<p class="detail-empty">Se necesita más de un año para la tendencia.</p>'; return; }
    const w = 190, h = 74, pad = 18;
    const vals = anios.map(a => modelo.regional[a].riesgo);
    const maxV = Math.max(...vals) * 1.15;
    const pts = vals.map((v, i) => [
      pad + (i / (anios.length - 1)) * (w - pad * 2),
      h - pad - (v / maxV) * (h - pad * 1.6),
    ]);
    const linea = pts.map((p, i) => (i === 0 ? 'M' : 'L') + p.map(v => v.toFixed(1)).join(',')).join(' ');
    const area = linea + ` L${pts[pts.length - 1][0].toFixed(1)},${h - pad} L${pts[0][0].toFixed(1)},${h - pad} Z`;
    const puntos = pts.map(([x, y], i) =>
      `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="3.2" fill="var(--nivel-critico)"/>` +
      `<text x="${x.toFixed(1)}" y="${(y - 8).toFixed(1)}" font-size="9.5" text-anchor="middle" fill="var(--text-secondary)" class="mono">${f.porcentaje(vals[i])}</text>` +
      `<text x="${x.toFixed(1)}" y="${h - 3}" font-size="9.5" text-anchor="middle" fill="var(--text-muted)">${anios[i]}</text>`
    ).join('');
    host.innerHTML =
      `<svg viewBox="0 0 ${w} ${h}" style="width:${w}px; max-width:100%;" role="img" aria-label="Riesgo predicho promedio de la RM por año">
        <path d="${area}" fill="var(--nivel-critico)" opacity="0.15"/>
        <path d="${linea}" fill="none" stroke="var(--nivel-critico)" stroke-width="2"/>
        ${puntos}
      </svg>`;
  }

  // ---- ranking ------------------------------------------------------------
  function crearRanking({ host, etiquetaAnio, modelo, nivel }) {
    return {
      render({ anio }) {
        etiquetaAnio.textContent = anio;
        const ordenadas = modelo.comunas
          .map(c => ({ c, s: PMHC.datos.valor(c, anio) }))
          .filter(x => x.s)
          .sort((a, b) => b.s.riesgo - a.s.riesgo)
          .slice(0, TOP_RANKING);
        if (ordenadas.length === 0) { host.innerHTML = '<p class="detail-empty">Sin datos para este año.</p>'; return; }
        const maximo = ordenadas[0].s.riesgo || 1;
        host.innerHTML = ordenadas.map(({ c, s }, i) => {
          const n = nivel(s.riesgo, anio);
          return `<div class="rank-row">
            <span class="rank-num mono">${i + 1}</span>
            <div>
              <div class="rank-name-row">
                <span class="rank-name">${f.escapar(c.nombre)}</span>
                <span class="chip" data-nivel="${n}">${PMHC.niveles.ETIQUETA[n]}</span>
              </div>
              <div class="rank-bar-track"><div class="rank-bar-fill" data-nivel="${n}" style="width:${(s.riesgo / maximo * 100).toFixed(0)}%"></div></div>
            </div>
            <span class="rank-val mono">${f.porcentaje(s.riesgo)}</span>
          </div>`;
        }).join('');
      },
    };
  }

  // ---- detalle de comuna ----------------------------------------------------
  function crearDetalle({ host, modelo, nivel }) {
    const primero = modelo.anios[0], ultimo = modelo.anios[modelo.anios.length - 1];
    const vacio = `<p class="detail-empty">Haz clic en una comuna del mapa para ver su evolución ${primero}&ndash;${ultimo}.</p>`;

    return {
      render({ seleccion }) {
        const c = seleccion != null ? modelo.porCut.get(seleccion) : null;
        if (!c) { host.innerHTML = vacio; return; }

        const valores = modelo.anios.map(a => PMHC.datos.valor(c, a)).filter(Boolean).map(s => s.riesgo);
        const maximo = Math.max(...valores, 0.0001);
        const filas = modelo.anios.map(anio => {
          const s = PMHC.datos.valor(c, anio);
          if (!s) {
            return `<div class="detail-year-row"><span class="yr">${anio}</span><span class="yv mono">—</span></div>
              <div class="detail-obs">sin personas encuestadas</div>`;
          }
          const n = nivel(s.riesgo, anio);
          return `<div class="detail-year-row">
              <span class="yr">${anio}</span>
              <div class="rank-bar-track"><div class="rank-bar-fill" data-nivel="${n}" style="width:${(s.riesgo / maximo * 100).toFixed(0)}%"></div></div>
              <span class="yv mono">${f.porcentaje(s.riesgo)}</span>
            </div>
            <div class="detail-obs">observado ${f.porcentaje(s.observado)} (IC 95%: ${f.porcentaje(s.ic_inf)}–${f.porcentaje(s.ic_sup)})<br>
              ${f.entero(s.n)} personas${s.baja_precision ? '<span class="marca-precision" title="Menos de ' + modelo.meta.n_minimo_confiable + ' personas encuestadas">n bajo</span>' : ''}</div>`;
        }).join('');

        host.innerHTML = `<div class="detail-card">
            <div class="d-name">${f.escapar(c.nombre)}</div>
            <div class="d-cod mono">CUT ${c.cut}</div>
            <div class="detail-legend">Barra: riesgo predicho · debajo: tasa observada en CASEN</div>
            <div class="detail-years">${filas}</div>
          </div>`;
      },
    };
  }

  PMHC.vistas = PMHC.vistas || {};
  Object.assign(PMHC.vistas, { crearSelectorAnio, dibujarTendencia, crearRanking, crearDetalle });
})(window.PMHC = window.PMHC || {});
