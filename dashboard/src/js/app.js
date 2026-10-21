/**
 * Punto de entrada: carga los datos, crea el estado y conecta las vistas.
 * Si los datos no cumplen el contrato, muestra un estado de error en lugar
 * del dashboard en vez de dibujar cifras incompletas.
 */
(function (PMHC) {
  'use strict';

  const $ = id => document.getElementById(id);

  function mostrarError(app, error) {
    const f = PMHC.formato;
    const detalle = error instanceof PMHC.datos.ErrorDatos
      ? f.escapar(error.message)
      : 'Error inesperado al iniciar el dashboard: ' + f.escapar(error && error.message ? error.message : String(error));
    app.className = '';
    app.innerHTML = `<div class="estado-error" role="alert">
        <h2>No se pudieron mostrar los datos</h2>
        <p>${detalle}</p>
      </div>`;
    console.error(error);
  }

  function mostrarAvisos(modelo) {
    const avisos = modelo.meta.avisos || [];
    if (!avisos.length) return;
    const lista = document.createElement('ul');
    lista.className = 'avisos-datos';
    lista.innerHTML = avisos.map(a => `<li>${PMHC.formato.escapar(a)}</li>`).join('');
    document.querySelector('.banner').appendChild(lista);
  }

  function iniciar() {
    const app = $('app');
    let modelo;
    try {
      modelo = PMHC.datos.cargar();
    } catch (error) {
      mostrarError(app, error);
      return;
    } finally {
      app.removeAttribute('aria-busy');
    }

    const estado = PMHC.crearEstado({ anio: modelo.anios[modelo.anios.length - 1], seleccion: null });
    const nivel = PMHC.niveles.crearClasificador(modelo);
    const ctx = { modelo, estado, nivel };
    const V = PMHC.vistas;

    $('mapTitle').textContent = `${modelo.comunas.length} comunas · Región Metropolitana`;
    if (modelo.meta.generado) $('metaGenerado').textContent = `Datos generados el ${modelo.meta.generado.slice(0, 10)}.`;
    mostrarAvisos(modelo);
    V.dibujarTendencia({ ...ctx, host: $('trendMini') });

    const mapa = V.mapa.crear({ ...ctx, host: $('svgHost'), nodoTooltip: $('tooltip') });
    const vistas = [
      V.crearSelectorAnio({ ...ctx, host: $('yearToggle') }),
      mapa,
      V.crearRanking({ ...ctx, host: $('rankList'), etiquetaAnio: $('rankYearLabel') }),
      V.crearDetalle({ ...ctx, host: $('detailHost') }),
      V.asistente.crear({ ...ctx, raiz: $('asistente') }),
      { render: ({ anio }) => { $('mapAvgVal').textContent = PMHC.formato.porcentaje(modelo.regional[anio] && modelo.regional[anio].riesgo); } },
    ];

    const renderTodo = st => vistas.forEach(v => v.render(st));
    estado.suscribir(renderTodo);
    renderTodo(estado.get());

    document.addEventListener('keydown', ev => {
      if (ev.key === 'Escape' && estado.get().seleccion != null) estado.set({ seleccion: null });
    });

    PMHC.app = { modelo, estado };   // expuesto para depuración desde la consola
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', iniciar);
  else iniciar();
})(window.PMHC = window.PMHC || {});
