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
    app.innerHTML = `<div class="estado-error" role="alert">
        <h2>No se pudieron mostrar los datos</h2>
        <p>${detalle}</p>
      </div>`;
    console.error(error);
  }

  function mostrarAvisos(modelo) {
    const avisos = modelo.meta.avisos || [];
    if (!avisos.length) return;
    const lista = $('avisos');
    lista.innerHTML = avisos.map(a => `<li>${PMHC.formato.escapar(a)}</li>`).join('');
    lista.hidden = false;
  }

  /** Mensaje breve para lectores de pantalla cuando cambia la selección o el año. */
  function anunciar(modelo, st, previo) {
    const f = PMHC.formato;
    let texto = '';
    if (st.seleccion !== previo.seleccion) {
      const c = st.seleccion != null ? modelo.porCut.get(st.seleccion) : null;
      const s = c ? PMHC.datos.valor(c, st.anio) : null;
      texto = c ? `${c.nombre} seleccionada. Riesgo predicho ${st.anio}: ${s ? f.porcentaje(s.riesgo) : 'sin dato'}.` : 'Selección quitada.';
    } else if (st.anio !== previo.anio) {
      texto = `Año ${st.anio}. Riesgo predicho RM ${f.porcentaje(modelo.regional[st.anio] && modelo.regional[st.anio].riesgo)}.`;
    } else if (st.escala !== previo.escala) {
      texto = st.escala === 'fija' ? 'Escala fija entre años.' : 'Escala relativa al año.';
    }
    if (texto) $('anuncio').textContent = texto;
  }

  /** Contenedores del panel "Modelo y explicación" (ids modelo-<clave> en index.html). */
  const HOSTS_MODELO = ['resumen', 'desempeno', 'validacion', 'roc', 'umbral', 'shap', 'dependencia', 'descriptivo', 'correlacion', 'variables'];

  /**
   * Vista del modelo con su ciclo de dibujo: el primer render se hace al entrar
   * a la pestaña (los gráficos necesitan ancho > 0) y después solo se redibuja.
   * Un error dentro de la vista se muestra en su panel sin afectar al mapa.
   */
  function crearPanelModelo(datos, tooltip) {
    const panel = $('panel-modelo');
    if (!datos) $('modelo-sin-datos').hidden = false;

    const fallar = error => {
      console.error(error);
      if (panel.querySelector('.estado-error')) return;
      const aviso = document.createElement('div');
      aviso.className = 'estado-error';
      aviso.setAttribute('role', 'alert');
      aviso.innerHTML = `<h2>No se pudo dibujar la sección del modelo</h2><p>${PMHC.formato.escapar(error && error.message ? error.message : String(error))}</p>`;
      panel.prepend(aviso);
    };

    let vista = null;
    if (PMHC.vistas.modelo) {
      const hosts = {};
      HOSTS_MODELO.forEach(k => { hosts[k] = $('modelo-' + k); });
      try { vista = PMHC.vistas.modelo.crear({ datos, tooltip, hosts }); } catch (e) { fallar(e); }
    }

    let dibujado = false;
    return {
      /** Llamar cuando el panel queda visible. */
      mostrar() {
        if (!vista) return;
        try {
          if (dibujado) vista.redibujar();
          else { dibujado = true; vista.render(); }
        } catch (e) { fallar(e); }
      },
      /** Cambio de tema o tamaño de texto: solo redibuja si ya se dibujó (si está oculto, se redibuja al volver). */
      redibujar() {
        if (!vista || !dibujado || panel.hidden) return;
        try { vista.redibujar(); } catch (e) { fallar(e); }
      },
    };
  }

  function iniciar() {
    const app = $('app');
    const V = PMHC.vistas;
    const tooltip = V.mapa.crearTooltip($('tooltip'));
    let graficos = [];
    let panelModelo = null;

    PMHC.preferencias.iniciar({
      grupoTema: $('ctl-tema'),
      botonMenos: $('texto-menos'),
      botonMas: $('texto-mas'),
      indicador: $('texto-actual'),
      alCambiar: () => {
        graficos.forEach(g => g.redibujar());
        if (panelModelo) panelModelo.redibujar();
      },
    });

    let modelo;
    try {
      modelo = PMHC.datos.cargar();
    } catch (error) {
      mostrarError(app, error);
      return;
    } finally {
      app.removeAttribute('aria-busy');
    }

    const estado = PMHC.crearEstado({ anio: modelo.anios[modelo.anios.length - 1], escala: 'anual', seleccion: null });
    const clasificador = PMHC.niveles.crearClasificador(modelo);
    const ctx = { modelo, estado, clasificador, tooltip };

    if (modelo.meta.generado) $('meta-generado').textContent = `Datos generados el ${modelo.meta.generado.slice(0, 10)}.`;
    document.querySelectorAll('.n-minimo').forEach(n => { n.textContent = modelo.meta.n_minimo_confiable; });
    mostrarAvisos(modelo);

    graficos = [
      V.crearEvolucion({ ...ctx, host: $('grafico-evolucion') }),
      V.crearDispersion({ ...ctx, host: $('grafico-dispersion'), subtitulo: $('sub-dispersion') }),
    ];
    const vistas = [
      V.crearFiltros({ ...ctx, grupoAnio: $('ctl-anio'), grupoEscala: $('ctl-escala') }),
      V.crearIndicadores({ ...ctx, host: $('indicadores') }),
      V.crearLeyenda({ ...ctx, host: $('leyenda'), subtitulo: $('sub-mapa') }),
      V.mapa.crear({ ...ctx, host: $('mapa-lienzo') }),
      V.crearDetalle({ ...ctx, host: $('detalle') }),
      V.crearTabla({ ...ctx, host: $('tabla-ranking'), subtitulo: $('sub-ranking') }),
      ...graficos,
    ];
    if (V.asistente && $('asistente')) vistas.push(V.asistente.crear({ ...ctx, raiz: $('asistente') }));

    const renderTodo = st => vistas.forEach(v => v.render(st));
    estado.suscribir((st, previo) => { renderTodo(st); anunciar(modelo, st, previo); });
    renderTodo(estado.get());

    // Pestañas: el mapa ya está dibujado; el modelo se dibuja la primera vez que se abre.
    panelModelo = crearPanelModelo(modelo.modeloML, tooltip);
    const pestanas = PMHC.navegacion.crearPestanas({
      lista: document.querySelector('[role="tablist"]'),
      alCambiar: (clave, { origen, nombre }) => {
        tooltip.ocultar();
        if (clave === 'modelo') panelModelo.mostrar();
        else graficos.forEach(g => g.redibujar());   // por si cambiaron preferencias mientras estaba oculto
        if (origen !== 'inicio') $('anuncio').textContent = `Pestaña ${nombre}.`;
      },
    });

    document.addEventListener('keydown', ev => {
      // Esc quita la selección del mapa solo cuando el mapa está a la vista.
      if (ev.key === 'Escape' && pestanas.actual() === 'mapa' && estado.get().seleccion != null) { estado.set({ seleccion: null }); tooltip.ocultar(); }
    });
    window.addEventListener('scroll', () => tooltip.ocultar(), { passive: true });

    PMHC.app = { modelo, estado, clasificador, pestanas };   // expuesto para depuración desde la consola
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', iniciar);
  else iniciar();
})(window.PMHC = window.PMHC || {});
