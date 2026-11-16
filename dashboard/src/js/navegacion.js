/**
 * Pestañas del tablero con el patrón ARIA "tabs" (activación automática):
 *  - Flechas izquierda/derecha recorren las pestañas en ciclo; Inicio y Fin van
 *    a la primera y la última. Solo la pestaña activa tiene tabindex=0.
 *  - Sincronizadas con el hash de la URL: #mapa y #modelo enlazan directo a
 *    cada pestaña, y atrás/adelante del navegador cambian de pestaña.
 *  - Un hash que apunta a un elemento dentro de un panel (p. ej. #ranking o
 *    #notas) activa ese panel y lleva la vista y el foco al elemento.
 *
 * Uso: PMHC.navegacion.crearPestanas({ lista, alCambiar }) → { activar(clave), actual() }
 *   lista      elemento role="tablist"; cada tab lleva data-pestana="<clave>" y aria-controls
 *   alCambiar  (clave, { previa, origen, nombre }) se llama después de mostrar el panel;
 *              origen: 'inicio' (carga de la página), 'usuario' (clic o teclado) o 'historial'.
 *
 * Movimiento (estilos/mov-modelo.css): al cambiar de pestaña el subrayado de la activa se
 * desliza hasta la nueva (un elemento decorativo con transform) y el panel entrante se funde
 * (opacidad). Ni uno ni otro ocurren al cargar la página ni con movimiento reducido.
 */
(function (PMHC) {
  'use strict';

  const ENFOCABLE = 'a[href], button, input, select, textarea, [tabindex]';
  const GROSOR_SUBRAYADO = 2;   // px; igual a la altura de .pestanas-indicador

  function crearPestanas({ lista, alCambiar = () => {} }) {
    const pestanas = Array.from(lista.querySelectorAll('[role="tab"]')).map(tab => ({
      clave: tab.dataset.pestana,
      tab,
      panel: document.getElementById(tab.getAttribute('aria-controls')),
    }));
    const porClave = new Map(pestanas.map(p => [p.clave, p]));
    let actual = null;

    // Subrayado deslizante: un solo elemento decorativo que se coloca bajo la pestaña activa.
    const indicador = document.createElement('span');
    indicador.className = 'pestanas-indicador';
    indicador.setAttribute('aria-hidden', 'true');
    indicador.hidden = true;
    lista.appendChild(indicador);

    /** Coloca el subrayado bajo la pestaña activa; `animado` lo desliza, si no va directo (inicio, reajustes). */
    function ubicarIndicador(animado) {
      const p = porClave.get(actual);
      if (!p) return;
      const caja = lista.getBoundingClientRect();
      const tab = p.tab.getBoundingClientRect();
      if (!tab.width) return;   // lista oculta: se ubica cuando tenga tamaño (ResizeObserver)
      const transform = `translate(${tab.left - caja.left - lista.clientLeft}px, ${tab.bottom - caja.top - lista.clientTop - GROSOR_SUBRAYADO}px) scaleX(${tab.width})`;
      const primera = indicador.hidden;
      if (primera) { indicador.hidden = false; lista.classList.add('indicador-listo'); }
      if (animado && !primera) {
        indicador.style.transform = transform;
      } else {
        indicador.classList.add('sin-transicion');
        indicador.style.transform = transform;
        void indicador.offsetWidth;   // aplica el cambio antes de reactivar la transición
        indicador.classList.remove('sin-transicion');
      }
    }

    /** El panel entrante se funde; si ya estaba en marcha un fundido (cambio rápido), se reinicia. */
    function entrarPanel(panel) {
      const M = PMHC.movimiento;
      if (M && !M.reducido()) M.reiniciarClase(panel, 'panel-entra');
    }
    pestanas.forEach(p => p.panel.addEventListener('animationend', ev => {
      if (ev.target === p.panel && ev.animationName === 'panel-entra') p.panel.classList.remove('panel-entra');
    }));

    /** Muestra el panel de `clave` y oculta los demás. Devuelve true si cambió de pestaña. */
    function mostrar(clave, origen, foco) {
      const p = porClave.get(clave);
      if (!p) return false;
      const previa = actual;
      pestanas.forEach(q => {
        const activa = q === p;
        q.tab.setAttribute('aria-selected', String(activa));
        q.tab.tabIndex = activa ? 0 : -1;
        q.panel.hidden = !activa;
        if (!activa) q.panel.classList.remove('panel-entra');   // un fundido cortado a medias no deja la clase puesta
      });
      actual = clave;
      if (foco) p.tab.focus();
      if (previa === clave) return false;
      const conMovimiento = previa !== null && origen !== 'inicio';
      ubicarIndicador(conMovimiento);
      if (conMovimiento) entrarPanel(p.panel);
      alCambiar(clave, { previa, origen, nombre: p.tab.textContent.trim() });
      return true;
    }

    /** Cambio pedido por el usuario: además deja una entrada en el historial. */
    function elegir(clave, foco) {
      if (!porClave.has(clave)) return;
      mostrar(clave, 'usuario', foco);
      if (location.hash !== '#' + clave) {
        // En algunos contextos (iframe srcdoc, file:// restringido) pushState puede fallar:
        // la pestaña cambia igual, solo sin entrada en el historial.
        try { history.pushState(null, '', '#' + clave); } catch (e) { /* sin historial */ }
      }
    }

    /** Lleva la interfaz a lo que indica el hash actual. */
    function desdeHash(origen) {
      let id = location.hash.slice(1);
      try { id = decodeURIComponent(id); } catch (e) { /* hash mal codificado: se usa tal cual */ }

      if (porClave.has(id)) { mostrar(id, origen, false); return; }

      const destino = id ? document.getElementById(id) : null;
      const duena = destino && pestanas.find(p => p.panel.contains(destino));
      if (duena) {
        // Si el panel estaba oculto, el navegador no pudo desplazarse al elemento: se hace aquí.
        if (mostrar(duena.clave, origen, false)) {
          destino.scrollIntoView();
          if (destino.matches(ENFOCABLE)) destino.focus({ preventScroll: true });
        }
        return;
      }
      // Sin hash (o uno ajeno a las pestañas): la primera pestaña, salvo que ya haya una activa.
      if (!id || actual == null) mostrar(pestanas[0].clave, origen, false);
    }

    lista.addEventListener('keydown', ev => {
      const i = pestanas.findIndex(p => p.tab === ev.target);
      if (i < 0 || ev.altKey || ev.ctrlKey || ev.metaKey) return;
      const n = pestanas.length;
      const destino = { ArrowRight: (i + 1) % n, ArrowLeft: (i - 1 + n) % n, Home: 0, End: n - 1 }[ev.key];
      if (destino == null) return;
      ev.preventDefault();
      elegir(pestanas[destino].clave, true);
    });
    pestanas.forEach(p => p.tab.addEventListener('click', () => elegir(p.clave, false)));

    // Atrás/adelante: pushState no dispara hashchange, pero volver por el historial
    // dispara popstate (y hashchange si cambia el hash). mostrar() es idempotente.
    window.addEventListener('popstate', () => desdeHash('historial'));
    window.addEventListener('hashchange', () => desdeHash('historial'));

    // Cambia el ancho de la lista o de una pestaña (ventana, tamaño de texto, fuente que termina de cargar): se reubica sin animar.
    if ('ResizeObserver' in window) {
      const observador = new ResizeObserver(() => ubicarIndicador(false));
      observador.observe(lista);
      pestanas.forEach(p => observador.observe(p.tab));
    } else {
      window.addEventListener('resize', () => ubicarIndicador(false));
    }

    desdeHash('inicio');

    return {
      activar: clave => elegir(clave, false),
      actual: () => actual,
    };
  }

  PMHC.navegacion = { crearPestanas };
})(window.PMHC = window.PMHC || {});
