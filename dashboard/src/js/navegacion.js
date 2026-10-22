/**
 * Pestañas del dashboard con el patrón ARIA "tabs" (activación automática):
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
 */
(function (PMHC) {
  'use strict';

  const ENFOCABLE = 'a[href], button, input, select, textarea, [tabindex]';

  function crearPestanas({ lista, alCambiar = () => {} }) {
    const pestanas = Array.from(lista.querySelectorAll('[role="tab"]')).map(tab => ({
      clave: tab.dataset.pestana,
      tab,
      panel: document.getElementById(tab.getAttribute('aria-controls')),
    }));
    const porClave = new Map(pestanas.map(p => [p.clave, p]));
    let actual = null;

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
      });
      actual = clave;
      if (foco) p.tab.focus();
      if (previa === clave) return false;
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

    desdeHash('inicio');

    return {
      activar: clave => elegir(clave, false),
      actual: () => actual,
    };
  }

  PMHC.navegacion = { crearPestanas };
})(window.PMHC = window.PMHC || {});
