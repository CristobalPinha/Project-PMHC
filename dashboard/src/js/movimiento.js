/**
 * Utilidades de movimiento compartidas por las vistas.
 *
 * Criterios del tablero (tesis, uso formal):
 *  - el movimiento explica un cambio de datos o de foco; nunca decora ni se repite solo
 *  - entre 120 y 400 ms, con curva de salida suave, y siempre interrumpible
 *  - en elementos HTML solo transform y opacity; en SVG además fill, stroke y stroke-dashoffset
 *  - con prefers-reduced-motion: reduce no se interpola: se aplica el valor final de inmediato
 */
(function (PMHC) {
  'use strict';

  const consulta = window.matchMedia ? window.matchMedia('(prefers-reduced-motion: reduce)') : null;

  /** true si la persona pidió reducir el movimiento (se consulta cada vez: puede cambiar en la sesión). */
  const reducido = () => !!(consulta && consulta.matches);

  const CURVAS = {
    salida: t => 1 - Math.pow(1 - t, 3),
    suave: t => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2),
    lineal: t => t,
  };

  const activos = new WeakMap();   // objeto clave -> control de la animación en curso

  /**
   * Interpola un progreso de 0 a 1 durante `ms` y llama `alCuadro(p)` en cada cuadro;
   * el último cuadro es exactamente p = 1. Si hay otra animación con la misma `clave`
   * (un elemento, normalmente), la cancela: así responde a la interacción a mitad de camino.
   * Con movimiento reducido llama una sola vez a `alCuadro(1)`.
   * @returns {{cancelar: function}}
   */
  function animar({ clave, ms = 400, curva = 'salida', alCuadro, alTerminar }) {
    if (clave && activos.has(clave)) activos.get(clave).cancelar();
    if (reducido() || ms <= 0) {
      alCuadro(1);
      if (alTerminar) alTerminar();
      return { cancelar() {} };
    }
    const ease = CURVAS[curva] || CURVAS.salida;
    let cancelado = false;
    let inicio = null;
    const control = { cancelar() { cancelado = true; if (clave && activos.get(clave) === control) activos.delete(clave); } };
    if (clave) activos.set(clave, control);
    requestAnimationFrame(function paso(t) {
      if (cancelado) return;
      if (inicio === null) inicio = t;
      const p = Math.min((t - inicio) / ms, 1);
      alCuadro(ease(p));
      if (p < 1) { requestAnimationFrame(paso); return; }
      if (clave && activos.get(clave) === control) activos.delete(clave);
      if (alTerminar) alTerminar();
    });
    return control;
  }

  /** Lleva el texto de `el` de `desde` a `hasta` (números); `formatear` produce el texto de cada valor. */
  function contar(el, desde, hasta, formatear, ms = 400) {
    if (desde == null || hasta == null || desde === hasta) {
      if (el) el.textContent = formatear(hasta);
      return;
    }
    animar({ clave: el, ms, alCuadro: p => { el.textContent = formatear(desde + (hasta - desde) * p); } });
  }

  /** Interpolación lineal entre dos números. */
  const mezclar = (a, b, p) => a + (b - a) * p;

  /** Reinicia una animación CSS de entrada: quita la clase, fuerza un reflujo y la vuelve a poner. */
  function reiniciarClase(el, clase) {
    el.classList.remove(clase);
    void el.getBoundingClientRect();
    el.classList.add(clase);
  }

  PMHC.movimiento = { reducido, animar, contar, mezclar, reiniciarClase, CURVAS };
})(window.PMHC = window.PMHC || {});
