/**
 * Estado de la vista: año activo y comuna seleccionada. Las vistas se
 * suscriben y se vuelven a dibujar cuando cambia; nadie modifica el estado
 * directamente, solo a través de set().
 */
(function (PMHC) {
  'use strict';

  function crearEstado(inicial) {
    let estado = Object.freeze({ ...inicial });
    const suscriptores = new Set();

    return {
      get: () => estado,
      set(cambios) {
        const previo = estado;
        estado = Object.freeze({ ...estado, ...cambios });
        suscriptores.forEach(fn => fn(estado, previo));
      },
      suscribir(fn) {
        suscriptores.add(fn);
        return () => suscriptores.delete(fn);
      },
    };
  }

  PMHC.crearEstado = crearEstado;
})(window.PMHC = window.PMHC || {});
