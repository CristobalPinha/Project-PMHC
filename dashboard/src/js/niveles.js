/**
 * Clasificación del riesgo en cuatro niveles por cuartil de la distribución
 * regional de cada año (sección 3.4 del Avance 1). Las comunas sin dato en un
 * año quedan fuera de la distribución y reciben el nivel "sin-dato".
 */
(function (PMHC) {
  'use strict';

  const ETIQUETA = { bajo: 'Bajo', medio: 'Medio', alto: 'Alto', critico: 'Crítico', 'sin-dato': 'Sin dato' };

  function crearClasificador(modelo) {
    const ordenados = {};
    modelo.anios.forEach(anio => {
      ordenados[anio] = modelo.comunas
        .map(c => PMHC.datos.valor(c, anio))
        .filter(Boolean)
        .map(s => s.riesgo)
        .sort((a, b) => a - b);
    });

    /** Nivel de un valor de riesgo dentro de la distribución de su año. */
    return function nivel(valor, anio) {
      const lista = ordenados[anio];
      if (valor == null || !lista || lista.length === 0) return 'sin-dato';
      const idx = lista.findIndex(v => v >= valor);
      const pos = (idx < 0 ? lista.length - 1 : idx) / lista.length;
      if (pos < 0.25) return 'bajo';
      if (pos < 0.5) return 'medio';
      if (pos < 0.75) return 'alto';
      return 'critico';
    };
  }

  PMHC.niveles = { crearClasificador, ETIQUETA };
})(window.PMHC = window.PMHC || {});
