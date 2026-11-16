/**
 * Clasificación del riesgo en cuatro niveles por cuartil (sección 3.4 del Avance 1).
 *
 * Dos escalas:
 *  - "anual": cuartiles de las comunas en el año elegido (cada nivel agrupa
 *    ~13 de 52 comunas; una comuna puede cambiar de nivel aunque su valor no cambie).
 *  - "fija": cuartiles de todos los pares comuna-año juntos; el color solo
 *    cambia si cambia el valor, así que el mapa muestra la tendencia.
 *
 * Los cortes reproducen la regla original (posición en la lista ordenada /
 * total < 0,25, 0,5, 0,75): un valor queda en "bajo" si es <= al valor que
 * ocupa la posición ceil(0,25·n) - 1, y así sucesivamente.
 */
(function (PMHC) {
  'use strict';

  // La clave interna del cuarto nivel sigue siendo 'critico' (data-nivel y --nivel-critico en los estilos);
  // la etiqueta visible es "Muy alto", para no confundir el cuartil superior de riesgo con la
  // categoría oficial de hacinamiento de 5 o más personas por dormitorio.
  const ORDEN = ['bajo', 'medio', 'alto', 'critico'];
  const ETIQUETA = { bajo: 'Bajo', medio: 'Medio', alto: 'Alto', critico: 'Muy alto', 'sin-dato': 'Sin dato' };

  function cortesDe(valores) {
    const v = [...valores].sort((a, b) => a - b);
    if (v.length === 0) return null;
    return [0.25, 0.5, 0.75].map(q => v[Math.max(0, Math.ceil(q * v.length) - 1)]);
  }

  function crearClasificador(modelo) {
    const valoresAnio = {};
    modelo.anios.forEach(anio => {
      valoresAnio[anio] = modelo.comunas.map(c => PMHC.datos.valor(c, anio)).filter(Boolean).map(s => s.riesgo);
    });
    const cortes = { fija: cortesDe(Object.values(valoresAnio).flat()), anual: {} };
    modelo.anios.forEach(anio => { cortes.anual[anio] = cortesDe(valoresAnio[anio]); });

    const cortesPara = (anio, escala) => (escala === 'fija' ? cortes.fija : cortes.anual[anio]);

    /** Nivel de un valor de riesgo en el año y la escala dados. */
    function nivel(valor, anio, escala = 'anual') {
      const c = cortesPara(anio, escala);
      if (valor == null || !c) return 'sin-dato';
      if (valor <= c[0]) return 'bajo';
      if (valor <= c[1]) return 'medio';
      if (valor <= c[2]) return 'alto';
      return 'critico';
    }

    /** Rangos legibles por nivel para la leyenda: [{nivel, desde, hasta}]. */
    function rangos(anio, escala = 'anual') {
      const c = cortesPara(anio, escala);
      if (!c) return [];
      return ORDEN.map((n, i) => ({ nivel: n, desde: i === 0 ? null : c[i - 1], hasta: i === 3 ? null : c[i] }));
    }

    return { nivel, rangos };
  }

  PMHC.niveles = { crearClasificador, ETIQUETA, ORDEN };
})(window.PMHC = window.PMHC || {});
