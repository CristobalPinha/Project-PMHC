/**
 * Carga y valida el contrato de datos (esquema pmhc.dashboard/1) incrustado en
 * <script id="pmhc-datos" type="application/json">, y lo indexa para las vistas.
 *
 * Modelo resultante:
 *   anios     ['2017', '2022', '2024']           (strings, en orden)
 *   comunas   [{cut, nombre, rings, porAnio: {'2024': {riesgo, observado, n, ic_inf, ic_sup, baja_precision}}}]
 *   porCut    Map(cut -> comuna)
 *   regional  {'2024': {riesgo, observado, n}}
 *   meta      metadatos del contrato (generado, unidad, avisos, ...)
 */
(function (PMHC) {
  'use strict';

  const ESQUEMA = 'pmhc.dashboard/1';

  class ErrorDatos extends Error {
    constructor(codigo, mensaje) {
      super(mensaje);
      this.name = 'ErrorDatos';
      this.codigo = codigo;
    }
  }

  function leerContrato(idNodo) {
    const nodo = document.getElementById(idNodo);
    const texto = nodo ? nodo.textContent.trim() : '';
    if (!texto || texto.startsWith('/*@@')) {
      throw new ErrorDatos('sin_datos',
        'Este archivo no trae datos incrustados. Genera el dashboard con python -m dashboard.build.');
    }
    try {
      return JSON.parse(texto);
    } catch (e) {
      throw new ErrorDatos('json_invalido', 'Los datos incrustados no son JSON válido.');
    }
  }

  const esProporcion = v => typeof v === 'number' && v >= 0 && v <= 1;

  function validar(c) {
    if (!c || c.esquema !== ESQUEMA) {
      throw new ErrorDatos('esquema',
        `El dashboard espera el esquema ${ESQUEMA} y recibió ${c && c.esquema ? c.esquema : 'otro formato'}.`);
    }
    ['meta', 'comunas', 'series', 'regional'].forEach(k => {
      if (!c[k]) throw new ErrorDatos('incompleto', `Falta la sección "${k}" en los datos.`);
    });
    if (!Array.isArray(c.meta.anios) || c.meta.anios.length === 0) {
      throw new ErrorDatos('incompleto', 'Los datos no declaran años disponibles.');
    }
    if (c.comunas.length === 0) {
      throw new ErrorDatos('incompleto', 'Los datos no incluyen comunas.');
    }
    const sinGeometria = c.comunas.filter(k => !Array.isArray(k.rings) || k.rings.length === 0);
    if (sinGeometria.length) {
      throw new ErrorDatos('geometria', `${sinGeometria.length} comunas no tienen geometría.`);
    }
    const fueraDeRango = c.series.filter(s => !esProporcion(s.riesgo) || !esProporcion(s.observado) || !(s.n > 0));
    if (fueraDeRango.length) {
      throw new ErrorDatos('valores', `${fueraDeRango.length} registros tienen valores fuera de rango.`);
    }
  }

  function indexar(c) {
    const anios = c.meta.anios.map(String);
    const comunas = c.comunas.map(k => ({ cut: k.cut, nombre: k.nombre, rings: k.rings, porAnio: {} }));
    const porCut = new Map(comunas.map(k => [k.cut, k]));
    c.series.forEach(s => {
      const comuna = porCut.get(s.cut);
      if (comuna) comuna.porAnio[String(s.anio)] = s;
    });
    const regional = {};
    c.regional.forEach(r => { regional[String(r.anio)] = r; });
    return { meta: c.meta, anios, comunas, porCut, regional };
  }

  /** Lee, valida e indexa el contrato. Lanza ErrorDatos si algo no cumple. */
  function cargar(idNodo = 'pmhc-datos') {
    const contrato = leerContrato(idNodo);
    validar(contrato);
    return indexar(contrato);
  }

  /** Serie de una comuna en un año, o null si no hubo encuestados. */
  function valor(comuna, anio) {
    return comuna.porAnio[anio] || null;
  }

  PMHC.datos = { cargar, valor, ErrorDatos, ESQUEMA };
})(window.PMHC = window.PMHC || {});
