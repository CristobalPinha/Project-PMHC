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
 *   modeloML  sección opcional "modelo" del contrato (desempeño, ROC, umbrales, SHAP,
 *             descriptivos; ver src/exportar_modelo.py), tal cual viene, o null si
 *             falta. Se valida su estructura básica: si viene corrupta, cargar()
 *             lanza ErrorDatos con código 'modelo'.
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
    if (c.modelo != null) validarModelo(c.modelo);
  }

  // ---- sección opcional "modelo" ---------------------------------------------------
  const esNumero = v => typeof v === 'number' && Number.isFinite(v);
  const esObjeto = v => v != null && typeof v === 'object' && !Array.isArray(v);
  const esConteo = v => Number.isInteger(v) && v >= 0;

  function errorModelo(detalle) {
    return new ErrorDatos('modelo',
      `La sección "modelo" de los datos está corrupta: ${detalle}. Vuelve a generarla con python main.py y reconstruye el dashboard.`);
  }

  function listaNoVacia(m, clave) {
    if (!Array.isArray(m[clave]) || m[clave].length === 0) throw errorModelo(`"${clave}" debe ser una lista no vacía`);
    return m[clave];
  }

  /** Estructura básica de contrato.modelo: lo que modelo.js necesita para no dibujar cifras rotas. */
  function validarModelo(m) {
    if (!esObjeto(m)) throw errorModelo('no es un objeto');

    if (!esObjeto(m.datos) || !(m.datos.personas > 0) || !(m.datos.hogares > 0) || !esProporcion(m.datos.prevalencia)) {
      throw errorModelo('"datos" debe traer personas y hogares positivos y una prevalencia entre 0 y 1');
    }

    listaNoVacia(m, 'variables').forEach((v, i) => {
      if (!esObjeto(v) || typeof v.clave !== 'string' || typeof v.nombre !== 'string') throw errorModelo(`la variable ${i + 1} no tiene clave y nombre`);
    });

    listaNoVacia(m, 'desempeno').forEach((d, i) => {
      if (!esObjeto(d) || typeof d.modelo !== 'string' || typeof d.esquema !== 'string' || !esProporcion(d.auc_roc)) {
        throw errorModelo(`la fila ${i + 1} de "desempeno" no tiene modelo, esquema y un AUC-ROC entre 0 y 1`);
      }
    });

    if (!esObjeto(m.roc) || !Object.keys(m.roc).length) throw errorModelo('"roc" debe tener al menos un modelo');
    Object.entries(m.roc).forEach(([nombre, r]) => {
      const ok = esObjeto(r) && Array.isArray(r.fpr) && Array.isArray(r.tpr) && r.fpr.length >= 2
        && r.fpr.length === r.tpr.length && r.fpr.every(esProporcion) && r.tpr.every(esProporcion);
      if (!ok) throw errorModelo(`la curva ROC de "${nombre}" debe tener listas fpr y tpr del mismo largo con valores entre 0 y 1`);
    });

    if (!esObjeto(m.umbrales) || !Object.keys(m.umbrales).length) throw errorModelo('"umbrales" debe tener al menos un modelo');
    Object.entries(m.umbrales).forEach(([nombre, filas]) => {
      const ok = Array.isArray(filas) && filas.length > 0
        && filas.every(f => esObjeto(f) && esProporcion(f.umbral) && ['vp', 'fp', 'fn', 'vn'].every(k => esConteo(f[k])));
      if (!ok) throw errorModelo(`los umbrales de "${nombre}" deben tener umbral entre 0 y 1 y conteos vp, fp, fn y vn enteros`);
    });

    listaNoVacia(m, 'shap_importancia').forEach((s, i) => {
      if (!esObjeto(s) || typeof s.nombre !== 'string' || !esNumero(s.importancia) || s.importancia < 0) {
        throw errorModelo(`la fila ${i + 1} de "shap_importancia" no tiene nombre e importancia no negativa`);
      }
    });

    // Secciones opcionales: si vienen, deben tener la forma esperada.
    ['prevalencia_anio', 'validacion', 'shap_dependencia', 'descriptivo', 'avisos'].forEach(k => {
      if (m[k] != null && !Array.isArray(m[k])) throw errorModelo(`"${k}" debe ser una lista`);
    });
    if (m.correlacion != null) {
      const c = m.correlacion;
      const n = esObjeto(c) && Array.isArray(c.claves) ? c.claves.length : -1;
      const ok = n > 0 && Array.isArray(c.matriz) && c.matriz.length === n
        && c.matriz.every(fila => Array.isArray(fila) && fila.length === n && fila.every(v => v == null || (esNumero(v) && v >= -1 && v <= 1)));
      if (!ok) throw errorModelo('"correlacion" debe traer una matriz cuadrada del tamaño de "claves" con valores entre -1 y 1');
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
    return { meta: c.meta, anios, comunas, porCut, regional, modeloML: c.modelo || null };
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
