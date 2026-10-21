/**
 * Formato de cifras en convención chilena (coma decimal, punto de miles)
 * y escape de texto para insertar en HTML.
 */
(function (PMHC) {
  'use strict';

  const ENTERO = new Intl.NumberFormat('es-CL', { maximumFractionDigits: 0 });

  function decimal(valor, digitos) {
    return valor.toFixed(digitos).replace('.', ',');
  }

  /** 0.2051 -> "20,5%"; null/undefined -> "—". */
  function porcentaje(valor, digitos = 1) {
    return valor == null ? '—' : decimal(valor * 100, digitos) + '%';
  }

  /** Diferencia entre dos proporciones en puntos porcentuales, sin signo. */
  function puntos(delta, digitos = 1) {
    return decimal(Math.abs(delta) * 100, digitos) + ' pts';
  }

  function entero(valor) {
    return valor == null ? '—' : ENTERO.format(valor);
  }

  function flecha(delta) {
    if (delta < 0) return '↓';
    if (delta > 0) return '↑';
    return '→';
  }

  const ESCAPES = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' };
  function escapar(texto) {
    return String(texto).replace(/[&<>"']/g, ch => ESCAPES[ch]);
  }

  PMHC.formato = { porcentaje, puntos, entero, flecha, escapar };
})(window.PMHC = window.PMHC || {});
