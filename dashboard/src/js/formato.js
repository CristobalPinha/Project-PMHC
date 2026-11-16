/**
 * Formato de cifras en convención chilena (coma decimal, punto de miles)
 * y escape de texto para insertar en HTML.
 */
(function (PMHC) {
  'use strict';

  const ENTERO = new Intl.NumberFormat('es-CL', { maximumFractionDigits: 0 });
  const MENOS = '−';

  function decimal(valor, digitos = 2) {
    return valor == null || Number.isNaN(valor) ? 's/d' : valor.toFixed(digitos).replace('.', ',').replace('-', MENOS);
  }

  /** 0.2051 -> "20,5%"; null/undefined -> "s/d". */
  function porcentaje(valor, digitos = 1) {
    return valor == null ? 's/d' : decimal(valor * 100, digitos) + '%';
  }

  /** Diferencia entre dos proporciones en puntos porcentuales, sin signo. */
  function puntos(delta, digitos = 1) {
    return decimal(Math.abs(delta) * 100, digitos) + ' pts';
  }

  /** Diferencia con signo explícito: "+1,2 pts", "−3,5 pts", "0,0 pts". */
  function puntosConSigno(delta, digitos = 1) {
    const texto = puntos(delta, digitos);
    if (Math.abs(delta * 100) < Math.pow(10, -digitos) / 2) return texto;
    return (delta > 0 ? '+' : MENOS) + texto;
  }

  function entero(valor) {
    return valor == null ? 's/d' : ENTERO.format(valor);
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

  PMHC.formato = { decimal, porcentaje, puntos, puntosConSigno, entero, flecha, escapar };
})(window.PMHC = window.PMHC || {});
