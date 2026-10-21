/**
 * Preferencias del lector: tema (sistema, claro u oscuro) y tamaño del texto.
 * Se guardan en localStorage cuando está disponible; si no, la página funciona
 * igual con los valores por defecto. El <head> aplica lo guardado antes de
 * pintar, y este módulo conecta los controles.
 */
(function (PMHC) {
  'use strict';

  const CLAVE = 'pmhc.preferencias';
  const PASOS_TEXTO = [0.9, 1, 1.15, 1.3];
  const raiz = document.documentElement;

  function leer() {
    try { return JSON.parse(localStorage.getItem(CLAVE) || '{}') || {}; } catch (e) { return {}; }
  }
  function guardar(prefs) {
    try { localStorage.setItem(CLAVE, JSON.stringify(prefs)); } catch (e) { /* almacenamiento no disponible */ }
  }

  function aplicarTema(tema) {
    if (tema === 'claro') raiz.dataset.theme = 'light';
    else if (tema === 'oscuro') raiz.dataset.theme = 'dark';
    else delete raiz.dataset.theme;
  }

  function aplicarTexto(paso) {
    raiz.style.fontSize = paso === 1 ? '' : (paso * 100) + '%';
  }

  /**
   * Conecta los controles. `alCambiar` se llama después de cada cambio, para
   * que los gráficos que dependen del tamaño del texto se vuelvan a dibujar.
   */
  function iniciar({ grupoTema, botonMenos, botonMas, indicador, alCambiar = () => {} }) {
    const prefs = { tema: 'sistema', texto: 1, ...leer() };
    if (!PASOS_TEXTO.includes(prefs.texto)) prefs.texto = 1;

    function sincronizar() {
      grupoTema.querySelectorAll('button').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.valor === prefs.tema)));
      const i = PASOS_TEXTO.indexOf(prefs.texto);
      botonMenos.disabled = i <= 0;
      botonMas.disabled = i >= PASOS_TEXTO.length - 1;
      indicador.textContent = Math.round(prefs.texto * 100) + '%';
    }

    function cambiar(cambios) {
      Object.assign(prefs, cambios);
      aplicarTema(prefs.tema);
      aplicarTexto(prefs.texto);
      guardar(prefs);
      sincronizar();
      alCambiar(prefs);
    }

    grupoTema.querySelectorAll('button').forEach(b => b.addEventListener('click', () => cambiar({ tema: b.dataset.valor })));
    const mover = d => {
      const i = PASOS_TEXTO.indexOf(prefs.texto) + d;
      if (i >= 0 && i < PASOS_TEXTO.length) cambiar({ texto: PASOS_TEXTO[i] });
    };
    botonMenos.addEventListener('click', () => mover(-1));
    botonMas.addEventListener('click', () => mover(1));

    // Si el tema sigue al sistema, avisar cuando el sistema cambie.
    const medio = window.matchMedia ? window.matchMedia('(prefers-color-scheme: dark)') : null;
    if (medio && medio.addEventListener) medio.addEventListener('change', () => { if (prefs.tema === 'sistema') alCambiar(prefs); });

    aplicarTema(prefs.tema);
    aplicarTexto(prefs.texto);
    sincronizar();
    return prefs;
  }

  PMHC.preferencias = { iniciar, PASOS_TEXTO };
})(window.PMHC = window.PMHC || {});
