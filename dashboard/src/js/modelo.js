/**
 * Sección "Modelo y explicación": dibuja dentro de los contenedores que pone
 * index.html (los títulos y textos explicativos van en el HTML).
 *
 *  - resumen: cifras clave del modelo y una frase de lectura del AUC-ROC.
 *  - desempeno: AUC-ROC de Random Forest y regresión logística en ambos esquemas.
 *  - validacion: cómo baja el AUC-ROC al separar hogares y al predecir el último año.
 *  - roc: curvas ROC con el punto del umbral elegido.
 *  - umbral: control del umbral, matriz de confusión y métricas.
 *  - shap: importancia media |SHAP| (el Censo agregado en una barra, con su detalle).
 *  - dependencia: SHAP medio por tramo de las 5 variables más importantes.
 *  - descriptivo: tasa observada de hacinamiento por categoría.
 *  - correlacion: mapa de calor de la asociación (Spearman, y V de Cramér en los pares con una variable nominal).
 *  - variables: diccionario de variables y configuración del modelo.
 *
 * Cada gráfico tiene role="img" con aria-label, tooltip al pasar el cursor y
 * con el teclado (Tab al gráfico, flechas para recorrer), y una tabla
 * equivalente en "Ver datos". Los gráficos se dibujan al ancho real del
 * contenedor y no se dibujan si está oculto (ancho 0); redibujar() los repone.
 *
 * Movimiento (solo cuando explica algo, nunca en bucle; ver estilos/mov-modelo.css):
 *  - la primera vez que se dibuja cada gráfico: trazo de las curvas ROC, barras que
 *    crecen desde el eje y celdas de la correlación que aparecen; los redibujados por
 *    tema, tamaño de texto o ancho no repiten la entrada;
 *  - umbral: las cifras de la matriz y de las métricas se cuentan hasta el valor nuevo
 *    y el punto de la curva ROC se desplaza; mientras se arrastra el deslizador el punto
 *    sigue al puntero sin retraso;
 *  - selector de variable del descriptivo: fundido cruzado corto del gráfico.
 */
(function (PMHC) {
  'use strict';

  const f = PMHC.formato;
  const M = PMHC.movimiento;
  const MODELOS = ['random_forest', 'regresion_logistica'];
  const CLASE_SERIE = { random_forest: 'serie-1', regresion_logistica: 'serie-2' };
  const LEY_SERIE = { random_forest: 'ley-s1', regresion_logistica: 'ley-s2' };
  const NOMBRE_MODELO = { random_forest: 'Random Forest', regresion_logistica: 'Regresión logística' };
  const UMBRAL_HIPOTESIS = 0.75;
  /** AUC-ROC del Random Forest en la validación cruzada de cinco particiones por hogar (corrida unificada, la cifra de la memoria). */
  const AUC_VALIDACION_CRUZADA_MEMORIA = 0.804;
  const OBJETIVO = 'hh_d_hacina';
  /** Claves de variables del modelo que corresponden a una fila del descriptivo con otra clave. */
  const ALIAS_AVISOS = { ingreso: ['ytotcorh', 'quintil_ingreso'] };
  const AVISO_SHAP = /\bSHAP\b/;
  const AVISO_CORRELACION = /Spearman|correlaci[oó]n/i;
  const TEMAS_AVISO = [AVISO_SHAP, AVISO_CORRELACION];

  // ---- utilidades -------------------------------------------------------------
  /** Crea un elemento HTML. Los textos van siempre como textContent. */
  function h(tag, attrs = {}, ...hijos) {
    const nodo = document.createElement(tag);
    Object.entries(attrs).forEach(([k, v]) => {
      if (v == null || v === false) return;
      if (k === 'class') nodo.className = v;
      else if (k === 'texto') nodo.textContent = v;
      else nodo.setAttribute(k, v === true ? '' : v);
    });
    hijos.flat().forEach(c => { if (c != null) nodo.append(c); });
    return nodo;
  }

  const esc = texto => f.escapar(texto == null ? '' : texto);
  const auc = v => f.decimal(v, 3);
  const conSigno = (v, d = 3) => (v > 0 ? '+' : '') + f.decimal(v, d);
  const limitar = (v, a, b) => Math.max(a, Math.min(b, v));
  const nombreModelo = (datos, clave) => {
    const fila = (datos.desempeno || []).find(d => d.modelo === clave && d.nombre);
    return fila ? fila.nombre : (NOMBRE_MODELO[clave] || clave);
  };

  // ---- movimiento ---------------------------------------------------------------
  const MS_CONTEO = 150;          // cifras al arrastrar o recorrer el deslizador
  const MS_SALTO = 200;           // cifras y punto de la ROC ante un salto (atajos, modelo, teclas de página)
  const SALTO_UMBRAL = 0.03;      // cambio de umbral desde el cual un salto de teclado se desplaza en vez de saltar
  const PASO_BARRA = 25;          // ms de desfase entre barras consecutivas
  const TOPE_DESFASE = 400;       // ms máximos de desfase acumulado
  const PASO_FILA_CORR = 30;      // ms de desfase entre filas de la correlación (máximo 300 en total)
  const TOPE_FILAS_CORR = 300;

  const VENTANA_ENTRADA = 1000;   // ms desde el primer dibujo en que un redibujado retoma la entrada donde iba

  /**
   * Una por gráfico; se llama cada vez que el gráfico se dibuja y devuelve los ms de entrada ya
   * transcurridos: 0 la primera vez; si se redibuja a mitad de la entrada (un cambio de ancho justo
   * al abrir la pestaña o un <details>, por ejemplo), el tiempo desde el primer dibujo, para que la
   * entrada siga donde iba en vez de perderse; y null después, de modo que los redibujados por tema,
   * tamaño de texto o ancho no la repiten.
   */
  function ventanaEntrada() {
    let inicio = null;
    return () => {
      const ahora = performance.now();
      if (inicio === null) { inicio = ahora; return 0; }
      return ahora - inicio < VENTANA_ENTRADA ? ahora - inicio : null;
    };
  }

  /** Quita una propiedad inline de los nodos y el atributo style si queda vacío. */
  function quitarEstilo(nodos, propiedad) {
    nodos.forEach(n => {
      n.style.removeProperty(propiedad);
      if (!n.getAttribute('style')) n.removeAttribute('style');
    });
  }

  /**
   * Espera a que terminen (o se cancelen) las animaciones CSS de un elemento y de sus
   * descendientes. Si el navegador no las informa (sin getAnimations o sin la opción subtree),
   * usa un plazo fijo.
   */
  function alTerminarAnimaciones(nodo, fin, plazo = 1500) {
    const animaciones = typeof nodo.getAnimations === 'function' ? nodo.getAnimations({ subtree: true }) : [];
    if (!animaciones.length) { setTimeout(fin, plazo); return; }
    Promise.allSettled(animaciones.map(a => a.finished)).then(fin);
  }

  /**
   * Entrada de un gráfico recién montado: pone la clase que activa los @keyframes de
   * mov-modelo.css y la quita al terminar, de modo que el DOM final es el mismo que sin
   * animación. Con movimiento reducido no hace nada (se ve el estado final de inmediato).
   * `preparar` fija los desfases por elemento y `limpiar` los retira al terminar. `transcurrido`
   * (ms) adelanta las animaciones: así un redibujado a mitad de la entrada la retoma donde iba.
   */
  function entrar(svg, clase, { preparar, limpiar } = {}, transcurrido = 0) {
    if (!svg || M.reducido()) return;
    if (preparar) preparar(svg);
    svg.classList.add(clase);
    if (transcurrido > 0 && typeof svg.getAnimations === 'function') {
      svg.getAnimations({ subtree: true }).forEach(a => { a.currentTime = transcurrido; });
    }
    alTerminarAnimaciones(svg, () => {
      svg.classList.remove(clase);
      if (!svg.classList.length) svg.removeAttribute('class');
      if (limpiar) limpiar(svg);
    });
  }

  /** Barras (SHAP, dependencia, descriptivo): desfase de 25 ms por barra, con tope; el valor sigue a su barra. */
  const ENTRADA_BARRAS = {
    preparar(svg) {
      svg.querySelectorAll('.barra').forEach((barra, i) => {
        const demora = `${Math.min(i * PASO_BARRA, TOPE_DESFASE)}ms`;
        barra.style.setProperty('--demora', demora);
        const valor = barra.nextElementSibling;
        if (valor && valor.classList.contains('valor')) valor.style.setProperty('--demora', demora);
      });
    },
    limpiar(svg) { quitarEstilo(svg.querySelectorAll('.barra, .valor'), '--demora'); },
  };

  /** Curvas ROC: pathLength=1 normaliza el largo para trazarlas con stroke-dashoffset. */
  const ENTRADA_ROC = {
    preparar(svg) { svg.querySelectorAll('.linea').forEach(p => p.setAttribute('pathLength', '1')); },
    limpiar(svg) { svg.querySelectorAll('.linea').forEach(p => p.removeAttribute('pathLength')); },
  };

  /** Correlación: las celdas (y su cifra) aparecen fila a fila, con un desfase total de 300 ms como máximo. */
  const entradaCeldas = n => ({
    preparar(svg) {
      const paso = n > 1 ? Math.min(PASO_FILA_CORR, TOPE_FILAS_CORR / (n - 1)) : 0;
      svg.querySelectorAll('.celda').forEach((celda, k) => {
        const demora = `${Math.floor(k / n) * paso}ms`;
        celda.style.setProperty('--demora', demora);
        const texto = celda.nextElementSibling;
        if (texto && texto.classList.contains('texto-celda')) texto.style.setProperty('--demora', demora);
      });
    },
    limpiar(svg) { quitarEstilo(svg.querySelectorAll('.celda, .texto-celda'), '--demora'); },
  });

  /**
   * Redibuja el SVG de `cont` con un fundido cruzado corto: una copia estática del dibujo
   * anterior se desvanece (encima, sin foco ni lectura) mientras el nuevo aparece. Si llega
   * otro cambio a mitad del fundido, la copia parte de la opacidad que tenía el dibujo.
   * `cont` necesita la clase fundir-contenedor (position: relative).
   */
  function conFundido(cont, redibujar, activo) {
    const viejo = activo && !M.reducido() ? cont.querySelector(':scope > svg') : null;
    let saliente = null;
    if (viejo) {
      saliente = viejo.cloneNode(true);
      ['tabindex', 'role', 'aria-label', 'class'].forEach(a => saliente.removeAttribute(a));   // sin clases de entrada ni de fundido heredadas
      saliente.setAttribute('aria-hidden', 'true');
      saliente.style.setProperty('--op-inicio', getComputedStyle(viejo).opacity);
    }
    redibujar();
    const nuevo = cont.querySelector(':scope > svg');
    if (!saliente || !nuevo) return;
    saliente.classList.add('fundido-sale');
    nuevo.classList.add('fundido-entra');
    cont.appendChild(saliente);
    const fin = () => {
      saliente.remove();
      nuevo.classList.remove('fundido-entra');
      if (!nuevo.classList.length) nuevo.removeAttribute('class');
    };
    if (typeof saliente.getAnimations !== 'function') { setTimeout(fin, 400); return; }
    Promise.allSettled([...saliente.getAnimations(), ...nuevo.getAnimations()].map(a => a.finished)).then(fin);
  }

  /**
   * Cifra que se cuenta de un valor a otro (PMHC.movimiento.contar, con el elemento como
   * clave: un cambio nuevo cancela el anterior). Sin `ms` cambia de inmediato; el último
   * cuadro muestra exactamente formatear(hasta).
   *
   * Si llega otro cambio a mitad de camino (el deslizador manda uno por cuadro), el conteo
   * nuevo parte del valor que el anterior llevaría ya según el reloj, no del último que se
   * alcanzó a pintar: el primer cuadro de un conteo es p = 0, y si cada cambio cancelara
   * al anterior antes de pintarlo, la cifra se quedaría quieta durante todo el arrastre.
   */
  function cifra(el, formatear, inicial = null) {
    const salida = (M.CURVAS && M.CURVAS.salida) || (t => 1 - Math.pow(1 - t, 3));
    let mostrado = inicial;   // último valor puesto en el texto
    let curso = null;         // conteo en marcha: { t0, desde, hasta, ms }
    const valorAhora = ahora => {
      if (!curso) return mostrado;
      const p = (ahora - curso.t0) / curso.ms;
      return p >= 1 ? curso.hasta : M.mezclar(curso.desde, curso.hasta, salida(p));
    };
    return {
      poner(hasta, ms = 0) {
        const ahora = performance.now();
        const desde = valorAhora(ahora);
        if (ms > 0 && desde != null && hasta != null && desde !== hasta && !M.reducido()) {
          curso = { t0: ahora, desde, hasta, ms };
          M.contar(el, desde, hasta, v => {
            mostrado = Math.abs(v - hasta) < 1e-9 ? hasta : v;
            return formatear(mostrado);
          }, ms);
        } else {
          curso = null;
          mostrado = hasta;
          M.animar({ clave: el, ms: 0, alCuadro: () => { el.textContent = formatear(hasta); } });   // cancela un conteo en curso
        }
      },
    };
  }

  /** Tabla equivalente dentro de <details>. columnas: [{titulo, num}]; filas: arrays de textos. */
  function verDatos(caption, columnas, filas, resumen = 'Ver datos') {
    const tabla = h('table', { class: 'tabla' },
      h('caption', { texto: caption }),
      h('thead', {}, h('tr', {}, columnas.map(c => h('th', { scope: 'col', class: c.num ? 'num' : null, texto: c.titulo })))),
      h('tbody', {}, filas.map(fila => h('tr', {}, fila.map((v, i) => (i === 0
        ? h('th', { scope: 'row', texto: v })
        : h('td', { class: columnas[i].num ? 'num' : null, texto: v })))))));
    return h('details', { class: 'ver-datos' }, h('summary', { texto: resumen }), h('div', { class: 'marco-tabla' }, tabla));
  }

  /** Leyenda: items [{clase, forma: 'linea'|'punto'|'barra'|'ref', texto}]. */
  function leyenda(items) {
    return h('div', { class: 'modelo-leyenda', 'aria-hidden': 'true' },
      items.map(it => h('span', {}, h('i', { class: `ley-${it.forma} ${it.clase || ''}` }), it.texto)));
  }

  function tooltipHtml(titulo, lineas, secundarias = []) {
    return `<div class="tt-titulo">${esc(titulo)}</div>` +
      lineas.map(l => `<div>${l}</div>`).join('') +
      secundarias.map(l => `<div class="tt-sec">${l}</div>`).join('');
  }

  /** `refs` (opcional) recibe, por cada tarjeta, {valor, contexto}: los elementos que luego se actualizan. */
  function tiles(items, clase = '', refs = null) {
    return h('div', { class: `modelo-tiles ${clase}` },
      h('div', { class: 'modelo-tiles-grilla' }, items.map(([etq, val, ctx], i) => {
        const valor = h('p', { class: 'modelo-tile-valor', texto: val });
        const contexto = ctx ? h('p', { class: 'modelo-tile-contexto', texto: ctx }) : null;
        if (refs) refs[i] = { valor, contexto };
        return h('div', { class: 'modelo-tile' }, h('p', { class: 'modelo-tile-etiqueta', texto: etq }), valor, contexto);
      })));
  }

  /**
   * Tooltip con el cursor y con el teclado. El SVG recibe un solo tabindex; las
   * flechas recorren las marcas (con `columnas`, arriba y abajo saltan de fila).
   * items: [{x, y, html, nodos?: [elementos a resaltar], alActivar?(bool)}],
   * con x, y relativos al SVG (punto donde se ancla el tooltip).
   */
  function interactivo(svg, items, tooltip, { columnas = 0 } = {}) {
    let actual = -1;
    const resaltar = (i, si) => {
      const it = items[i];
      if (!it) return;
      (it.nodos || []).forEach(n => n.classList.toggle('activa', si));
      if (it.alActivar) it.alActivar(si);
    };
    const mostrar = (i, x, y) => {
      if (actual !== i) { resaltar(actual, false); actual = i; resaltar(i, true); }
      tooltip.mostrar(items[i].html, x, y);
    };
    const ocultar = () => { resaltar(actual, false); actual = -1; tooltip.ocultar(); };
    const enfocar = i => {
      const caja = svg.getBoundingClientRect();
      mostrar(i, caja.left + items[i].x, caja.top + items[i].y);
    };

    items.forEach((it, i) => {
      (it.hit ? [it.hit] : []).forEach(zona => {
        zona.addEventListener('mouseenter', ev => mostrar(i, ev.clientX, ev.clientY));
        zona.addEventListener('mousemove', ev => tooltip.mover(ev.clientX, ev.clientY));
        zona.addEventListener('mouseleave', ocultar);
      });
    });

    if (!items.length) return { mostrar, ocultar };
    svg.setAttribute('tabindex', '0');
    let foco = 0;
    svg.addEventListener('focus', () => enfocar(foco));
    svg.addEventListener('blur', ocultar);
    svg.addEventListener('keydown', ev => {
      const paso = columnas || 1;
      const mapa = { ArrowRight: foco + 1, ArrowLeft: foco - 1, ArrowDown: foco + paso, ArrowUp: foco - paso, Home: 0, End: items.length - 1 };
      if (ev.key === 'Escape') { ocultar(); return; }
      if (!(ev.key in mapa)) return;
      ev.preventDefault();
      foco = limitar(mapa[ev.key], 0, items.length - 1);
      enfocar(foco);
    });
    return { mostrar, ocultar };
  }

  /**
   * Agrega el SVG al contenedor y recorta con "…" los textos marcados con
   * data-max (ancho máximo en px) que no caben; el texto completo queda en un
   * <title> y, como siempre, en el tooltip y en la tabla "Ver datos".
   */
  function montar(contenedor, svg) {
    contenedor.appendChild(svg);
    svg.querySelectorAll('text[data-max]').forEach(t => {
      const max = parseFloat(t.dataset.max);
      const completo = t.textContent;
      if (!(max > 0) || t.getComputedTextLength() <= max) return;
      let n = completo.length;
      while (n > 1 && t.getComputedTextLength() > max) { n--; t.textContent = completo.slice(0, n).trimEnd() + '…'; }
      const titulo = document.createElementNS('http://www.w3.org/2000/svg', 'title');
      titulo.textContent = completo;
      t.appendChild(titulo);
    });
    return svg;
  }

  /** Ejes AUC-ROC comunes (0,5 = azar a 1,0 = perfecto). */
  const AUC_MIN = 0.5, AUC_MAX = 1;
  const AUC_MARCAS = [0.5, 0.6, 0.7, 0.8, 0.9, 1];

  function dibujarEjeAuc(svg, el, x, arriba, abajo, r) {
    AUC_MARCAS.forEach(v => {
      svg.appendChild(el('line', { x1: x(v), x2: x(v), y1: arriba, y2: abajo, class: v === AUC_MIN ? 'base' : 'rejilla' }));
      svg.appendChild(el('text', { x: x(v), y: abajo + 1.2 * r, 'text-anchor': 'middle', class: 'eje-texto' }, f.decimal(v, 1)));
    });
    svg.appendChild(el('line', { x1: x(UMBRAL_HIPOTESIS), x2: x(UMBRAL_HIPOTESIS), y1: arriba - 0.25 * r, y2: abajo, class: 'referencia' }));
    svg.appendChild(el('text', { x: x(UMBRAL_HIPOTESIS), y: arriba - 0.55 * r, 'text-anchor': 'middle', class: 'texto-ref' }, `Hipótesis ${f.decimal(UMBRAL_HIPOTESIS, 2)}`));
    svg.appendChild(el('text', { x: x(AUC_MIN), y: arriba - 0.55 * r, 'text-anchor': 'start', class: 'texto-ref' }, 'Azar'));
  }

  // ---- vista ---------------------------------------------------------------------
  function crear({ datos, tooltip, hosts }) {
    const G = PMHC.graficos;
    const el = G.el;
    const graficos = [];
    /** Guarda el gráfico para redibujar() y lo dibuja por primera vez (si el contenedor es visible). */
    const registrar = (g, estadoInicial = {}) => { graficos.push(g); g.render(estadoInicial); return g; };

    /** Prepara un host: limpia y devuelve un contenedor de gráfico (div.grafico). */
    function lienzo(attrs = {}) { return h('div', { class: 'grafico', ...attrs }); }
    function preparar(host) {
      if (!host) return null;
      host.classList.add('modelo-vista');
      host.replaceChildren();
      return host;
    }

    // Avisos de datos: los de una variable (mencionan "(clave)" o "clave =") van
    // junto a su descriptivo; los de SHAP y de la correlación, bajo esos gráficos.
    const avisos = datos && Array.isArray(datos.avisos) ? datos.avisos.map(String) : [];
    const escRe = s => String(s).replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
    const avisosDe = v => {
      const claves = [v.clave, ...(ALIAS_AVISOS[v.clave] || [])];
      return avisos.filter(a => claves.some(k => new RegExp(`\\(${escRe(k)}\\)|\\b${escRe(k)} =`).test(a)));
    };
    const listaAvisos = (lista, titulo) => h('div', { class: 'avisos-bloque' },
      titulo ? h('p', { class: 'nota-dato', texto: titulo }) : null,
      h('ul', { class: 'avisos-modelo' }, lista.map(t => h('li', { texto: t }))));

    const desempeno = datos && datos.desempeno ? datos.desempeno : [];
    const buscar = (modelo, esquema) => desempeno.find(d => d.modelo === modelo && d.esquema === esquema);
    const esquemas = [...new Set(desempeno.map(d => d.esquema))];
    const etiquetaEsquema = esq => { const d = desempeno.find(x => x.esquema === esq); return d ? (d.etiqueta_esquema || esq) : esq; };
    const modelosPresentes = MODELOS.filter(m => desempeno.some(d => d.modelo === m) || (datos && datos.roc && datos.roc[m]));
    const anios = datos && datos.prevalencia_anio ? datos.prevalencia_anio.map(p => p.anio).sort() : [];
    const ultimoAnio = anios.length ? anios[anios.length - 1] : null;

    // Estado compartido entre el control del umbral y la curva ROC.
    const estadoUmbral = {
      modelo: 'random_forest',
      umbral: datos && datos.umbral_validacion ? Math.round((datos.umbral_validacion.random_forest || 0.5) * 100) / 100 : 0.5,
    };
    let graficoRoc = null;
    let marcadorRoc = null;   // punto del umbral de la curva ROC dibujada ahora: { mover(estado, ms) }

    // ---- resumen ---------------------------------------------------------------
    function renderResumen() {
      const host = preparar(hosts.resumen);
      if (!host) return;
      const d = datos.datos || {};
      const temporal = buscar('random_forest', 'temporal');
      const aleatorio = buscar('random_forest', 'aleatorio');
      const items = [];
      if (temporal) items.push([`AUC-ROC · ${temporal.etiqueta_esquema || 'esquema temporal'}`, f.decimal(temporal.auc_roc, 2),
        `${temporal.nombre || 'Random Forest'}${anios.length > 1 ? `, entrenado con ${anios.slice(0, -1).join(' y ')}` : ''}`]);
      if (aleatorio) items.push([`AUC-ROC · ${aleatorio.etiqueta_esquema || 'esquema aleatorio'}`, f.decimal(aleatorio.auc_roc, 2),
        `${aleatorio.nombre || 'Random Forest'}, hogares separados entre entrenamiento y prueba`]);
      if (d.personas != null) items.push(['Personas encuestadas', f.entero(d.personas),
        [d.hogares != null ? `${f.entero(d.hogares)} hogares` : null, anios.length ? `CASEN ${anios.join(', ')}` : null].filter(Boolean).join(' · ')]);
      if (d.prevalencia != null) {
        const pa = datos.prevalencia_anio || [];
        const ctx = pa.length > 1
          ? `${f.porcentaje(pa[0].tasa)} en ${pa[0].anio} · ${f.porcentaje(pa[pa.length - 1].tasa)} en ${pa[pa.length - 1].anio}`
          : 'Personas en hogares con hacinamiento';
        items.push(['Prevalencia de hacinamiento', f.porcentaje(d.prevalencia), ctx]);
      }
      host.appendChild(tiles(items));

      const ref = temporal || aleatorio;
      if (ref) {
        const n = Math.round(ref.auc_roc * 100);
        const p = h('p', { class: 'lectura' });
        p.append('Cómo leer el AUC-ROC: en ', h('strong', { texto: `${n} de cada 100` }),
          ` pares de personas, una que vive con hacinamiento y otra que no, el modelo asigna más riesgo a la primera (${ref.nombre || 'Random Forest'}, ${(ref.etiqueta_esquema || '').toLowerCase()}). Con 50 de cada 100 el modelo no sería mejor que el azar.`);
        host.appendChild(p);
      }
    }

    // ---- desempeño ---------------------------------------------------------------
    function renderDesempeno() {
      const host = preparar(hosts.desempeno);
      if (!host || !desempeno.length) return;
      host.appendChild(leyenda([
        ...modelosPresentes.map(m => ({ forma: 'punto', clase: LEY_SERIE[m], texto: nombreModelo(datos, m) })),
        { forma: 'ref', texto: `Umbral de la hipótesis (AUC-ROC ${f.decimal(UMBRAL_HIPOTESIS, 2)})` },
      ]));
      const cont = lienzo();
      host.appendChild(cont);

      registrar(G.crearGrafico(cont, (_, ancho, r) => {
        const filaH = 3.4 * r;
        const m = { izq: 0.5 * r, der: 4.5 * r, arr: 1.6 * r, aba: 2 * r };
        const alto = m.arr + esquemas.length * filaH + m.aba;
        const w = ancho - m.izq - m.der;
        const x = v => m.izq + ((v - AUC_MIN) / (AUC_MAX - AUC_MIN)) * w;
        const desc = esquemas.map(esq => `${etiquetaEsquema(esq)}: ` + modelosPresentes.map(mo => {
          const d = buscar(mo, esq); return d ? `${nombreModelo(datos, mo)} ${auc(d.auc_roc)}` : null;
        }).filter(Boolean).join(', ')).join('; ');
        const svg = el('svg', { width: ancho, height: alto, role: 'img',
          'aria-label': `AUC-ROC en el conjunto de prueba por modelo y esquema de validación. ${desc}. Umbral de la hipótesis ${f.decimal(UMBRAL_HIPOTESIS, 2)}.` });
        dibujarEjeAuc(svg, el, x, m.arr, m.arr + esquemas.length * filaH, r);

        const items = [];
        esquemas.forEach((esq, i) => {
          const y0 = m.arr + i * filaH;
          const yPista = y0 + 2.2 * r;
          svg.appendChild(el('text', { x: x(AUC_MIN) + 0.4 * r, y: y0 + 1.05 * r, class: 'rotulo-fila', 'data-max': ancho - x(AUC_MIN) - 0.6 * r }, etiquetaEsquema(esq)));
          const puntos = [];
          modelosPresentes.forEach((mo, k) => {
            const d = buscar(mo, esq);
            if (!d) return;
            const c = el('circle', { cx: x(d.auc_roc), cy: yPista, r: 5, class: `punto ${CLASE_SERIE[mo]}` });
            svg.appendChild(c);
            puntos.push(c);
            // valor a la derecha, con un punto de color al lado (el texto no lleva el color)
            const yv = yPista + (k === 0 ? -0.1 : 1) * r;
            svg.appendChild(el('circle', { cx: ancho - m.der + 0.9 * r, cy: yv - 0.3 * r, r: 3, class: CLASE_SERIE[mo] }));
            svg.appendChild(el('text', { x: ancho - m.der + 1.4 * r, y: yv, class: 'valor' }, auc(d.auc_roc)));
          });
          const hit = el('rect', { x: 0, y: y0, width: ancho, height: filaH, class: 'hit' });
          svg.appendChild(hit);
          const lineas = modelosPresentes.map(mo => buscar(mo, esq)).filter(Boolean).map(d =>
            `${esc(d.nombre || nombreModelo(datos, d.modelo))}: AUC-ROC <strong>${auc(d.auc_roc)}</strong>`);
          const sec = modelosPresentes.map(mo => buscar(mo, esq)).filter(Boolean).map(d =>
            `${esc(d.nombre || nombreModelo(datos, d.modelo))}: precisión media ${f.decimal(d.average_precision, 3)} · F1 ${f.decimal(d.f1, 2)}`);
          items.push({ x: x(Math.max(...modelosPresentes.map(mo => (buscar(mo, esq) || {}).auc_roc || AUC_MIN))), y: yPista - 0.5 * r,
            html: tooltipHtml(etiquetaEsquema(esq), lineas, sec), nodos: puntos, hit });
        });
        interactivo(svg, items, tooltip);
        montar(cont, svg);
      }));

      host.appendChild(verDatos('Métricas en el conjunto de prueba por modelo y esquema',
        [{ titulo: 'Modelo y esquema' }, { titulo: 'AUC-ROC', num: true }, { titulo: 'Precisión media', num: true },
          { titulo: 'F1', num: true }, { titulo: 'Precisión', num: true }, { titulo: 'Sensibilidad', num: true }],
        esquemas.flatMap(esq => modelosPresentes.map(mo => buscar(mo, esq)).filter(Boolean).map(d => [
          `${d.nombre || nombreModelo(datos, d.modelo)} · ${d.etiqueta_esquema || d.esquema}`,
          auc(d.auc_roc), f.decimal(d.average_precision, 3), f.decimal(d.f1, 3), f.decimal(d.precision, 3), f.decimal(d.recall, 3)]))));

      // Nota E9: el AUC de la partición aleatoria difiere del que informa la memoria (validación cruzada).
      const aleatorioRf = buscar('random_forest', 'aleatorio');
      if (aleatorioRf) {
        host.appendChild(h('p', { class: 'nota-dato', texto: `El AUC-ROC de la partición aleatoria (${auc(aleatorioRf.auc_roc)}) corresponde a una sola partición de prueba. ` +
          `La memoria informa ${f.decimal(AUC_VALIDACION_CRUZADA_MEMORIA, 3)} porque usa validación cruzada de cinco particiones agrupadas por hogar.` }));
      }
    }

    // ---- validación (filtración por hogar) ----------------------------------------
    function renderValidacion() {
      const host = preparar(hosts.validacion);
      const filas = datos.validacion || [];
      if (!host || !filas.length) return;
      const cont = lienzo();
      host.appendChild(cont);

      registrar(G.crearGrafico(cont, (_, ancho, r) => {
        const filaH = 3.2 * r;
        const m = { izq: 0.5 * r, der: 3.5 * r, arr: 1.6 * r, aba: 2 * r };
        const alto = m.arr + filas.length * filaH + m.aba;
        const w = ancho - m.izq - m.der;
        const x = v => m.izq + ((v - AUC_MIN) / (AUC_MAX - AUC_MIN)) * w;
        const svg = el('svg', { width: ancho, height: alto, role: 'img',
          'aria-label': 'AUC-ROC del Random Forest según cómo se evalúa. ' + filas.map(v => `${v.evaluacion}: ${auc(v.auc_roc)}`).join('; ') + '.' });
        dibujarEjeAuc(svg, el, x, m.arr, m.arr + filas.length * filaH, r);

        const items = [];
        filas.forEach((v, i) => {
          const y0 = m.arr + i * filaH;
          const yp = y0 + 2.1 * r;
          svg.appendChild(el('text', { x: x(AUC_MIN) + 0.4 * r, y: y0 + 1.05 * r, class: 'rotulo-fila', 'data-max': ancho - x(AUC_MIN) - 0.6 * r }, v.evaluacion));
          svg.appendChild(el('line', { x1: x(AUC_MIN), x2: x(v.auc_roc), y1: yp, y2: yp, class: 'tallo serie-1' }));
          const c = el('circle', { cx: x(v.auc_roc), cy: yp, r: 5, class: 'punto serie-1' });
          svg.appendChild(c);
          svg.appendChild(el('text', { x: x(v.auc_roc) + 0.75 * r, y: yp, dy: '0.32em', class: 'valor' }, auc(v.auc_roc)));
          const hit = el('rect', { x: 0, y: y0, width: ancho, height: filaH, class: 'hit' });
          svg.appendChild(hit);
          const sec = [];
          if (i > 0) sec.push(`${conSigno(v.auc_roc - filas[i - 1].auc_roc)} frente a «${esc(filas[i - 1].evaluacion)}»`);
          if (v.nota) sec.push(esc(v.nota));
          items.push({ x: x(v.auc_roc), y: yp - 0.5 * r, html: tooltipHtml(v.evaluacion, [`AUC-ROC <strong>${auc(v.auc_roc)}</strong>`], sec), nodos: [c], hit });
        });
        interactivo(svg, items, tooltip);
        montar(cont, svg);
      }));

      // Lectura generada desde los datos.
      const ultimo = filas[filas.length - 1];
      const verbo = (v, i) => (i === 0 ? 'es' : v.auc_roc < filas[i - 1].auc_roc ? 'baja a' : v.auc_roc > filas[i - 1].auc_roc ? 'sube a' : 'se mantiene en');
      const p = h('p', { class: 'lectura' });
      p.append(`AUC-ROC ${filas.slice(0, -1).map((v, i) => `${i ? '' : 'evaluando '}«${v.evaluacion}»: ${auc(v.auc_roc)}`).join('; ')}. `);
      if (filas.length > 1) {
        p.append(`En «${ultimo.evaluacion}» ${verbo(ultimo, filas.length - 1)} `, h('strong', { texto: auc(ultimo.auc_roc) }),
          `, ${ultimo.auc_roc >= UMBRAL_HIPOTESIS ? 'sobre' : 'bajo'} el umbral de ${f.decimal(UMBRAL_HIPOTESIS, 2)} de la hipótesis.`);
      }
      host.appendChild(p);

      host.appendChild(verDatos('AUC-ROC del Random Forest en el conjunto de prueba según la evaluación',
        [{ titulo: 'Evaluación' }, { titulo: 'AUC-ROC', num: true }, { titulo: 'Cambio', num: true }, { titulo: 'Nota' }],
        filas.map((v, i) => [v.evaluacion, auc(v.auc_roc), i ? conSigno(v.auc_roc - filas[i - 1].auc_roc) : 'Referencia', v.nota || ''])));
    }

    // ---- matriz de confusión: utilidades ------------------------------------------
    function filaUmbral(modelo, u) {
      const tabla = (datos.umbrales || {})[modelo] || [];
      let mejor = null;
      tabla.forEach(fila => { if (!mejor || Math.abs(fila.umbral - u) < Math.abs(mejor.umbral - u)) mejor = fila; });
      return mejor;
    }
    function metricas(fila) {
      if (!fila) return null;
      const { vp, fp, fn, vn } = fila;
      const total = vp + fp + fn + vn;
      const precision = vp + fp > 0 ? vp / (vp + fp) : null;
      const recall = vp + fn > 0 ? vp / (vp + fn) : null;
      const f1 = precision != null && recall != null && precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : null;
      const tfp = fp + vn > 0 ? fp / (fp + vn) : null;
      return { vp, fp, fn, vn, total, precision, recall, f1, tfp, marcados: vp + fp };
    }

    // ---- curva ROC ---------------------------------------------------------------------
    function interpolar(xs, ys, x) {
      if (x <= xs[0]) return ys[0];
      for (let i = 1; i < xs.length; i++) {
        if (xs[i] >= x) {
          const dx = xs[i] - xs[i - 1];
          return dx > 0 ? ys[i - 1] + ((x - xs[i - 1]) / dx) * (ys[i] - ys[i - 1]) : ys[i];
        }
      }
      return ys[ys.length - 1];
    }

    function renderRoc() {
      const host = preparar(hosts.roc);
      const roc = datos.roc || {};
      const series = MODELOS.filter(mo => roc[mo] && roc[mo].fpr && roc[mo].fpr.length);
      if (!host || !series.length) return;
      host.appendChild(leyenda([
        ...series.map(mo => ({ forma: 'linea', clase: LEY_SERIE[mo], texto: `${nombreModelo(datos, mo)} · AUC-ROC ${auc(roc[mo].auc)}` })),
        { forma: 'ref', texto: 'Azar' },
      ]));
      const cont = lienzo();
      host.appendChild(cont);

      const primeraVez = ventanaEntrada();
      const etiquetaRoc = (fila, st) => `Curvas ROC en el conjunto de prueba. ${series.map(mo => `${nombreModelo(datos, mo)}: AUC-ROC ${auc(roc[mo].auc)}`).join('; ')}.` +
        (fila ? ` Con umbral ${f.decimal(st.umbral, 2)} (${nombreModelo(datos, st.modelo)}): tasa de falsos positivos ${f.porcentaje(fila.tfp)}, sensibilidad ${f.porcentaje(fila.recall)}.` : '');

      graficoRoc = registrar(G.crearGrafico(cont, (st, ancho, r) => {
        const entra = primeraVez();
        const m = { izq: 3 * r, der: 1 * r, arr: 1.75 * r, aba: 2.75 * r };
        const w = ancho - m.izq - m.der;
        const hp = Math.round(limitar(w * 0.78, 13 * r, 24 * r));
        const alto = m.arr + hp + m.aba;
        const x = v => m.izq + v * w;
        const y = v => m.arr + hp - v * hp;
        const fila = metricas(filaUmbral(st.modelo, st.umbral));
        const svg = el('svg', { width: ancho, height: alto, role: 'img', 'aria-label': etiquetaRoc(fila, st) });

        [0, 0.2, 0.4, 0.6, 0.8, 1].forEach(v => {
          svg.appendChild(el('line', { x1: m.izq, x2: m.izq + w, y1: y(v), y2: y(v), class: v === 0 ? 'base' : 'rejilla' }));
          svg.appendChild(el('text', { x: m.izq - 0.5 * r, y: y(v), dy: '0.32em', 'text-anchor': 'end', class: 'eje-texto' }, f.porcentaje(v, 0)));
        });
        // marcas del eje x espaciadas según el ancho disponible
        const pasoX = w / (3.2 * r) >= 5 ? 0.2 : w / (3.2 * r) >= 4 ? 0.25 : 0.5;
        for (let v = 0; v <= 1 + 1e-9; v += pasoX) {
          svg.appendChild(el('text', { x: x(v), y: m.arr + hp + 1.2 * r, 'text-anchor': v === 0 ? 'start' : v > 0.999 ? 'end' : 'middle', class: 'eje-texto' }, f.porcentaje(v, 0)));
        }
        svg.appendChild(el('line', { x1: x(0), y1: y(0), x2: x(1), y2: y(1), class: 'referencia' }));
        svg.appendChild(el('text', { x: m.izq + w, y: alto - 0.2 * r, 'text-anchor': 'end', class: 'eje-texto' }, 'Tasa de falsos positivos →'));
        svg.appendChild(el('text', { x: m.izq - 0.5 * r - 1.5 * r, y: m.arr - 0.75 * r, class: 'eje-texto' }, '↑ Sensibilidad (verdaderos positivos)'));

        series.forEach(mo => {
          const c = roc[mo];
          svg.appendChild(el('path', { d: c.fpr.map((v, i) => `${i ? 'L' : 'M'}${x(v).toFixed(1)},${y(c.tpr[i]).toFixed(1)}`).join(' '), class: `linea ${CLASE_SERIE[mo]}` }));
        });

        // Punto del umbral elegido: un grupo con su rótulo que se coloca con transform. Al mover el
        // deslizador o cambiar de modelo solo se desplaza (no se redibuja la curva): ver marcadorRoc.
        const anillo = el('circle', { cx: 0, cy: 0, r: 9, class: 'marcador-anillo' });
        const punto = el('circle', { cx: 0, cy: 0, r: 5, class: `punto ${CLASE_SERIE[st.modelo]}` });
        const rotulo = el('text', { y: 1.1 * r, dy: '0.32em', class: 'rotulo' });
        const marcador = el('g', { class: 'marcador-umbral' });
        marcador.append(anillo, punto, rotulo);
        svg.appendChild(marcador);
        let posicion = null;   // dónde se ve ahora, para partir de ahí si llega otro cambio a mitad de camino
        const colocar = (px, py) => { posicion = { x: px, y: py }; marcador.style.transform = `translate(${px}px, ${py}px)`; };
        marcadorRoc = {
          /** Lleva el punto al umbral y modelo de `est`; con ms > 0 se desplaza, con 0 va directo al valor. */
          mover(est, ms = 0) {
            const fl = metricas(filaUmbral(est.modelo, est.umbral));
            svg.setAttribute('aria-label', etiquetaRoc(fl, est));
            if (!fl || fl.tfp == null || fl.recall == null) { marcador.setAttribute('visibility', 'hidden'); return; }
            marcador.removeAttribute('visibility');
            punto.setAttribute('class', `punto ${CLASE_SERIE[est.modelo]}`);
            const px = x(fl.tfp), py = y(fl.recall);
            const izquierda = px > m.izq + w * 0.6;
            rotulo.setAttribute('x', (izquierda ? -1 : 1) * 1.1 * r);
            rotulo.setAttribute('text-anchor', izquierda ? 'end' : 'start');
            rotulo.textContent = `Umbral ${f.decimal(est.umbral, 2)}`;
            const desde = posicion;
            if (ms > 0 && desde) {
              M.animar({ clave: marcador, ms, curva: 'salida',
                alCuadro: p => (p === 1 ? colocar(px, py) : colocar(M.mezclar(desde.x, px, p), M.mezclar(desde.y, py, p))) });
            } else {
              M.animar({ clave: marcador, ms: 0, alCuadro: () => colocar(px, py) });   // cancela un desplazamiento en curso
            }
          },
        };
        marcadorRoc.mover(st, 0);

        // cruz que sigue al cursor: una lectura por serie
        const cruz = el('line', { y1: m.arr, y2: m.arr + hp, class: 'cruz', visibility: 'hidden' });
        svg.appendChild(cruz);
        const puntos = series.map(mo => {
          const c = el('circle', { r: 4, class: `punto ${CLASE_SERIE[mo]}`, visibility: 'hidden', 'pointer-events': 'none' });
          svg.appendChild(c);
          return c;
        });
        const ubicar = v => {
          cruz.setAttribute('x1', x(v)); cruz.setAttribute('x2', x(v));
          cruz.setAttribute('visibility', 'visible');
          series.forEach((mo, k) => {
            puntos[k].setAttribute('cx', x(v));
            puntos[k].setAttribute('cy', y(interpolar(roc[mo].fpr, roc[mo].tpr, v)));
            puntos[k].setAttribute('visibility', 'visible');
          });
        };
        const esconder = () => { cruz.setAttribute('visibility', 'hidden'); puntos.forEach(p => p.setAttribute('visibility', 'hidden')); };
        const html = v => tooltipHtml(`Falsos positivos: ${f.porcentaje(v, 0)}`,
          series.map(mo => `${esc(nombreModelo(datos, mo))}: sensibilidad <strong>${f.porcentaje(interpolar(roc[mo].fpr, roc[mo].tpr, v))}</strong>`),
          ['Tasa de falsos positivos: personas sin hacinamiento marcadas en riesgo']);

        const capa = el('rect', { x: m.izq, y: m.arr, width: w, height: hp, class: 'hit' });
        svg.appendChild(capa);
        capa.addEventListener('mousemove', ev => {
          const v = limitar((ev.clientX - svg.getBoundingClientRect().left - m.izq) / w, 0, 1);
          const vr = Math.round(v * 100) / 100;
          ubicar(vr);
          tooltip.mostrar(html(vr), ev.clientX, ev.clientY);
        });
        capa.addEventListener('mouseleave', () => { esconder(); tooltip.ocultar(); });

        const pasos = Array.from({ length: 21 }, (_, i) => i / 20);
        interactivo(svg, pasos.map(v => ({
          x: x(v), y: y(Math.max(...series.map(mo => interpolar(roc[mo].fpr, roc[mo].tpr, v)))) - 0.4 * r,
          html: html(v), alActivar: si => (si ? ubicar(v) : esconder()),
        })), tooltip);
        montar(cont, svg);
        if (entra !== null) entrar(svg, 'entra-roc', ENTRADA_ROC, entra);
      }), estadoUmbral);

      const filasTabla = [];
      for (let k = 0; k <= 10; k++) {
        const u = k / 10;
        filasTabla.push([f.decimal(u, 1), ...series.flatMap(mo => {
          const mt = metricas(filaUmbral(mo, u));
          return mt ? [f.porcentaje(mt.tfp), f.porcentaje(mt.recall)] : ['Sin dato', 'Sin dato'];
        })]);
      }
      host.appendChild(verDatos(`Tasa de falsos positivos y sensibilidad según el umbral. ${series.map(mo => `${nombreModelo(datos, mo)}: AUC-ROC ${auc(roc[mo].auc)}`).join('; ')}.`,
        [{ titulo: 'Umbral', num: true }, ...series.flatMap(mo => [
          { titulo: `${nombreModelo(datos, mo)} · falsos positivos`, num: true }, { titulo: `${nombreModelo(datos, mo)} · sensibilidad`, num: true }])],
        filasTabla));
    }

    // ---- umbral -----------------------------------------------------------------------
    function renderUmbral() {
      const host = preparar(hosts.umbral);
      const disponibles = MODELOS.filter(mo => datos.umbrales && datos.umbrales[mo] && datos.umbrales[mo].length);
      if (!host || !disponibles.length) return;
      if (!disponibles.includes(estadoUmbral.modelo)) estadoUmbral.modelo = disponibles[0];
      const validacion = datos.umbral_validacion || {};
      const uVal = mo => (validacion[mo] != null ? Math.round(validacion[mo] * 100) / 100 : null);

      // controles
      const idRango = 'modelo-umbral-rango';
      const salida = h('output', { for: idRango, class: 'cifra' });
      const rango = h('input', { type: 'range', id: idRango, min: '0', max: '1', step: '0.01', value: String(estadoUmbral.umbral) });
      const deslizador = h('div', { class: 'umbral-deslizador' },
        h('label', { for: idRango }, h('span', { texto: 'Umbral de decisión' }), salida),
        rango);
      const segmentado = h('div', { class: 'segmentado', role: 'group', 'aria-labelledby': 'modelo-etq-modelo' },
        disponibles.map(mo => h('button', { type: 'button', 'data-valor': mo, texto: nombreModelo(datos, mo) })));
      const grupoModelo = h('div', { class: 'grupo' }, h('span', { class: 'grupo-etiqueta', id: 'modelo-etq-modelo', texto: 'Modelo' }), segmentado);
      const btnMedio = h('button', { type: 'button', class: 'chip-btn', texto: 'Umbral 0,50' });
      const btnVal = h('button', { type: 'button', class: 'chip-btn' });
      host.appendChild(h('div', { class: 'umbral-controles' }, grupoModelo, deslizador, h('div', { class: 'umbral-saltos' }, btnMedio, btnVal)));
      const nTest = datos.datos && datos.datos.n_test;
      host.appendChild(h('p', { class: 'nota-dato', texto: 'Se marca en riesgo a quien tenga una probabilidad predicha mayor o igual al umbral. ' +
        `Cifras del conjunto de prueba${nTest ? ` (${f.entero(nTest)} personas)` : ''}; el umbral de validación es el que maximiza F1 en validación.` }));

      const zonaMatriz = h('div', { class: 'marco-tabla marco-matriz' });
      const zonaMetricas = h('div');
      const lectura = h('p', { class: 'lectura', role: 'status', 'aria-live': 'polite' });
      host.append(zonaMatriz, zonaMetricas, lectura);

      let vista = null;   // matriz y métricas ya construidas, con sus cifras animables
      const fmtEntero = v => f.entero(Math.round(v));
      const fmtPct = p => `${f.porcentaje(p)} del total`;
      const fmtDec = v => (v == null ? 'Sin dato' : f.decimal(v, 2));
      const textoCaption = (modelo, umbral, mt) => `Matriz de confusión de ${nombreModelo(datos, modelo)} en el conjunto de prueba con umbral ${f.decimal(umbral, 2)} (${f.entero(mt.total)} personas)`;
      const textoMarcados = mt => `${f.entero(mt.marcados)} de ${f.entero(mt.total)} personas`;

      /** Construye la matriz y las métricas una sola vez; después solo cambian sus cifras (ver refrescar). */
      function construir(mt, modelo, umbral) {
        const celdas = {};
        const celda = (clave, nombre, acierto) => {
          const valor = h('span', { class: 'mc-valor', texto: fmtEntero(mt[clave]) });
          const pct = h('span', { class: 'mc-pct', texto: fmtPct(mt[clave] / mt.total) });
          celdas[clave] = { valor: cifra(valor, fmtEntero, mt[clave]), pct: cifra(pct, fmtPct, mt[clave] / mt.total) };
          return h('td', { class: acierto ? 'acierto' : null }, h('span', { class: 'mc-nombre', texto: nombre }), valor, pct);
        };
        const caption = h('caption', { class: 'sr-only', texto: textoCaption(modelo, umbral, mt) });
        zonaMatriz.replaceChildren(h('table', { class: 'tabla matriz' },
          caption,
          h('thead', {}, h('tr', {},
            h('th', { scope: 'col', class: 'col-fila' }, h('span', { class: 'sr-only', texto: 'Situación real' })),
            h('th', { scope: 'col', texto: 'Marcado en riesgo' }),
            h('th', { scope: 'col', texto: 'No marcado' }))),
          h('tbody', {},
            h('tr', {}, h('th', { scope: 'row', texto: 'Con hacinamiento' }),
              celda('vp', 'Verdaderos positivos', true), celda('fn', 'Falsos negativos', false)),
            h('tr', {}, h('th', { scope: 'row', texto: 'Sin hacinamiento' }),
              celda('fp', 'Falsos positivos', false), celda('vn', 'Verdaderos negativos', true)))));

        const refs = [];
        zonaMetricas.replaceChildren(tiles([
          ['Precisión', fmtDec(mt.precision), 'De los marcados, cuántos tienen hacinamiento'],
          ['Sensibilidad', fmtDec(mt.recall), 'De los con hacinamiento, cuántos se marcan'],
          ['F1', fmtDec(mt.f1), 'Equilibrio entre precisión y sensibilidad'],
          ['Marcados en riesgo', f.porcentaje(mt.marcados / mt.total), textoMarcados(mt)],
        ], 'metricas', refs));
        return {
          caption, celdas,
          precision: cifra(refs[0].valor, fmtDec, mt.precision),
          recall: cifra(refs[1].valor, fmtDec, mt.recall),
          f1: cifra(refs[2].valor, fmtDec, mt.f1),
          marcados: cifra(refs[3].valor, p => f.porcentaje(p), mt.marcados / mt.total),
          contextoMarcados: refs[3].contexto,
        };
      }

      /** Lleva las cifras al umbral y modelo nuevos: se cuentan en `ms` (0 = de inmediato). */
      function refrescar(mt, modelo, umbral, ms) {
        vista.caption.textContent = textoCaption(modelo, umbral, mt);
        ['vp', 'fn', 'fp', 'vn'].forEach(k => {
          vista.celdas[k].valor.poner(mt[k], ms);
          vista.celdas[k].pct.poner(mt[k] / mt.total, ms);
        });
        vista.precision.poner(mt.precision, ms);
        vista.recall.poner(mt.recall, ms);
        vista.f1.poner(mt.f1, ms);
        vista.marcados.poner(mt.marcados / mt.total, ms);
        vista.contextoMarcados.textContent = textoMarcados(mt);   // frase con cifras: cambia de inmediato
      }

      /**
       * `cifras`: ms del conteo de la matriz y las métricas; `marcador`: ms del desplazamiento del punto
       * de la curva ROC. Con 0 cambian de inmediato (carga inicial y arrastre del deslizador).
       */
      function actualizar({ cifras = 0, marcador = 0 } = {}) {
        const { modelo, umbral } = estadoUmbral;
        rango.value = String(umbral);
        salida.textContent = f.decimal(umbral, 2);
        rango.setAttribute('aria-valuetext', f.decimal(umbral, 2));
        segmentado.querySelectorAll('button').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.valor === modelo)));
        const uv = uVal(modelo);
        btnVal.textContent = uv != null ? `Umbral de validación (${f.decimal(uv, 2)})` : 'Umbral de validación';
        btnVal.disabled = uv == null;

        const mt = metricas(filaUmbral(modelo, umbral));
        if (!mt) { vista = null; zonaMatriz.replaceChildren(); zonaMetricas.replaceChildren(); lectura.textContent = ''; return; }
        if (vista) refrescar(mt, modelo, umbral, cifras);
        else vista = construir(mt, modelo, umbral);

        // La frase de lectura (región con aria-live) cambia de inmediato: no se anima.
        lectura.replaceChildren();
        if (mt.marcados === 0) {
          lectura.append(`Con umbral ${f.decimal(umbral, 2)} el modelo no marca a nadie en riesgo.`);
        } else {
          lectura.append(`Con umbral ${f.decimal(umbral, 2)}, de cada 100 personas marcadas en riesgo, `,
            h('strong', { texto: String(Math.round(mt.precision * 100)) }),
            ` viven en un hogar con hacinamiento; el modelo detecta a `,
            h('strong', { texto: String(Math.round(mt.recall * 100)) }),
            ` de cada 100 personas que sí lo tienen.`);
        }
        if (marcadorRoc) marcadorRoc.mover(estadoUmbral, marcador);
      }

      // Arrastrando con el puntero, el punto de la curva ROC va directo al valor: nunca queda detrás del dedo.
      // Un salto (atajos, modelo, Re Pág/Av Pág, Inicio/Fin) sí se desplaza; las flechas (0,01) van directo.
      let arrastrando = false;
      rango.addEventListener('pointerdown', () => { arrastrando = true; });
      ['pointerup', 'pointercancel'].forEach(tipo => document.addEventListener(tipo, () => { arrastrando = false; }, true));
      rango.addEventListener('input', () => {
        const previo = estadoUmbral.umbral;
        estadoUmbral.umbral = Math.round(parseFloat(rango.value) * 100) / 100;
        const salto = !arrastrando && Math.abs(estadoUmbral.umbral - previo) > SALTO_UMBRAL;
        actualizar({ cifras: MS_CONTEO, marcador: salto ? MS_SALTO : 0 });
      });
      segmentado.addEventListener('click', ev => {
        const b = ev.target.closest('button[data-valor]');
        if (b) { estadoUmbral.modelo = b.dataset.valor; actualizar({ cifras: MS_SALTO, marcador: MS_SALTO }); }
      });
      btnMedio.addEventListener('click', () => { estadoUmbral.umbral = 0.5; actualizar({ cifras: MS_SALTO, marcador: MS_SALTO }); });
      btnVal.addEventListener('click', () => {
        const uv = uVal(estadoUmbral.modelo);
        if (uv != null) { estadoUmbral.umbral = uv; actualizar({ cifras: MS_SALTO, marcador: MS_SALTO }); }
      });
      actualizar();
    }

    // ---- barras horizontales con rótulo arriba (SHAP, descriptivo) -----------------
    /**
     * filas: [{etiqueta, valor, html, clase?}]. Dibuja una barra por fila desde 0,
     * con el valor al final de la barra. opciones: {formato, referencia: {valor, texto}, tope}
     */
    function barrasHorizontales(svgAttrs, filas, ancho, r, { formato, referencia, tope, conEje }) {
      const filaH = 2.6 * r;
      const m = { izq: 0.5 * r, der: 4 * r, arr: referencia ? 1.5 * r : 0.25 * r, aba: conEje ? 1.9 * r : 0.25 * r };
      const w = ancho - m.izq - m.der;
      const alto = m.arr + filas.length * filaH + m.aba;
      const maximo = tope || Math.max(...filas.map(fl => fl.valor), referencia ? referencia.valor : 0) || 1;
      const x = v => m.izq + (v / maximo) * w;
      const el = G.el;
      const svg = el('svg', { width: ancho, height: alto, role: 'img', ...svgAttrs });
      const grosor = Math.min(0.8 * r, 14);
      const items = [];
      filas.forEach((fl, i) => {
        const y0 = m.arr + i * filaH;
        svg.appendChild(el('text', { x: m.izq, y: y0 + 0.95 * r, class: 'rotulo-fila', 'data-max': ancho - m.izq - 0.25 * r }, fl.etiqueta));
        const yb = y0 + 1.35 * r;
        const largo = Math.max(1, x(fl.valor) - m.izq);
        // extremo de datos redondeado (4px) y base recta
        const rr = Math.min(4, largo / 2, grosor / 2);
        const d = `M${m.izq},${yb} h${largo - rr} a${rr},${rr} 0 0 1 ${rr},${rr} v${grosor - 2 * rr} a${rr},${rr} 0 0 1 ${-rr},${rr} h${-(largo - rr)} Z`;
        const barra = el('path', { d, class: `barra ${fl.clase || 'serie-1'}` });
        svg.appendChild(barra);
        svg.appendChild(el('text', { x: m.izq + largo + 0.4 * r, y: yb + grosor / 2, dy: '0.32em', class: 'valor' }, formato(fl.valor)));
        const hit = el('rect', { x: 0, y: y0, width: ancho, height: filaH, class: 'hit' });
        items.push({ x: m.izq + largo, y: yb, html: fl.html, nodos: [barra], hit });
      });
      svg.appendChild(el('line', { x1: m.izq, x2: m.izq, y1: m.arr, y2: m.arr + filas.length * filaH, class: 'base' }));
      if (conEje) {
        const eje = G.ejeProporcion(maximo, Math.max(2, Math.min(5, Math.floor(w / (3.5 * r)))));
        eje.marcas.filter(v => v <= maximo + 1e-9).forEach(v => {
          if (v > 0) svg.appendChild(el('line', { x1: x(v), x2: x(v), y1: m.arr, y2: m.arr + filas.length * filaH, class: 'rejilla' }));
          svg.appendChild(el('text', { x: x(v), y: m.arr + filas.length * filaH + 1.25 * r, 'text-anchor': v === 0 ? 'start' : 'middle', class: 'eje-texto' }, f.porcentaje(v, eje.digitos)));
        });
      }
      if (referencia) {
        const xr = x(referencia.valor);
        svg.appendChild(el('line', { x1: xr, x2: xr, y1: m.arr - 0.3 * r, y2: m.arr + filas.length * filaH, class: 'referencia' }));
        const cerca = xr > ancho - 6 * r;
        svg.appendChild(el('text', { x: xr, y: m.arr - 0.6 * r, 'text-anchor': cerca ? 'end' : 'middle', class: 'texto-ref' }, referencia.texto));
      }
      items.forEach(it => svg.appendChild(it.hit));
      interactivo(svg, items, tooltip);
      return svg;
    }

    // ---- importancia SHAP ----------------------------------------------------------
    function renderShap() {
      const host = preparar(hosts.shap);
      const filas = (datos.shap_importancia || []).slice().sort((a, b) => b.importancia - a.importancia);
      if (!host || !filas.length) return;
      const cont = lienzo();
      host.appendChild(cont);
      const formato = v => f.decimal(v, 3);
      const tope = Math.max(...filas.map(fl => fl.importancia));
      const primeraVez = ventanaEntrada();

      registrar(G.crearGrafico(cont, (_, ancho, r) => {
        const entra = primeraVez();
        const svg = montar(cont, barrasHorizontales({
          'aria-label': 'Importancia media |SHAP| del Random Forest por variable, de mayor a menor. ' + filas.map(fl => `${fl.nombre}: ${formato(fl.importancia)}`).join('; ') + '.',
        }, filas.map(fl => ({
          etiqueta: fl.nombre, valor: fl.importancia,
          html: tooltipHtml(fl.nombre, [`Media |SHAP| <strong>${formato(fl.importancia)}</strong>`],
            fl.grupo === 'censo' ? ['Suma de las variables del Censo 2017; detalle bajo el gráfico'] : ['Variable CASEN']),
        })), ancho, r, { formato, tope }));
        if (entra !== null) entrar(svg, 'entra-barras', ENTRADA_BARRAS, entra);
      }));

      const censo = filas.find(fl => fl.grupo === 'censo' && fl.detalle && fl.detalle.length);
      if (censo) {
        const det = h('details', { class: 'ver-datos' }, h('summary', { texto: `Detalle del Censo: ${censo.detalle.length} variables con mayor importancia` }));
        const sub = lienzo();
        det.appendChild(sub);
        host.appendChild(det);
        const detalle = censo.detalle.slice().sort((a, b) => b.importancia - a.importancia);
        // Su primera vez es la primera que se dibuja con el <details> abierto: cerrado, hay navegadores que
        // igual miden su ancho y lo dibujan, pero nadie lo ve y la animación no correría.
        const primeraVezDetalle = ventanaEntrada();
        registrar(G.crearGrafico(sub, (_, ancho, r) => {
          const entra = det.open ? primeraVezDetalle() : null;
          const svg = montar(sub, barrasHorizontales({
            'aria-label': 'Variables del Censo 2017 con mayor importancia media |SHAP|. ' + detalle.map(d => `${d.nombre}: ${formato(d.importancia)}`).join('; ') + '.',
          }, detalle.map(d => ({
            etiqueta: d.nombre, valor: d.importancia,
            html: tooltipHtml(d.nombre, [`Media |SHAP| <strong>${formato(d.importancia)}</strong>`], [`<span class="mono">${esc(d.clave)}</span>`]),
          })), ancho, r, { formato, tope }));
          if (entra !== null) entrar(svg, 'entra-barras', ENTRADA_BARRAS, entra);
        }));
        // los <details> cerrados miden 0: dibujar al abrir
        det.addEventListener('toggle', () => { if (det.open) graficos.forEach(g => g.redibujar()); });
      }

      const avShap = avisos.filter(a => AVISO_SHAP.test(a));
      if (avShap.length) host.appendChild(listaAvisos(avShap));
      host.appendChild(verDatos('Importancia media |SHAP| por variable (Random Forest, muestra del conjunto de prueba)',
        [{ titulo: 'Variable' }, { titulo: 'Media |SHAP|', num: true }, { titulo: 'Fuente' }],
        [...filas.map(fl => [fl.nombre, formato(fl.importancia), fl.grupo === 'censo' ? 'Censo 2017 (suma)' : 'CASEN']),
          ...(censo ? censo.detalle.map(d => [`Censo · ${d.nombre}`, formato(d.importancia), 'Censo 2017']) : [])]));
    }

    // ---- dependencia SHAP (small multiples) ------------------------------------------
    function renderDependencia() {
      const host = preparar(hosts.dependencia);
      const vars = (datos.shap_dependencia || []).filter(v => v.tramos && v.tramos.length);
      if (!host || !vars.length) return;
      host.appendChild(leyenda([
        { forma: 'barra', clase: 'ley-pos', texto: 'Sube el riesgo predicho' },
        { forma: 'barra', clase: 'ley-neg', texto: 'Baja el riesgo predicho' },
      ]));
      const cont = lienzo();
      host.appendChild(cont);
      const maxAbs = Math.max(...vars.flatMap(v => v.tramos.map(t => Math.abs(t.shap_medio)))) || 1;
      const primeraVez = ventanaEntrada();

      registrar(G.crearGrafico(cont, (_, ancho, r) => {
        const el = G.el;
        const entra = primeraVez();
        const grilla = h('div', { class: 'paneles' });
        cont.appendChild(grilla);
        const paneles = vars.map(v => {
          const lz = h('div', { class: 'panel-lienzo' });
          grilla.appendChild(h('div', { class: 'panel' }, h('p', { class: 'panel-titulo', texto: v.nombre }), lz));
          return [v, lz];
        });
        paneles.forEach(([v, lz]) => {
          const wp = lz.clientWidth;
          if (!wp) return;
          const filaH = 2.5 * r;
          const m = { izq: 0.25 * r, der: 0.25 * r, arr: 0.25 * r, aba: 1.6 * r };
          const w = wp - m.izq - m.der;
          const dom = maxAbs * 1.5;
          const x = s => m.izq + w / 2 + (s / dom) * (w / 2);
          const alto = m.arr + v.tramos.length * filaH + m.aba;
          const svg = el('svg', { width: wp, height: alto, role: 'img',
            'aria-label': `SHAP medio por tramo de ${v.nombre}. ` + v.tramos.map(t => `${t.etiqueta}: ${conSigno(t.shap_medio)}`).join('; ') + '.' });
          const grosor = Math.min(0.75 * r, 12);
          const imax = v.tramos.reduce((a, t, i) => (t.shap_medio > v.tramos[a].shap_medio ? i : a), 0);
          const imin = v.tramos.reduce((a, t, i) => (t.shap_medio < v.tramos[a].shap_medio ? i : a), 0);
          const items = [];
          const yFin = m.arr + v.tramos.length * filaH;
          // La línea del cero va primero: así los rótulos (con halo) quedan por encima y se leen completos.
          svg.appendChild(el('line', { x1: x(0), x2: x(0), y1: m.arr, y2: yFin, class: 'cero' }));
          v.tramos.forEach((t, i) => {
            const y0 = m.arr + i * filaH;
            svg.appendChild(el('text', { x: m.izq, y: y0 + 0.95 * r, class: 'rotulo-fila', 'data-max': w }, t.etiqueta));
            const yb = y0 + 1.3 * r;
            const x0 = x(0), x1 = x(t.shap_medio);
            const largo = Math.abs(x1 - x0);
            const pos = t.shap_medio >= 0;
            const rr = Math.min(4, largo / 2, grosor / 2);
            let barra = null;
            if (largo >= 1) {
              const s = pos ? 1 : -1;
              const d = `M${x0},${yb} h${s * (largo - rr)} a${rr},${rr} 0 0 ${pos ? 1 : 0} ${s * rr},${rr} v${grosor - 2 * rr} a${rr},${rr} 0 0 ${pos ? 1 : 0} ${-s * rr},${rr} h${-s * (largo - rr)} Z`;
              barra = el('path', { d, class: `barra ${pos ? 'barra-pos' : 'barra-neg'}` });
              svg.appendChild(barra);
            }
            // rótulos solo en los extremos del panel
            if ((i === imax && t.shap_medio > 0) || (i === imin && t.shap_medio < 0)) {
              svg.appendChild(el('text', { x: x1 + (pos ? 0.35 : -0.35) * r, y: yb + grosor / 2, dy: '0.32em', 'text-anchor': pos ? 'start' : 'end', class: 'valor' }, conSigno(t.shap_medio)));
            }
            const hit = el('rect', { x: 0, y: y0, width: wp, height: filaH, class: 'hit' });
            items.push({ x: x1, y: yb, nodos: barra ? [barra] : [], hit,
              html: tooltipHtml(`${v.nombre}: ${t.etiqueta}`, [`SHAP medio <strong>${conSigno(t.shap_medio)}</strong>`],
                [`${pos ? 'Sube' : 'Baja'} el riesgo predicho`, `${f.entero(t.n)} personas en la muestra`]) });
          });
          svg.appendChild(el('text', { x: x(0), y: yFin + 1.15 * r, 'text-anchor': 'middle', class: 'eje-texto' }, '0'));
          svg.appendChild(el('text', { x: m.izq + w, y: yFin + 1.15 * r, 'text-anchor': 'end', class: 'eje-texto' }, 'más riesgo →'));
          svg.appendChild(el('text', { x: m.izq, y: yFin + 1.15 * r, 'text-anchor': 'start', class: 'eje-texto' }, '← menos'));
          items.forEach(it => svg.appendChild(it.hit));
          interactivo(svg, items, tooltip);
          montar(lz, svg);
          if (entra !== null) entrar(svg, 'entra-barras', ENTRADA_BARRAS, entra);   // las barras parten del cero, hacia cada lado
        });
      }));

      host.appendChild(verDatos('SHAP medio por tramo de valor (Random Forest); positivo sube el riesgo predicho',
        [{ titulo: 'Variable y tramo' }, { titulo: 'SHAP medio', num: true }, { titulo: 'Personas', num: true }],
        vars.flatMap(v => v.tramos.map(t => [`${v.nombre} · ${t.etiqueta}`, conSigno(t.shap_medio), f.entero(t.n)]))));
    }

    // ---- descriptivo ------------------------------------------------------------------
    function renderDescriptivo() {
      const host = preparar(hosts.descriptivo);
      const vars = (datos.descriptivo || []).filter(v => (v.categorias && v.categorias.length) || (v.por_anio && v.por_anio.length));
      if (!host || !vars.length) return;
      const prevGlobal = datos.datos ? datos.datos.prevalencia : null;
      const prevAnio = new Map((datos.prevalencia_anio || []).map(p => [String(p.anio), p.tasa]));
      const estado = { clave: vars[0].clave, anio: null };

      const idSel = 'modelo-descriptivo-variable';
      const select = h('select', { id: idSel }, vars.map(v => h('option', { value: v.clave, texto: v.nombre })));
      const grupoAnio = h('div', { class: 'grupo' });
      host.appendChild(h('div', { class: 'selector-fila' },
        h('div', { class: 'selector' }, h('label', { for: idSel, texto: 'Variable' }), select), grupoAnio));
      const notas = h('div');
      const cont = lienzo();
      cont.classList.add('fundir-contenedor');   // position: relative, para el fundido cruzado al cambiar de variable
      const tabla = h('div');
      host.append(notas, cont, tabla);

      const actual = () => vars.find(v => v.clave === estado.clave) || vars[0];
      const categorias = v => {
        if (v.por_anio && v.por_anio.length) {
          const pa = v.por_anio.find(p => String(p.anio) === String(estado.anio)) || v.por_anio[v.por_anio.length - 1];
          return { cats: pa.categorias || [], anio: pa.anio };
        }
        return { cats: v.categorias || [], anio: null };
      };
      const referencia = anio => {
        const val = anio != null && prevAnio.has(String(anio)) ? prevAnio.get(String(anio)) : prevGlobal;
        if (val == null) return null;
        return { valor: val, texto: anio != null && prevAnio.has(String(anio)) ? `Promedio ${anio}: ${f.porcentaje(val)}` : `Promedio: ${f.porcentaje(val)}` };
      };

      // Se dibuja desde actualizar() (que conoce la variable y el año), no al registrarlo: así la entrada
      // de las barras ocurre en el primer dibujo real y no en uno que se reemplaza en la misma tarea.
      const primeraVez = ventanaEntrada();
      const grafico = G.crearGrafico(cont, (_, ancho, r) => {
        const v = actual();
        const { cats, anio } = categorias(v);
        if (!cats.length) return;
        const entra = primeraVez();
        const ref = referencia(anio);
        const maximo = Math.max(...cats.map(c => c.tasa), ref ? ref.valor : 0);
        const eje = G.ejeProporcion(maximo * 1.05, limitar(Math.floor((ancho - 4.5 * r) / (3.5 * r)), 2, 8));
        const svg = montar(cont, barrasHorizontales({
          'aria-label': `Tasa observada de hacinamiento por categoría de ${v.nombre}${anio != null ? ` en ${anio}` : ''}. ` +
            cats.map(c => `${c.etiqueta}: ${f.porcentaje(c.tasa)}`).join('; ') + (ref ? `. ${ref.texto}.` : '.'),
        }, cats.map(c => ({
          etiqueta: c.etiqueta, valor: c.tasa,
          html: tooltipHtml(c.etiqueta, [`Tasa observada <strong>${f.porcentaje(c.tasa)}</strong>`],
            [`${f.entero(c.n)} personas encuestadas`].concat(ref ? [`${f.puntosConSigno(c.tasa - ref.valor)} frente al promedio`] : [])),
        })), ancho, r, { formato: val => f.porcentaje(val), referencia: ref, tope: eje.tope, conEje: true }));
        if (entra !== null) entrar(svg, 'entra-barras', ENTRADA_BARRAS, entra);
      });
      graficos.push(grafico);

      /** `fundir`: el gráfico anterior se desvanece mientras entra el nuevo (cambio de variable o de año). */
      function actualizar(fundir = false) {
        const v = actual();
        select.value = v.clave;
        // años, si la variable viene separada por año
        grupoAnio.replaceChildren();
        if (v.por_anio && v.por_anio.length) {
          if (!v.por_anio.some(p => String(p.anio) === String(estado.anio))) estado.anio = v.por_anio[v.por_anio.length - 1].anio;
          const seg = h('div', { class: 'segmentado', role: 'group', 'aria-labelledby': 'modelo-etq-desc-anio' },
            v.por_anio.map(p => h('button', { type: 'button', 'data-valor': String(p.anio), 'aria-pressed': String(String(p.anio) === String(estado.anio)), texto: String(p.anio) })));
          seg.addEventListener('click', ev => {
            const b = ev.target.closest('button[data-valor]');
            if (b) { estado.anio = b.dataset.valor; actualizar(true); seg.isConnected && grupoAnio.querySelector(`button[data-valor="${b.dataset.valor}"]`).focus(); }
          });
          grupoAnio.append(h('span', { class: 'grupo-etiqueta', id: 'modelo-etq-desc-anio', texto: 'Año CASEN' }), seg);
        }
        // notas y avisos de la variable
        notas.replaceChildren();
        const lista = [v.nota, ...avisosDe(v)].filter(Boolean).filter((t, i, arr) => arr.indexOf(t) === i);
        if (lista.length) notas.appendChild(h('ul', { class: 'avisos-modelo' }, lista.map(t => h('li', { texto: t }))));

        conFundido(cont, () => grafico.render({ clave: v.clave, anio: estado.anio }), fundir);
        const { cats, anio } = categorias(v);
        tabla.replaceChildren(verDatos(`Tasa observada de hacinamiento por categoría de ${v.nombre}${anio != null ? ` en ${anio}` : ', todos los años juntos'}`,
          [{ titulo: 'Categoría' }, { titulo: 'Tasa observada', num: true }, { titulo: 'Personas', num: true }],
          cats.map(c => [c.etiqueta, f.porcentaje(c.tasa), f.entero(c.n)])));
      }
      select.addEventListener('change', () => { estado.clave = select.value; actualizar(true); });
      actualizar();

      // avisos generales: los que no son de una variable ni de SHAP o de la correlación
      const sueltos = avisos.filter(a => !vars.some(v => avisosDe(v).includes(a)) && !TEMAS_AVISO.some(re => re.test(a)));
      if (sueltos.length) host.appendChild(listaAvisos(sueltos, 'Avisos de datos'));
    }

    // ---- correlación --------------------------------------------------------------------
    function claseCorr(v) {
      const a = Math.abs(v);
      if (a < 0.1) return { c: 'c-0', t: 't-0' };
      const paso = a < 0.3 ? 1 : a < 0.5 ? 2 : 3;
      return { c: `${v < 0 ? 'c-n' : 'c-p'}${paso}`, t: `t-${paso}` };
    }

    function renderCorrelacion() {
      const host = preparar(hosts.correlacion);
      const corr = datos.correlacion;
      if (!host || !corr || !corr.matriz || !corr.matriz.length) return;
      const nombres = corr.nombres || corr.claves;
      const n = corr.matriz.length;
      const iClave = (corr.claves || []).indexOf(OBJETIVO);
      const iObj = iClave >= 0 ? iClave : n - 1;   // si no viene la clave, el objetivo va al final
      // Matriz mixta: V de Cramér (0 a 1, sin signo) en los pares con una variable nominal y Spearman en el resto.
      const esMixto = Array.isArray(corr.tipos) && corr.tipos.some(fila => Array.isArray(fila) && fila.includes('v'));
      const esV = (i, j) => esMixto && corr.tipos[i] && corr.tipos[i][j] === 'v';
      const metodo = corr.metodo === 'spearman' ? 'Spearman' : (esMixto ? 'Spearman y V de Cramér' : (corr.metodo || ''));

      const escala = [['c-n3', '−0,5 o menos'], ['c-n2', '−0,5 a −0,3'], ['c-n1', '−0,3 a −0,1'], ['c-0', '−0,1 a 0,1'],
        ['c-p1', '0,1 a 0,3'], ['c-p2', '0,3 a 0,5'], ['c-p3', '0,5 o más']];
      host.appendChild(h('div', { class: 'escala-div', 'aria-hidden': 'true' },
        escala.map(([c, t]) => h('span', {}, h('i', { class: c }), t))));
      if (esMixto) {
        host.appendChild(h('p', { class: 'nota-dato', texto: 'Las celdas con una marca en la esquina son V de Cramér (de 0 a 1, sin signo): se usa cuando una de las dos variables no tiene orden natural, como la tenencia, el tipo de vivienda y la nacionalidad. Las demás celdas son correlaciones de Spearman (de −1 a 1). Los dos tipos de valor no son directamente comparables.' }));
      }
      const cont = lienzo();
      const clave = h('ol', { class: 'clave-corr' });
      host.append(cont, clave);
      const primeraVez = ventanaEntrada();

      registrar(G.crearGrafico(cont, (_, ancho, r) => {
        const el = G.el;
        const entra = primeraVez();
        const largo = ancho >= 38 * r;
        clave.hidden = largo;
        clave.replaceChildren(...(largo ? [] : nombres.map(nm => h('li', { texto: nm }))));
        const etiquetaW = largo ? Math.min(19 * r, ancho * 0.36) : 2.25 * r;
        const celdaMin = 2.6 * r;
        const celda = Math.max(celdaMin, Math.min(3.5 * r, (ancho - etiquetaW - 0.5 * r) / n));
        const cabeza = 1.6 * r;
        const anchoSvg = Math.ceil(etiquetaW + n * celda + 0.5 * r);
        const alto = Math.ceil(cabeza + n * celda + 0.5 * r);
        const svg = el('svg', { width: anchoSvg, height: alto, role: 'img',
          'aria-label': `Mapa de calor de la asociación (${metodo}) entre ${n} variables. Fila de ${nombres[iObj]}: ` +
            nombres.map((nm, j) => (j === iObj ? null : `${nm} ${f.decimal(corr.matriz[iObj][j], 2)}${esV(iObj, j) ? ' (V de Cramér)' : ''}`)).filter(Boolean).join('; ') + '. Todos los valores en la tabla "Ver datos".' });
        const x0 = etiquetaW;
        // encabezados de columna: número de la variable
        for (let j = 0; j < n; j++) {
          svg.appendChild(el('text', { x: x0 + j * celda + celda / 2, y: cabeza - 0.5 * r, 'text-anchor': 'middle', class: 'eje-texto' }, String(j + 1)));
        }
        const items = [];
        for (let i = 0; i < n; i++) {
          const y = cabeza + i * celda;
          const objetivo = i === iObj;
          svg.appendChild(el('text', { x: x0 - 0.5 * r, y: y + celda / 2, dy: '0.32em', 'text-anchor': 'end', class: `rotulo-fila${objetivo ? ' objetivo' : ''}`, ...(largo ? { 'data-max': etiquetaW - 0.75 * r } : {}) },
            largo ? `${i + 1}. ${nombres[i]}` : String(i + 1)));
          for (let j = 0; j < n; j++) {
            const v = corr.matriz[i][j];
            const diag = i === j;
            const k = diag ? { c: 'c-diag', t: 't-diag' } : claseCorr(v);
            const rect = el('rect', { x: x0 + j * celda, y, width: celda, height: celda, class: `celda ${k.c}` });
            svg.appendChild(rect);
            svg.appendChild(el('text', { x: x0 + j * celda + celda / 2, y: y + celda / 2, dy: '0.32em', 'text-anchor': 'middle', class: `texto-celda ${k.t}` },
              diag ? '1' : f.decimal(v, 2)));
            const nodos = [rect];
            if (!diag && esV(i, j)) {
              const m = celda * 0.3, xd = x0 + (j + 1) * celda;
              const marca = el('polygon', { points: `${xd - m},${y} ${xd},${y} ${xd},${y + m}`, class: 'marca-cramer',
                style: 'fill: var(--texto); opacity: 0.6; pointer-events: none' });
              svg.appendChild(marca);
            }
            const lineaTip = diag ? `Correlación de ${esc(metodo)} <strong>${f.decimal(v, 3)}</strong>`
              : esV(i, j) ? `V de Cramér <strong>${f.decimal(v, 3)}</strong> (de 0 a 1, sin signo)`
                : `Correlación de ${esMixto ? 'Spearman' : esc(metodo)} <strong>${f.decimal(v, 3)}</strong>`;
            items.push({ x: x0 + j * celda + celda / 2, y, nodos, hit: rect,
              html: tooltipHtml(`${nombres[i]} y ${nombres[j]}`, [lineaTip]) });
          }
        }
        // resaltar la fila del objetivo
        svg.appendChild(el('rect', { x: x0 - 0.5, y: cabeza + iObj * celda - 0.5, width: n * celda + 1, height: celda + 1, rx: 2, class: 'marco-objetivo' }));
        interactivo(svg, items, tooltip, { columnas: n });
        const marco = h('div', { class: 'desplazable' });
        if (anchoSvg > ancho) { marco.setAttribute('tabindex', '0'); marco.setAttribute('aria-label', 'Mapa de calor, desplazable horizontalmente'); }
        cont.appendChild(marco);
        montar(marco, svg);
        if (entra !== null) entrar(svg, 'entra-celdas', entradaCeldas(n), entra);
      }));

      const avCorr = avisos.filter(a => AVISO_CORRELACION.test(a) && !AVISO_SHAP.test(a));
      if (avCorr.length) host.appendChild(listaAvisos(avCorr));
      host.appendChild(verDatos(`Asociación (${metodo}) entre las variables (fila resaltada: ${nombres[iObj]})${esMixto ? '. Los valores con V son V de Cramér' : ''}`,
        [{ titulo: 'Variable' }, ...nombres.map((nm, j) => ({ titulo: `${j + 1}. ${nm}`, num: true }))],
        nombres.map((nm, i) => [`${i + 1}. ${nm}`, ...corr.matriz[i].map((v, j) => f.decimal(v, 3) + (i !== j && esV(i, j) ? ' V' : ''))])));
    }

    // ---- diccionario de variables --------------------------------------------------------
    function renderVariables() {
      const host = preparar(hosts.variables);
      const vars = datos.variables || [];
      if (!host || !vars.length) return;
      const tabla = h('table', { class: 'tabla tabla-variables' },
        h('caption', { class: 'sr-only', texto: 'Diccionario de variables del modelo' }),
        h('thead', {}, h('tr', {},
          h('th', { scope: 'col', texto: 'Variable' }),
          h('th', { scope: 'col', class: 'col-ocultable', texto: 'Fuente' }),
          h('th', { scope: 'col', class: 'col-ocultable', texto: 'Nivel' }),
          h('th', { scope: 'col', class: 'col-ocultable', texto: 'Tipo' }),
          h('th', { scope: 'col', texto: 'Descripción' }))),
        h('tbody', {}, vars.map(v => h('tr', { class: v.clave === OBJETIVO ? 'objetivo' : null },
          h('th', { scope: 'row' }, v.nombre, h('span', { class: 'clave', texto: v.clave }),
            h('span', { class: 'meta-movil', texto: [v.fuente, v.nivel, v.tipo].filter(Boolean).join(' · ') })),
          h('td', { class: 'col-ocultable', texto: v.fuente || '' }),
          h('td', { class: 'col-ocultable', texto: v.nivel || '' }),
          h('td', { class: 'col-ocultable', texto: v.tipo || '' }),
          h('td', { class: 'desc', texto: v.descripcion || '' })))));
      host.appendChild(h('div', { class: 'marco-tabla' }, tabla));

      // libros de códigos de donde salen las etiquetas de categorías (solo enlaces https)
      const fuentes = (datos.fuentes_etiquetas || []).filter(fe => /^https:\/\//.test(String(fe.url || '')));
      if (fuentes.length) {
        const p = h('p', { class: 'nota-dato' }, 'Etiquetas de categorías tomadas de los libros de códigos CASEN: ');
        fuentes.forEach((fe, i) => {
          if (i) p.append(i === fuentes.length - 1 ? ' y ' : ', ');
          p.append(h('a', { href: fe.url, target: '_blank', rel: 'noopener noreferrer', texto: String(fe.anio) }));
        });
        p.append('.');
        host.appendChild(p);
      }

      const conf = datos.configuracion;
      if (conf) {
        const params = o => Object.entries(o || {}).map(([k, v]) => `${k} = ${typeof v === 'number' ? f.decimal(v, Number.isInteger(v) ? 0 : 2) : v}`).join(' · ');
        const filas = [];
        if (conf.random_forest) filas.push(['Random Forest', params(conf.random_forest)]);
        if (conf.regresion_logistica) filas.push(['Regresión logística', params(conf.regresion_logistica)]);
        if (conf.validacion) filas.push(['Validación', String(conf.validacion)]);
        host.appendChild(verDatos('Configuración del modelo final', [{ titulo: 'Elemento' }, { titulo: 'Parámetros' }], filas, 'Configuración del modelo final'));
      }
    }

    // ---- sin datos ------------------------------------------------------------------------
    function renderSinDatos() {
      Object.entries(hosts).forEach(([nombre, host]) => {
        if (!preparar(host)) return;
        if (nombre === 'resumen') {
          host.appendChild(h('p', { class: 'modelo-aviso', role: 'note' }, 'Datos del modelo no disponibles: corre ', h('span', { class: 'mono', texto: 'python main.py' }), ' para generarlos.'));
        } else {
          host.appendChild(h('p', { class: 'modelo-sin-datos', texto: 'Sin datos del modelo.' }));
        }
      });
    }

    let dibujado = false;
    return {
      render() {
        graficos.length = 0;
        graficoRoc = null;
        marcadorRoc = null;
        tooltip.ocultar();
        if (!datos) { renderSinDatos(); dibujado = true; return; }
        // Cada bloque se dibuja por separado: un dato faltante en uno no impide los demás.
        [renderResumen, renderDesempeno, renderValidacion, renderUmbral, renderRoc, renderShap,
          renderDependencia, renderDescriptivo, renderCorrelacion, renderVariables].forEach(fn => {
          try { fn(); } catch (error) { console.error(`Modelo: no se pudo dibujar (${fn.name})`, error); }
        });
        dibujado = true;
      },
      redibujar() {
        if (!dibujado) return;
        graficos.forEach(g => g.redibujar());
      },
    };
  }

  PMHC.vistas = PMHC.vistas || {};
  PMHC.vistas.modelo = { crear };
})(window.PMHC = window.PMHC || {});
