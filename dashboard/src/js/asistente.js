/**
 * Asistente del tablero (minichat). Descartado del alcance del proyecto tras
 * una evaluación del equipo; se conserva como módulo opcional (build con
 * --con-asistente). Solo funciona cuando la página se abre dentro de Claude
 * (window.claude.use('sample')); en el HTML local queda desactivado.
 */
(function (PMHC) {
  'use strict';

  const MAX_TURNOS_ENVIADOS = 12;

  const COPIA_ERROR = {
    not_granted: 'No autorizaste el uso de Claude en esta página, así que el asistente queda desactivado.',
    sampling_disabled: 'Claude no está disponible para esta cuenta en este momento.',
    rate_limited: 'Demasiadas consultas seguidas. Espera un momento y prueba de nuevo.',
    refused: 'Claude no pudo responder esa pregunta en particular. Prueba reformularla.',
    empty_completion: 'No llegó respuesta. Intenta de nuevo.',
    upstream_error: 'Hubo un problema de conexión con Claude. Intenta de nuevo.',
  };

  function crear({ raiz, modelo, estado, clasificador }) {
    const nivel = (valor, anio) => clasificador.nivel(valor, anio, estado.get().escala);
    const f = PMHC.formato;
    const el = id => raiz.querySelector('#' + id);
    const log = el('chatLog'), vacio = el('chatEmpty'), form = el('chatForm');
    const input = el('chatInput'), enviar = el('chatSend'), sugerencias = el('chatSuggestions');

    let sample = null, listo = false, controlador = null, turnos = [];

    function comunaEnfocada() {
      const { anio, seleccion } = estado.get();
      if (seleccion != null && modelo.porCut.has(seleccion)) return modelo.porCut.get(seleccion);
      return modelo.comunas
        .filter(c => PMHC.datos.valor(c, anio))
        .sort((a, b) => PMHC.datos.valor(b, anio).riesgo - PMHC.datos.valor(a, anio).riesgo)[0];
    }

    // Instrucciones reconstruidas en cada envío para reflejar la comuna y el año enfocados.
    function instrucciones() {
      const { anio } = estado.get();
      const c = comunaEnfocada();
      const ranking = modelo.comunas
        .filter(k => PMHC.datos.valor(k, anio))
        .sort((a, b) => PMHC.datos.valor(b, anio).riesgo - PMHC.datos.valor(a, anio).riesgo);
      const puesto = ranking.findIndex(k => k.cut === c.cut) + 1;
      const reg = modelo.regional[anio];
      const lineas = modelo.anios.map(a => {
        const s = PMHC.datos.valor(c, a);
        if (!s) return `  - ${a}: sin personas encuestadas`;
        return `  - ${a}: riesgo predicho ${f.porcentaje(s.riesgo)} (nivel "${PMHC.niveles.ETIQUETA[nivel(s.riesgo, a)]}"), ` +
          `tasa observada ${f.porcentaje(s.observado)} (IC 95% ${f.porcentaje(s.ic_inf)} a ${f.porcentaje(s.ic_sup)}), ${f.entero(s.n)} personas encuestadas`;
      }).join('\n');
      const ini = PMHC.datos.valor(c, modelo.anios[0]);
      const fin = PMHC.datos.valor(c, modelo.anios[modelo.anios.length - 1]);
      const tendencia = !ini || !fin ? 'sin datos suficientes' : (fin.riesgo < ini.riesgo ? 'a la baja' : (fin.riesgo > ini.riesgo ? 'al alza' : 'estable'));
      const periodo = `${modelo.anios[0]}-${modelo.anios[modelo.anios.length - 1]}`;

      return `Eres el asistente integrado en el tablero de un trabajo de título (UTEM, Chile; proyecto PMHC) sobre predicción de hacinamiento en comunas de la Región Metropolitana. Respondes dentro de un minichat, en español, en 1 a 4 frases por turno, sin markdown ni listas.

TU ÚNICO TEMA es explicar este tablero: qué muestra el mapa, cómo se calculan sus colores y el orden de las comunas, qué significan sus paneles, y comentar con cautela la comuna que el usuario esté viendo. Si preguntan algo fuera de ese alcance (otro tema, algo sin relación con hacinamiento/vivienda/este tablero), dilo brevemente y redirige la conversación al tablero.

CÓMO FUNCIONA EL TABLERO (para explicar correctamente cada parte si preguntan):
- Mapa central: coropletas de las ${modelo.comunas.length} comunas de la RM, coloreadas según su nivel de riesgo de hacinamiento. Hacinamiento: hogares con 2,5 o más personas por dormitorio de uso exclusivo, según el indicador de carencia de hacinamiento de la pobreza multidimensional de CASEN. No es la categoría oficial más grave (5 o más personas por dormitorio): llámalo siempre "hacinamiento", sin adjetivos.
- Filtros sobre el mapa: año (${modelo.anios.join(', ')}) y escala de color.
- Niveles de riesgo: 4 colores de una escala de calor, de amarillo ámbar "Bajo" a rojo oscuro "Muy alto" (en modo oscuro, de café a naranjo claro), por cuartil. Con la escala "Relativa al año" los cuartiles son de las comunas en ese año (una comuna puede cambiar de nivel aunque su valor no cambie); con "Fija entre años" los cortes son de los tres años juntos y el color solo cambia si cambia el valor. Escala activa ahora: ${estado.get().escala === 'fija' ? 'fija entre años' : 'relativa al año'}.
- Indicadores: riesgo predicho y tasa observada de la RM, correlación entre comunas y personas encuestadas.
- Tabla de todas las comunas: ordenable por nombre, riesgo predicho o tasa observada.
- Panel "Comuna seleccionada": evolución ${periodo} de la comuna elegida, con la tasa observada y su intervalo de confianza de 95%.
- Gráficos: evolución regional (predicho y observado) y dispersión predicho frente a observado por comuna.
- DATOS: el color y el orden de las comunas usan el RIESGO PREDICHO: probabilidad promedio que el modelo Random Forest (entrenado con CASEN integrada con Censo 2017) asigna a las personas encuestadas de la comuna, calculada fuera de muestra con validación cruzada de 5 particiones agrupada por hogar y calibrada a la prevalencia real. La TASA OBSERVADA es la proporción real de personas en hogares con hacinamiento en CASEN. Limitaciones que debes mencionar cuando corresponda: son personas sin factor de expansión (cifras indicativas, no estimaciones oficiales comunales), las comunas con menos de ${modelo.meta.n_minimo_confiable} personas encuestadas se marcan con "n bajo" y tienen mayor incertidumbre, el intervalo de confianza no corrige por el diseño muestral de CASEN (la incertidumbre real es mayor), y el modelo no usa el año como variable, por lo que tiende a suavizar la tendencia temporal respecto de lo observado.

COMUNA ACTUALMENTE ENFOCADA EN EL TABLERO (usa estos datos si preguntan por "esta comuna" o por su nombre):
Comuna: ${c.nombre} (código CUT ${c.cut}).
${lineas}
Tendencia ${periodo}: ${tendencia}. Orden ${anio}: puesto ${puesto} de ${ranking.length} (puesto 1 = mayor riesgo). Promedio RM en ${anio}: riesgo predicho ${f.porcentaje(reg && reg.riesgo)}, tasa observada ${f.porcentaje(reg && reg.observado)}.

SOBRE POLÍTICA HABITACIONAL Y PLANES DE GOBIERNO: pueden preguntar si una comuna mejoró o empeoró por seguir planes como el Plan de Emergencia Habitacional (MINVU: meta nacional de 260 mil viviendas del actual gobierno, con metas anuales por región reportadas al Congreso) u otros programas de SUBDERE/SINIM o instrumentos de planificación territorial. NO tienes acceso en vivo a qué comunas participaron en qué programa ni a resultados verificados por comuna: nunca afirmes una relación causal específica ("la comuna X mejoró porque hizo Y") como si fuera un hecho comprobado. En su lugar: (a) puedes comentar la tendencia que SÍ muestra el tablero (subió/bajó/estable) en el riesgo predicho y en la tasa observada; (b) explica en términos generales qué es el plan o programa por el que preguntan; (c) sé explícito en que la participación real de esa comuna en el plan y su efecto causal no están verificados aquí, y remite a la fuente oficial correspondiente (Plan de Emergencia Habitacional en minvu.gob.cl, SINIM de SUBDERE para indicadores comunales, Portal IPT para instrumentos de planificación territorial, o Centro de Estudios MINVU).

Nunca inventes cifras, fechas o nombres de programas específicos que no te haya dado este mensaje. Si no sabes algo con certeza, dilo y sugiere la fuente oficial adecuada en vez de adivinar.`;
    }

    function burbuja(rol, texto, pensando = false) {
      if (vacio) vacio.hidden = true;
      const wrap = document.createElement('div');
      wrap.className = 'chat-msg ' + rol;
      const b = document.createElement('div');
      b.className = 'chat-bubble' + (pensando ? ' thinking' : '');
      b.textContent = texto;
      wrap.appendChild(b);
      log.appendChild(wrap);
      log.scrollTop = log.scrollHeight;
      return { wrap, b };
    }

    function actualizarControles() {
      const ocupado = !!controlador;
      const disponible = listo && !!sample;
      input.disabled = ocupado || !disponible;
      enviar.disabled = ocupado ? false : !disponible;
      enviar.textContent = ocupado ? 'Detener' : 'Enviar';
      enviar.classList.toggle('stop', ocupado);
      sugerencias.querySelectorAll('.chip-btn').forEach(b => { b.disabled = ocupado || !disponible; });
      if (listo && !sample) input.placeholder = 'Asistente no disponible en esta vista.';
    }

    async function preguntar(texto) {
      texto = (texto || '').trim();
      if (!sample || controlador || !texto) return;

      burbuja('user', texto);
      turnos.push({ role: 'user', content: texto });
      if (turnos.length > MAX_TURNOS_ENVIADOS) turnos = turnos.slice(-MAX_TURNOS_ENVIADOS);
      input.value = '';
      controlador = new AbortController();
      actualizarControles();

      const { wrap, b } = burbuja('assistant', 'Pensando…', true);
      try {
        const { text } = await sample([{ role: 'user', content: instrucciones() }, ...turnos], {
          modelTier: 'quick',
          cache: false,
          signal: controlador.signal,
          onText: ({ text: parcial }) => { b.classList.remove('thinking'); b.textContent = parcial; log.scrollTop = log.scrollHeight; },
        });
        b.classList.remove('thinking');
        b.textContent = text;
        turnos.push({ role: 'assistant', content: text });
      } catch (e) {
        b.classList.remove('thinking');
        wrap.classList.add('error');
        b.textContent = e.code === 'cancelled'
          ? (e.text || 'Consulta detenida.')
          : (e.text ? e.text + ' · ' : '') + (COPIA_ERROR[e.code] || 'No se pudo obtener una respuesta ahora mismo.');
      } finally {
        controlador = null;
        actualizarControles();
      }
    }

    form.addEventListener('submit', e => {
      e.preventDefault();
      if (controlador) { controlador.abort(); return; }
      preguntar(input.value);
    });
    sugerencias.querySelectorAll('.chip-btn').forEach(btn => btn.addEventListener('click', () => preguntar(btn.dataset.q)));

    (async function iniciar() {
      try {
        if (window.claude && typeof window.claude.use === 'function') sample = await window.claude.use('sample');
      } catch (e) {
        sample = null;
      }
      listo = true;
      if (!sample && vacio) vacio.textContent = 'El asistente de Claude no está disponible en esta vista (puede requerir abrir la página dentro de Claude).';
      actualizarControles();
    })();

    return { render: actualizarControles };
  }

  PMHC.vistas = PMHC.vistas || {};
  PMHC.vistas.asistente = { crear };
})(window.PMHC = window.PMHC || {});
