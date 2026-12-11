"""Borrador de homologación de categorías del Censo 2024 a los códigos del Censo 2017.

EXPLORATORIO, NO INTEGRADO AL MODELO. Conserva los diccionarios de equivalencias
del módulo ``data_standardization_2017_2024`` (eliminado; sigue en el historial de
git, commit ``e60b642``). Sirve de punto de partida si en el futuro se homologan
las tablas comunales del Censo 2024 con las variables de 2017.

Contiene solo datos (diccionarios), sin lógica.
"""

# Mapeo de códigos: Categorías 2024 -> Códigos 2017
TIPO_VIVIENDA_MAPPING = {
    'Casa': 1,
    'Departamento': 2,
    'Vivienda tradicional indígena (ruka u otras)': 3,
    'Pieza en casa antigua o en conventillo': 4,
    'Mediagua, mejora, vivienda de emergencia, rancho o choza': 5,
    'Móvil (carpa, casa rodante o similar)': 6,
    'Otro tipo de vivienda particular': 7,
}

MATERIAL_TECHO_MAPPING = {
    'Tejas o tejuelas de arcilla, metálicas, de cemento, de madera, asfálticas o plásticas': 1,
    'Losa hormigón': 2,
    'Planchas metálicas de zinc, cobre, etc': 3,
    'Planchas de fibrocemento tipo pizarreño': 4,
    'Fonolita o plancha de fieltro embreado': 5,
    'Paja, coirón, totora o caña': 6,
    'Materiales precarios o de desecho: cartón, sacos, trozos de latas o plásticos, etc': 7,
    'Sin cubierta sólida de techo': 8,
}

ORIGEN_AGUA_MAPPING = {
    'Red pública': 1,
    'Pozo o noria': 2,
    'Camión aljibe': 3,
    'Río, vertiente, estero, canal, lago, agua lluvia, etc.': 4,
}

# Comunas Región Metropolitana
COMUNAS_RM = {
    13101: 'Santiago', 13102: 'Cerrillos', 13103: 'Cerro Navia', 13104: 'Conchalí',
    13105: 'El Bosque', 13106: 'Estación Central', 13107: 'Huechuraba', 13108: 'Independencia',
    13109: 'La Cisterna', 13110: 'La Florida', 13111: 'La Granja', 13112: 'La Pintana',
    13113: 'La Reina', 13114: 'Las Condes', 13115: 'Lo Barnechea', 13116: 'Lo Espejo',
    13117: 'Lo Prado', 13118: 'Macul', 13119: 'Maipú', 13120: 'Ñuñoa',
    13121: 'Pedro Aguirre Cerda', 13122: 'Peñalolén', 13123: 'Providencia', 13124: 'Pudahuel',
    13125: 'Quilicura', 13126: 'Quinta Normal', 13127: 'Recoleta', 13128: 'Renca',
    13129: 'San Joaquín', 13130: 'San Miguel', 13131: 'San Ramón', 13132: 'Vitacura',
    13201: 'Puente Alto', 13202: 'Pirque', 13203: 'San José de Maipo',
    13301: 'Colina', 13302: 'Lampa', 13303: 'Tiltil',
    13401: 'San Bernardo', 13402: 'Buin', 13403: 'Calera de Tango', 13404: 'Paine',
    13501: 'Melipilla', 13502: 'Alhué', 13503: 'Curacaví', 13504: 'María Pinto', 13505: 'San Pedro',
    13601: 'Talagante', 13602: 'El Monte', 13603: 'Isla de Maipo', 13604: 'Padre Hurtado', 13605: 'Peñaflor',
}


# Etiquetas de las categorías de P01 (tipo de vivienda) del Censo 2017, inversas
# del mapeo anterior. La categoría 4 es "Pieza en casa antigua o en conventillo".
ETIQUETAS_P01 = {codigo: nombre for nombre, codigo in TIPO_VIVIENDA_MAPPING.items()}
