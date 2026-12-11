# src/exploratorio

Trabajo exploratorio que **no se integra al modelo**. Ningún módulo de `src/`, `dashboard/` ni `main.py` importa este paquete (lo verifica `tests/test_arquitectura.py`).

| Archivo | Contenido |
|---|---|
| `censo2024.py` | Consolida las 11 tablas comunales de frecuencias del Censo 2024 (Redatam) en una tabla por comuna. Se ejecuta con `python -m src.exploratorio.censo2024` y escribe `data/processed/censo2024_rm_matrices_comunales.csv`, que nadie lee. |
| `homologacion_borrador.py` | Diccionarios de equivalencias de categorías del Censo 2024 a los códigos del Censo 2017 (tipo de vivienda, material de techo, origen del agua) y etiquetas de P01. Solo datos, sin lógica. |

El modelo usa únicamente CASEN 2017, 2022 y 2024 y el Censo 2017.
