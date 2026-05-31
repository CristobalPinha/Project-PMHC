
## 📁 Estructura del Proyecto PMHC (Predictive Models in the Housing Crisis)

```
Project-PMHC/
├── data/
│   ├── output/                       Predicciones, valores SHAP, métricas exportadas
│   ├── processed/                    Datasets limpios, balanceados, normalizados
│   └── raw/                          Microdatos Censo inmutables (CASEN, censo 2000+)
├── models/                           Artefactos serializados (.pkl, .joblib)
├── notebooks/                        Jupyter notebooks explorativos (análisis EDA)
├── reports/
│   ├── figures/                      Gráficos, mapas coropléticos generados
│   └── tables/                       Tablas resumen, métricas de modelos
├── src/
│   ├── __init__.py                   Inicialización del paquete fuente
│   ├── data_cleaning.py              Carga, unión temporal, imputación (KNN/Mediana)
│   ├── explainability.py             Extracción exclusiva de SHAP Values (XAI)
│   ├── features.py                   Ingeniería de variables, balanceo SMOTE
│   ├── models.py                     Entrenamiento Random Forest, Regresión Logística, GridSearchCV
│   └── visualization.py              Mapas coropléticos, rendización geoespacial
├── tests/
│   ├── __init__.py                   Inicialización del módulo de pruebas
│   ├── test_data_cleaning.py         Validación de pipeline de limpieza con pytest
│   ├── test_features.py              Validación de ingeniería de features
│   └── test_models.py                Validación de entrenamiento y predicción
├── .gitignore                        Exclusiones: data/raw, *.pkl, .ipynb_checkpoints
├── environment.yml                   Conda environment con GIS dependencies (GDAL, Fiona)
├── main.py                           Orquestador único: punto de entrada del pipeline completo
└── README.md                         Este archivo
```
