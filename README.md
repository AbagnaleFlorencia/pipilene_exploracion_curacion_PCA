# Curación y EDA – Melbourne Housing Market

**Diplomatura en Ciencia de Datos, Aprendizaje Automático y sus Aplicaciones · Edición 2026**  
**Autora:** Abagnale, Florencia

---

## Descripción del proyecto

Pipeline completo de exploración, curación y reducción de dimensionalidad sobre el dataset de ventas de propiedades de Melbourne, Australia ([fuente Kaggle – DanB](https://www.kaggle.com/dansbecker/melbourne-housing-snapshot)). El objetivo es producir una matriz de features lista para modelado predictivo del precio de venta, documentando cada decisión de curación con criterios estadísticos y de dominio.

---

## Dataset

| Atributo | Valor |
|---|---|
| Fuente | `https://cs.famaf.unc.edu.ar/~mteruel/datasets/diplodatos/melb_data.csv` |
| Filas originales | ~13.580 propiedades |
| Columnas originales | 21 |
| Variable objetivo | `Price` (AUD) |
| Período | 2016 – 2017 |

---

## Estructura del proyecto

```
Curacion_EDA_Melbourne_Abagnale.ipynb   ← notebook principal
melbourne_housing_curado.csv            ← dataset de salida
README.md
```

---

## Pipeline de procesamiento

### Ejercicio 1 · Encoding y curación de columnas

**Columnas eliminadas:**

| Columna | Motivo |
|---|---|
| `BuildingArea`, `YearBuilt` | Excluidas en Ej. 1; reincorporadas con imputación en Ej. 2 |
| `Bedroom2` | Correlación con `Rooms` ≈ 0.94; fuente externa redundante |
| `Suburb`, `Address`, `SellerG` | Cardinalidad excesiva (314 / único / 268 categorías) |
| `Propertycount` | Estadística del suburbio, no atributo de la propiedad |
| `CouncilArea` | Cramér's V ≈ 0.92 con `Suburb`; varianza capturada por `Regionname_reduced` |

**Tratamiento de valores inválidos:**

| Variable | Criterio |
|---|---|
| `Bathroom < 1` | Convertido a `NaN` (mínimo físicamente válido: 1 baño) |
| `Landsize < 25 m² o > 400.000 m²` | Convertido a `NaN` (errores de carga o casos extremos) |
| `Distance == 0` | Eliminado (~0.04% de los registros; propiedades CBD sin información útil) |
| `Car > 7` | Convertido a `NaN` (valor implausible para uso residencial) |
| `Price > Q99` | Filtrado antes del PCA para evitar distorsión por valores extremos |

**Tratamiento de variables categóricas:**
- `Date` → descompuesta en `Month` y `Year` mediante `pd.to_datetime(dayfirst=True)`
- `Regionname` → agrupadas categorías con < 100 observaciones bajo la etiqueta `'Victoria'` → `Regionname_reduced`
- One-Hot Encoding aplicado a `Type` y `Regionname_reduced` (3 + N categorías respectivamente)
- `Method`, `Month`, `Year` excluidas del OHE: no aportan varianza explicativa sustancial para la predicción de precio

**Matriz numérica resultante:** variables `Rooms`, `Bathroom`, `Car`, `Price`, `Distance`, `Landsize`, `Postcode`, `Lattitude`, `Longtitude`

**Análisis de correlaciones:** heatmap de Spearman. Hallazgos clave:
- `Rooms`, `Bathroom` y `Car` correlacionados positivamente con `Price` ✓
- `Postcode`, `Lattitude`, `Longtitude` con alta correlación entre sí (trivial)
- `Landsize` con correlación baja con `Price` — atribuido a presencia de outliers

---

### Ejercicio 2 · Imputación con IterativeImputer + KNNRegressor

**Variables reincorporadas:** `YearBuilt` y `BuildingArea`.

**Curación previa a la imputación:**
- `BuildingArea`: filtro `[25 m², Q99]` — valores de 0 m² son errores; por encima del Q99 corresponde a inmuebles comerciales
- `YearBuilt`: filtro `>= 1800` — el dataset contenía un outlier con año de construcción en el siglo XII

**Proceso:**
1. Escalado con `RobustScaler` (robusto a outliers residuales; usa mediana e IQR)
2. `IterativeImputer(estimator=KNeighborsRegressor(n_neighbors=2), max_iter=10, random_state=42)`
3. Desescalado e incorporación a la matriz final

**¿Por qué es necesario escalar?** KNN calcula distancias euclídeas. Sin escalar, `Price` (rango de millones) dominaría la métrica, anulando la influencia de `YearBuilt` o `Bathroom` en la búsqueda de vecinos.

**Validación visual:** gráficos KDE comparativos pre/post imputación confirmaron que la distribución imputada adhiere a la distribución original observada para ambas variables.

---

### Ejercicio 3 · Reducción de dimensionalidad con PCA

- Estandarización con `StandardScaler` antes del PCA (obligatorio: PCA es sensible a escala)
- `n_components = min(20, X.shape[0])`
- **PC1 explica 20,42%** de la varianza; **PC2 explica 15,09%** → acumulado 35,50%
- 8 componentes son suficientes para capturar el 80% de la varianza acumulada
- PC1 y PC2 incorporadas como nuevas features al dataset final
- Variables con mayor peso en PC1: tamaño de la propiedad (`Rooms`, `Bathroom`, `BuildingArea`)

**Scatter plot 2D y 3D interactivo** (Plotly) de las proyecciones coloreadas por `Price`.

---

### Ejercicio 4 · Composición y guardado del dataset final

- Reconstrucción de nombres de columnas: numéricas + OHE (`encoder.get_feature_names_out()`) + imputadas + PC1/PC2
- Guardado como `melbourne_housing_curado.csv`
- Dimensiones finales: **~12.000 filas × ~25 columnas**

---

## Dependencias

```
pandas
numpy
matplotlib
seaborn
scikit-learn
missingno
plotly
scipy
```

Instalación:
```bash
pip install pandas numpy matplotlib seaborn scikit-learn missingno plotly scipy
```

---

## Resultados y conclusiones

- Pipeline reproducible de extremo a extremo con decisiones justificadas estadísticamente
- Uso de Cramér's V para validar eliminación de variables categóricas correlacionadas
- Estrategia de imputación diferenciada según el tipo de variable (regresión lineal para `Bathroom`, KNN multivariado para `Landsize`, `YearBuilt`, `BuildingArea`)
- PCA confirma que la varianza del dataset se distribuye en al menos 8 dimensiones independientes, reflejo de la heterogeneidad del mercado inmobiliario de Melbourne
