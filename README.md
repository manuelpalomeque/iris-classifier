# Clasificación de Especies de Iris con Machine Learning

Proyecto de Machine Learning para la clasificación multiclase de flores del dataset Iris, utilizando diferentes algoritmos de aprendizaje supervisado, optimización de hiperparámetros y evaluación de modelos.

El proyecto incluye una aplicación interactiva desarrollada con Streamlit que permite ingresar las características de una flor y obtener una predicción de su especie.

<p align="center">
  <a href="https://iris-ml-classifier-palomeque.streamlit.app/">
    <strong>🌸 Probar aplicación interactiva</strong>
  </a>
</p>

---

## 1. Demo del proyecto

![Demo1](assets/Demo.gif)


La aplicación permite ingresar las cuatro mediciones de una flor y obtener:

- Especie predicha por el modelo.
- Probabilidades estimadas para cada especie.
- Visualización de resultados.
- Información sobre el algoritmo de clasificación.

**Aplicación desplegada:** [Iris ML Classifier – Streamlit](https://iris-ml-classifier-palomeque.streamlit.app/)

---

## 2. Objetivo del proyecto

El objetivo es desarrollar un sistema de clasificación capaz de identificar una especie de flor Iris a partir de sus características morfológicas.

Se aborda un problema de aprendizaje supervisado multiclase, utilizando un conjunto de datos con tres categorías:

- Iris-setosa
- Iris-versicolor
- Iris-virginica

El desarrollo contempla el ciclo de trabajo de un proyecto de Machine Learning: exploración de datos, preprocesamiento, entrenamiento, comparación de algoritmos, optimización, evaluación, persistencia del modelo y desarrollo de una aplicación para realizar inferencias.

## 3. Dataset

Se utiliza el dataset clásico Iris, que contiene 150 observaciones correspondientes a tres especies de flores.

Cada observación dispone de cuatro características numéricas:

| Variable | Descripción |
|---|---|
| longitud_sepalo | Longitud del sépalo |
| ancho_sepalo | Ancho del sépalo |
| longitud_petalo | Longitud del pétalo |
| ancho_petalo | Ancho del pétalo |

La variable objetivo es `clase`, que identifica la especie de cada flor.

El dataset se encuentra disponible en la carpeta `notebooks/`.

## 4. Análisis exploratorio y preprocesamiento

Se realizó un análisis exploratorio de datos (EDA) para comprender la distribución de las variables, identificar relaciones entre características y estudiar la separación entre las distintas especies.

Entre los análisis realizados se incluyen:

- Distribución de las variables.
- Análisis de correlaciones.
- Detección de posibles valores atípicos.
- Visualización de relaciones entre características.
- Análisis de separabilidad entre clases.

Para el entrenamiento se utilizó una partición de los datos en conjuntos de entrenamiento y prueba, conservando la proporción de las clases mediante estratificación.

El escalado de variables se incorporó dentro de un pipeline de Scikit-learn para evitar filtraciones de información (*data leakage*) durante la validación cruzada.

## 5. Entrenamiento y comparación de modelos

Se evaluaron distintos algoritmos de clasificación supervisada para identificar cuál ofrecía el mejor rendimiento en el problema planteado.

La comparación contempló modelos como:

- Logistic Regression
- K-Nearest Neighbors (KNN)
- Support Vector Machine (SVM)
- Decision Tree
- Random Forest
- Linear Discriminant Analysis (LDA)

Se utilizaron pipelines de Scikit-learn para integrar el preprocesamiento y el clasificador.

El rendimiento se analizó mediante validación cruzada, considerando métricas de clasificación multiclase.

## 6. Optimización de hiperparámetros

Una vez realizada la comparación inicial, se llevó a cabo una búsqueda de hiperparámetros mediante `GridSearchCV`.

Esta técnica permite evaluar diferentes combinaciones de parámetros utilizando validación cruzada y seleccionar la configuración con mejor rendimiento según la métrica definida.

La optimización se realizó sobre los modelos candidatos, buscando mejorar su capacidad predictiva y seleccionar una configuración adecuada para el problema.

## 7. Modelo seleccionado

El modelo seleccionado para la aplicación es **Linear Discriminant Analysis (LDA)**.

La arquitectura final utiliza un pipeline compuesto por:

1. `StandardScaler`: estandarización de las cuatro variables de entrada.
2. `LinearDiscriminantAnalysis`: clasificador discriminante lineal.

### Configuración final

| Componente | Configuración |
|---|---|
| Algoritmo | Linear Discriminant Analysis |
| Solver | `lsqr` |
| Shrinkage | `0.5` |
| Preprocesamiento | StandardScaler |
| Tipo de problema | Clasificación multiclase |
| Número de clases | 3 |
| Número de variables | 4 |

El parámetro `shrinkage` introduce regularización en la estimación de la matriz de covarianza, buscando una estimación más estable.

El modelo entrenado y los artefactos necesarios se guardan para utilizarlos posteriormente durante la inferencia, sin necesidad de volver a entrenar el algoritmo al ejecutar la aplicación.

## 8. Evaluación del modelo

El modelo final se evaluó sobre un conjunto de prueba independiente del proceso de entrenamiento y selección de hiperparámetros.

### Resultados sobre test

| Métrica | Resultado |
|---|---:|
| Accuracy | 93.33% |
| F1 Macro | 93.33% |
| Observaciones de test | 30 |
| Predicciones correctas | 28 |
| Predicciones incorrectas | 2 |

### Rendimiento por clase

| Especie | F1-Score |
|---|---:|
| Iris-setosa | 1.00 |
| Iris-versicolor | 0.90 |
| Iris-virginica | 0.90 |

Los resultados muestran un buen rendimiento general del clasificador. Las principales dificultades se presentan en la diferenciación entre Iris-versicolor e Iris-virginica.

La evaluación también contempla la matriz de confusión y otras métricas por clase para analizar los errores de clasificación.

**Nota:** los resultados de validación cruzada utilizados durante la selección de modelos y los resultados del conjunto de test representan evaluaciones diferentes y deben interpretarse por separado.

## 9. Arquitectura del proyecto

El proyecto está organizado en diferentes módulos para separar el entrenamiento, la persistencia de artefactos, la lógica de predicción y la interfaz de usuario.

```text
iris-classifier/
│
├── app/
│   └── app.py
│
├── assets/
│   ├── setosa.jpg
│   ├── versicolor.jpg
│   └── virginica.jpg
│
├── figures/
│
├── models/
│   ├── iris_lda_pipeline.joblib
│   ├── iris_label_encoder.joblib
│   └── metrics.json
│
├── notebooks/
│   ├── Iris_Clasificacion_Multiclase.ipynb
│   └── iris.csv
│
├── src/
│   ├── __init__.py
│   ├── predict.py
│   └── iris_classifier/
│
├── tests/
│   └── test_predict.py
│
├── .gitignore
├── LICENSE
├── README.md
├── requirements.txt
└── requirements-dev.txt
```

### Componentes principales

- **notebooks/**: desarrollo experimental, análisis exploratorio, entrenamiento y evaluación.
- **src/**: funciones reutilizables para cargar los artefactos y realizar predicciones.
- **models/**: pipeline entrenado, codificador de etiquetas y métricas del modelo.
- **app/**: aplicación interactiva desarrollada con Streamlit.
- **assets/**: imágenes utilizadas en la interfaz.
- **figures/**: visualizaciones y gráficos generados durante el análisis.
- **tests/**: pruebas automatizadas de las funciones de predicción.

## 10. Instalación y ejecución local

### Requisitos previos

- Python instalado.
- Git.

### 1. Clonar el repositorio

```bash
git clone https://github.com/manuelpalomeque/iris-classifier.git
```

### 2. Acceder al proyecto

```bash
cd iris-classifier
```

### 3. Crear un entorno virtual

```bash
python -m venv .venv
```

### 4. Activar el entorno virtual

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Linux / macOS:

```bash
source .venv/bin/activate
```

### 5. Instalar las dependencias

```bash
pip install -r requirements.txt
```

### 6. Ejecutar la aplicación

Desde la raíz del proyecto:

```bash
streamlit run app/app.py
```

La aplicación se abrirá en el navegador local.

## 11. Tecnologías utilizadas

| Tecnología | Uso |
|---|---|
| Python | Lenguaje de programación |
| Pandas | Manipulación y análisis de datos |
| NumPy | Operaciones numéricas |
| Matplotlib / Seaborn | Visualización de datos |
| Scikit-learn | Entrenamiento, preprocesamiento y evaluación de modelos |
| Plotly | Visualizaciones interactivas |
| Joblib | Persistencia de modelos |
| Streamlit | Desarrollo de la aplicación web |
| Pytest | Pruebas automatizadas |

## 12. Limitaciones y posibles mejoras

El proyecto utiliza un dataset pequeño y ampliamente conocido, por lo que los resultados obtenidos no deben interpretarse como una garantía de rendimiento en otros conjuntos de datos o contextos reales.

Como posibles líneas de evolución se consideran:

- Incorporación de tracking de experimentos mediante MLflow.
- Gestión de versiones de modelos y artefactos.
- Monitoreo del rendimiento y detección de cambios en los datos.
- Automatización del proceso de entrenamiento y despliegue.

## 13. Autor

**Jonathan Manuel Palomeque**

Proyecto desarrollado como parte de un portfolio de Machine Learning y Data Science.

- GitHub: [manuelpalomeque](https://github.com/manuelpalomeque)
- Repositorio: [iris-classifier](https://github.com/manuelpalomeque/iris-classifier)
- Aplicación: [Iris ML Classifier](https://iris-ml-classifier-palomeque.streamlit.app/)

## 14. Licencia

Este proyecto se distribuye bajo la licencia MIT. Consultar el archivo [LICENSE](LICENSE) para más información.