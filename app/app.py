import os
import json
from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st
from packaging.version import Version
from predict import cargar_artefactos, predecir_especies


# --------------------------------------------------
# 1. Configuración de la aplicación
# --------------------------------------------------

st.set_page_config(
    page_title="Iris Species Classifier",
    page_icon="🌸",
    layout="wide"
)

# Compatibilidad entre versiones: use_container_width fue reemplazado por width="stretch"
STRETCH = (
    {"width": "stretch"} if Version(st.__version__) >= Version("1.50.0")
    else {"use_container_width": True}
)

# Estilos: banner superior y tarjetas para las métricas
st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem;}
    .hero {padding: 1.2rem 1.5rem; border-radius: 14px; margin-bottom: 1rem;
           background: linear-gradient(120deg, #4b3f9e 0%, #7b5cd6 100%); color: white;}
    .hero h1 {margin: 0; font-size: 2rem; color: white;}
    .hero p {margin: .3rem 0 0 0; opacity: .9;}
    div[data-testid="stMetric"] {background: rgba(123, 92, 214, .08);
           border: 1px solid rgba(123, 92, 214, .25); padding: .8rem 1rem; border-radius: 12px;}
    </style>
    """,
    unsafe_allow_html=True
)

# Campos del formulario: clave que espera tu modelo -> (etiqueta, valor inicial, rango del dataset Iris)
CAMPOS = {
    "longitud_sepalo": ("Longitud del sépalo (cm)", 6.3, (4.3, 7.9)),
    "ancho_sepalo": ("Ancho del sépalo (cm)", 3.3, (2.0, 4.4)),
    "longitud_petalo": ("Longitud del pétalo (cm)", 6.0, (1.0, 6.9)),
    "ancho_petalo": ("Ancho del pétalo (cm)", 2.5, (0.1, 2.5)),
}

# Ejemplos para cargar en el formulario con un clic
PRESETS = {
    "— Manual —": None,
    "Ejemplo típico: setosa": (5.0, 3.4, 1.5, 0.2),
    "Ejemplo típico: versicolor": (5.9, 2.8, 4.3, 1.3),
    "Ejemplo típico: virginica": (6.6, 3.0, 5.6, 2.0),
    "Caso difícil (zona de solape)": (6.0, 2.9, 4.9, 1.6),
}

COLORS = {"setosa": "#4C9F70", "versicolor": "#3D7EDB", "virginica": "#9B59B6"}

SPECIES_INFO = {
    "setosa": {
        "emoji": "🌿",
        "desc": (
            "Iris setosa es la especie más fácil de distinguir: tiene pétalos "
            "muy pequeños y sépalos relativamente anchos. Es resistente al frío "
            "y crece en zonas húmedas del norte de Asia, Alaska y Canadá."
        ),
        "usos": [
            "Ornamental: muy usada en jardinería por su resistencia al frío.",
            "Uso tradicional: algunos pueblos del norte la emplearon en "
            "remedios caseros (por ejemplo, cataplasmas de raíz).",
            "Ecología: ayuda a estabilizar suelos húmedos.",
        ],
    },
    "versicolor": {
        "emoji": "💙",
        "desc": (
            "Iris versicolor (lirio azul) es nativa del este de Norteamérica y "
            "crece en pantanos y orillas. Sus medidas están entre setosa y "
            "virginica, y se solapa un poco con esta última."
        ),
        "usos": [
            "Medicina tradicional: el rizoma fue usado históricamente como "
            "diurético y laxante por pueblos originarios.",
            "Ornamental: jardines de agua y humedales.",
            "Fitorremediación: ayuda a filtrar nutrientes en humedales.",
        ],
    },
    "virginica": {
        "emoji": "💜",
        "desc": (
            "Iris virginica es la de mayor tamaño del trío, con pétalos y "
            "sépalos largos. Habita humedales del este de Estados Unidos."
        ),
        "usos": [
            "Ornamental: apreciada por sus flores grandes y violáceas.",
            "Restauración de humedales y control de erosión.",
            "Uso tradicional limitado; el rizoma puede ser irritante.",
        ],
    },
}
GENERIC_INFO = {"emoji": "🌸", "desc": "Especie sin ficha descriptiva en esta demo.",
                "usos": ["Sin información disponible."]}
HEALTH_NOTE = (
    "⚠️ Información de carácter cultural y divulgativo. Muchas partes de los "
    "iris son tóxicas: no es consejo médico ni una recomendación de consumo."
)


def norm(nombre) -> str:
    """'Iris-setosa' -> 'setosa' (para buscar colores y fichas descriptivas)."""
    return str(nombre).lower().replace("iris-", "").replace("iris ", "").strip()


def mostrar_imagen(especie: str):
    """Muestra assets/<especie>.jpg si existe; si no, un emoji como respaldo."""
    ruta = os.path.join("assets", f"{especie}.jpg")
    if os.path.exists(ruta):
        st.image(ruta, caption=f"Iris {especie}", **STRETCH)
    else:
        emoji = SPECIES_INFO.get(especie, GENERIC_INFO)["emoji"]
        st.markdown(
            f"<div style='font-size:6rem;text-align:center'>{emoji}</div>",
            unsafe_allow_html=True
        )
        st.caption("Agregá assets/<especie>.jpg para mostrar una foto real.")
        
        
@st.cache_data
def cargar_metricas():
    """Carga las métricas de evaluación del modelo."""

    try:
        with open("models\metrics.json", "r", encoding="utf-8") as file:
            metrics = json.load(file)

        return metrics

    except FileNotFoundError:
        st.error("No se encontró el archivo models/metrics.json.")
        return None

    except json.JSONDecodeError:
        st.error("El archivo metrics.json no contiene un JSON válido.")
        return None


# --------------------------------------------------
# 2. Cargar artefactos
# --------------------------------------------------

@st.cache_resource
def get_model():
    """
    Carga el pipeline y el encoder una sola vez.
    Streamlit reutiliza los objetos entre interacciones.
    """
    return cargar_artefactos()


# --------------------------------------------------
# 3. Interfaz principal
# --------------------------------------------------

st.markdown(
    """
    <div class="hero">
      <h1>🌸 Iris Species Classifier</h1>
      <p>Clasificación multiclase con Machine Learning: predice la especie de una flor Iris
      a partir de sus características morfológicas.</p>
    </div>
    """,
    unsafe_allow_html=True
)

tab_pred, tab_lda, tab_info = st.tabs(
    ["🔮 Predicción", "🧠 Algoritmo LDA", "📘 Proyecto y modelo"]
)


# --------------------------------------------------
# 4. Formulario de entrada
# --------------------------------------------------

# Valores iniciales (se guardan en session_state para poder cargar ejemplos)
for clave, (_, valor_inicial, _) in CAMPOS.items():
    st.session_state.setdefault(clave, valor_inicial)


def aplicar_ejemplo():
    valores = PRESETS[st.session_state["ejemplo"]]
    if valores:
        for clave, v in zip(CAMPOS, valores):
            st.session_state[clave] = v


with tab_pred:

    st.subheader("Características de la flor")

    st.write(
        "Ingresá las cuatro medidas en centímetros para "
        "obtener una predicción."
    )

    st.selectbox(
        "Cargar un ejemplo (opcional)",
        list(PRESETS),
        key="ejemplo",
        on_change=aplicar_ejemplo
    )

    with st.form("prediction_form"):

        col1, col2 = st.columns(2)

        with col1:
            longitud_sepalo = st.number_input(
                CAMPOS["longitud_sepalo"][0],
                min_value=0.01,
                step=0.1,
                key="longitud_sepalo"
            )

            longitud_petalo = st.number_input(
                CAMPOS["longitud_petalo"][0],
                min_value=0.01,
                step=0.1,
                key="longitud_petalo"
            )

        with col2:
            ancho_sepalo = st.number_input(
                CAMPOS["ancho_sepalo"][0],
                min_value=0.01,
                step=0.1,
                key="ancho_sepalo"
            )

            ancho_petalo = st.number_input(
                CAMPOS["ancho_petalo"][0],
                min_value=0.01,
                step=0.1,
                key="ancho_petalo"
            )

        submitted = st.form_submit_button(
            "🔮 Predecir especie",
            type="primary",
            **STRETCH
        )

    # --------------------------------------------------
    # 5. Inferencia y visualización
    # --------------------------------------------------

    if submitted:

        input_data = {
            "longitud_sepalo": longitud_sepalo,
            "ancho_sepalo": ancho_sepalo,
            "longitud_petalo": longitud_petalo,
            "ancho_petalo": ancho_petalo
        }

        try:
            # Cargar artefactos reutilizables
            pipeline, encoder = get_model()

            # Realizar predicción
            result = predecir_especies(
                input_data,
                pipeline,
                encoder
            )

            # Preparar probabilidades (nombres normalizados para colores y fichas)
            probs = {norm(k): float(v) for k, v in result["probabilities_pct"].items()}
            especie = norm(result["prediction"])
            Probabilidad = probs.get(especie, max(probs.values()))
            info = SPECIES_INFO.get(especie, GENERIC_INFO)

            st.divider()

            st.subheader("Resultado de la predicción")

            st.success(
                f"Especie predicha: {result['prediction']}"
            )

            # Avisos de calidad de la predicción
            fuera = [
                CAMPOS[k][0] for k in CAMPOS
                if not (CAMPOS[k][2][0] <= input_data[k] <= CAMPOS[k][2][1])
            ]
            if fuera:
                st.warning(
                    "Valores fuera del rango del dataset de entrenamiento: "
                    + ", ".join(fuera)
                    + ". El valor está fuera del rango observado en el dataset de referencia"
                )
            if Probabilidad < 80:
                st.warning(
                    f"Probabilidad moderada ({Probabilidad:.0f}%): la flor está en una "
                    "zona de solape entre especies."
                )

            c1, c2, c3 = st.columns([1, 1.3, 1.5])

            with c1:
                st.metric(
                    label="Clase predicha",
                    value=result["prediction"]
                )
                st.metric(label="Probabilidad", value=f"{Probabilidad:.1f}%")
                mostrar_imagen(especie)

            with c2:
                st.subheader(f"Iris {especie} {info['emoji']}")
                st.write(info["desc"])
                st.markdown("**Usos**")
                for uso in info["usos"]:
                    st.markdown(f"- {uso}")
                st.caption(HEALTH_NOTE)

            with c3:
                df_probabilities = pd.DataFrame({
                    "Especie": list(probs.keys()),
                    "Probabilidad (%)": list(probs.values())
                })

                st.subheader("Probabilidades por especie")

                fig = px.bar(
                    df_probabilities,
                    x="Probabilidad (%)",
                    y="Especie",
                    orientation="h",
                    color="Especie",
                    color_discrete_map=COLORS,
                    text=df_probabilities["Probabilidad (%)"].map("{:.1f}%".format)
                )
                fig.update_layout(
                    showlegend=False,
                    xaxis_range=[0, 100],
                    height=260,
                    margin=dict(l=0, r=0, t=10, b=0)
                )
                st.plotly_chart(fig, **STRETCH)

                st.dataframe(
                    df_probabilities,
                    hide_index=True,
                    **STRETCH
                )

        except (FileNotFoundError, ValueError, TypeError, KeyError) as error:
            st.error(f"No se pudo realizar la predicción: {error}")


# --------------------------------------------------
# 6. Algoritmo LDA
# --------------------------------------------------


with tab_lda:

    st.title("¿Cómo funciona el algoritmo LDA?")
    st.markdown(
        """
        El **Análisis Discriminante Lineal (LDA)** es un algoritmo de
        aprendizaje supervisado utilizado para problemas de clasificación.

        Su objetivo es encontrar una regla de decisión que permita
        distinguir observaciones pertenecientes a diferentes clases.
        En este proyecto, se utiliza para clasificar flores de Iris
        a partir de sus cuatro mediciones.
        """
    )

    st.divider()

    # ---------------------------------------------------------
    # 1. Pipeline del modelo
    # ---------------------------------------------------------

    st.subheader("1. Arquitectura del modelo")

    st.markdown(
        """
        El modelo implementado utiliza un pipeline compuesto por dos etapas:
        estandarización de variables y clasificación mediante LDA.
        """
    )

    st.code(
        """
Pipeline([
    ('scaler', StandardScaler()),
    ('classifier', LinearDiscriminantAnalysis(
        solver='lsqr',
        shrinkage=0.5
    ))
])
        """,
        language="python"
    )

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 1. StandardScaler")
        st.markdown(
            """
            Estandariza las cuatro variables para que tengan una escala
            comparable.

            Para cada variable calcula:

            - Media de los datos de entrenamiento.
            - Desviación estándar de los datos de entrenamiento.

            Luego transforma los valores utilizando esos parámetros.
            """
        )

    with col2:
        st.markdown("### 2. Linear Discriminant Analysis")
        st.markdown(
            """
            Recibe las variables estandarizadas y aprende una función
            discriminante para distinguir las tres especies.

            Durante la predicción estima la probabilidad de pertenencia
            a cada clase y selecciona la clase con mayor probabilidad
            estimada.
            """
        )

    st.info(
        "El escalador se ajusta durante el entrenamiento. "
        "En producción se reutilizan esos mismos parámetros: "
        "no se vuelve a entrenar ni a ajustar el escalador."
    )

    st.divider()

    # ---------------------------------------------------------
    # 2. Variables de entrada
    # ---------------------------------------------------------

    st.subheader("2. Variables utilizadas")

    st.markdown(
        """
        El clasificador utiliza cuatro características morfológicas
        de cada flor:
        """
    )

    variables = [
        ("Longitud del sépalo", "longitud_sepalo"),
        ("Ancho del sépalo", "ancho_sepalo"),
        ("Longitud del pétalo", "longitud_petalo"),
        ("Ancho del pétalo", "ancho_petalo"),
    ]

    cols = st.columns(4)

    for col, (nombre, variable) in zip(cols, variables):
        with col:
            st.markdown(f"**{nombre}**")
            st.caption(f"`{variable}`")

    st.markdown(
        """
        Estas mediciones permiten representar cada observación mediante
        un vector de cuatro dimensiones. El algoritmo utiliza ese vector
        para determinar a qué especie pertenece la flor.
        """
    )

    st.divider()

    # ---------------------------------------------------------
    # 3. ¿Cómo aprende LDA?
    # ---------------------------------------------------------

    st.subheader("3. ¿Cómo aprende LDA a separar las clases?")

    st.markdown(
        """
        LDA construye funciones discriminantes a partir de las
        características de las observaciones y sus etiquetas.

        Para ello, utiliza información estadística de cada clase:
        """
    )

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Distribución dentro de cada clase**")
        st.markdown(
            """
            Analiza cómo se distribuyen las mediciones de las flores
            pertenecientes a una misma especie.
            """
        )

    with col2:
        st.markdown("**Diferencias entre clases**")
        st.markdown(
            """
            Busca una regla de clasificación que permita distinguir
            las especies considerando las diferencias entre sus
            distribuciones.
            """
        )

    with st.expander("Supuestos estadísticos de LDA"):
        st.markdown(
            """
            El modelo clásico de LDA se basa principalmente en estos
            supuestos:

            - Las variables siguen una distribución aproximadamente
              normal multivariada dentro de cada clase.
            - Las clases comparten una matriz de covarianza.
            - Las observaciones son independientes.

            Estos supuestos describen el modelo estadístico. En la
            práctica, su cumplimiento exacto no es un requisito para
            ejecutar el algoritmo, aunque puede influir en su rendimiento.
            """
        )

    st.divider()

    # ---------------------------------------------------------
    # 4. Hiperparámetros del modelo final
    # ---------------------------------------------------------

    st.subheader("4. Hiperparámetros seleccionados")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Solver: `lsqr`")
        st.markdown(
            """
            Utiliza un procedimiento basado en mínimos cuadrados
            para calcular la solución discriminante.

            Es compatible con el parámetro `shrinkage` y permite
            realizar clasificación.
            """
        )

    with col2:
        st.markdown("### Shrinkage: `0.5`")
        st.markdown(
            """
            Aplica regularización a la estimación de la matriz
            de covarianza compartida.

            El valor 0.5 controla la intensidad de esta regularización.
            Su objetivo es obtener una estimación más estable de la
            covarianza.
            """
        )

    st.caption(
        "Estos son los hiperparámetros del pipeline seleccionado "
        "mediante la búsqueda de hiperparámetros."
    )

    st.divider()

    # ---------------------------------------------------------
    # 5. Proceso de predicción
    # ---------------------------------------------------------

    st.subheader("5. ¿Cómo se realiza una predicción?")

    st.markdown(
        """
        Cuando un usuario ingresa las mediciones de una flor,
        el sistema ejecuta el siguiente proceso:
        """
    )

    pasos = [
        (
            "01",
            "Recepción de datos",
            "Se reciben las cuatro mediciones ingresadas por el usuario."
        ),
        (
            "02",
            "Estandarización",
            "StandardScaler transforma las mediciones utilizando "
            "la media y la desviación estándar aprendidas durante "
            "el entrenamiento."
        ),
        (
            "03",
            "Clasificación",
            "LDA calcula las puntuaciones discriminantes y estima "
            "la probabilidad de pertenencia a cada especie."
        ),
        (
            "04",
            "Resultado",
            "El sistema selecciona la clase con mayor probabilidad "
            "estimada y presenta el resultado."
        ),
    ]

    for numero, titulo, descripcion in pasos:
        with st.container(border=True):
            col1, col2 = st.columns([0.12, 0.88])

            with col1:
                st.markdown(f"## {numero}")

            with col2:
                st.markdown(f"**{titulo}**")
                st.write(descripcion)

    st.warning(
        "Las probabilidades mostradas son estimaciones del modelo. "
        "No deben interpretarse automáticamente como niveles de "
        "confianza calibrados, ya que no se realizó una evaluación "
        "específica de calibración probabilística."
    )

    st.divider()

    # ---------------------------------------------------------
    # 6. Aclaración sobre la implementación
    # ---------------------------------------------------------

    st.subheader("6. Clasificación vs. reducción de dimensionalidad")

    st.markdown(
        """
        LDA también se conoce por su capacidad de encontrar
        combinaciones lineales de variables que permiten representar
        las diferencias entre clases en un espacio de menor dimensión.

        Sin embargo, es importante distinguir esa aplicación de la
        implementación utilizada en este proyecto.
        """
    )

    st.info(
        """
        **En este proyecto se utiliza LDA como clasificador.**

        El modelo final utiliza `solver='lsqr'`, que no implementa
        el método `transform()` de scikit-learn. Por lo tanto, esta
        aplicación no realiza una proyección de las flores sobre los
        ejes LD1 y LD2 ni genera un mapa discriminante.
        """
    )

    with st.expander("Fundamento teórico: criterio de Fisher"):
        st.markdown(
            """
            El criterio clásico de Fisher busca direcciones que
            maximicen la separación entre clases y minimicen la
            dispersión dentro de cada clase.
            """
        )

        st.latex(
            r"""
            J(w) =
            \frac{w^T S_B w}
                 {w^T S_W w}
            """
        )

        st.markdown(
            """
            Donde:

            - **S_B:** matriz de dispersión entre clases.
            - **S_W:** matriz de dispersión dentro de las clases.
            - **w:** dirección discriminante.

            Esta expresión representa el fundamento teórico clásico
            de LDA. No significa que el pipeline de producción esté
            calculando o mostrando una proyección LD1/LD2.
            """
        )

    st.divider()

    st.caption(
        "Modelo utilizado: StandardScaler + LinearDiscriminantAnalysis "
        "(solver='lsqr', shrinkage=0.5)."
    )

    

# --------------------------------------------------
# 7. Información del modelo y del proyecto
# --------------------------------------------------

with tab_info:

    st.subheader("Descripción del proyecto")

    st.markdown(
        """
        **Objetivo:** clasificar flores Iris en *setosa*, *versicolor* o *virginica*
        a partir de 4 medidas morfológicas.

        **Dataset:** Iris de Fisher (1936): 150 muestras, 50 por clase, 4 variables numéricas.

        **Flujo del proyecto:** entrenamiento del pipeline → empaquetado de artefactos
        (`predict.py`) → aplicación web en Streamlit.

        **Stack:** Python · scikit-learn · pandas · Plotly · Streamlit.
        """
    )

    with st.expander("Información del modelo", expanded=True):

        st.markdown(
            """
            **Algoritmo:** Linear Discriminant Analysis (LDA)

            **Pipeline:** StandardScaler + LDA
            
            **Solver:** lsrq

            **Tipo de problema:** Clasificación multiclase

            **Dataset:** Iris

            **Variables predictoras:** 4

            **Clases:** Iris-setosa, Iris-versicolor e Iris-virginica
            """
        )

    st.markdown("**Limitaciones y uso responsable**")
    st.markdown(
        "- Solo conoce 3 especies: cualquier otra flor será forzada a una de ellas.\n"
        "- Dataset pequeño y de laboratorio; no generaliza a fotos ni a otras poblaciones.\n"
        "- Es una demo educativa, no una herramienta de identificación botánica."
    )
    
    metrics = cargar_metricas()

    if metrics is not None:

        st.subheader("Rendimiento del modelo")

        # Métricas del conjunto de test
        test_metrics = metrics["test"]

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Accuracy",
            f"{test_metrics['accuracy']:.2%}"
        )

        col2.metric(
            "F1 Macro",
            f"{test_metrics['f1_macro']:.2%}"
        )

        col3.metric(
            "Observaciones de test",
            metrics["split"]["n_test"]
        )

        # Intervalo de confianza del accuracy
        ci = test_metrics["accuracy_ci95"]

        st.caption(
            f"IC 95% del Accuracy: {ci[0]:.2%} – {ci[1]:.2%}"
        )
        
        st.subheader("Rendimiento por especie")

    per_class = test_metrics["per_class"]

    df_per_class = pd.DataFrame(per_class).T

    df_per_class = df_per_class.rename(columns={
        "precision": "Precision",
        "recall": "Recall",
        "f1-score": "F1-Score"
    })

    st.dataframe(
        (df_per_class * 100).round(2),
        use_container_width=True
    )

    st.subheader("Matriz de confusión")

    classes = metrics["data"]["classes"]

    df_confusion = pd.DataFrame(
        test_metrics["confusion_matrix"],
        index=classes,
        columns=classes
    )

    st.dataframe(
        df_confusion,
        use_container_width=True
)


st.divider()



st.caption(
    "Proyecto de Machine Learning · Iris Classification"
)