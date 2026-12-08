"""
app.py — Demo Streamlit integrada con TU modelo ya entrenado.

Estructura esperada (misma carpeta):
    app.py        <- este archivo (solo UI)
    predict.py    <- tu lógica: cargar_artefactos() y predecir_especies()
    (tus artefactos: pipeline + encoder, los que cargue predict.py)

Ejecutar:  streamlit run app.py
Dependencias: pip install streamlit scikit-learn pandas numpy plotly
Imágenes opcionales: assets/setosa.jpg, assets/versicolor.jpg, assets/virginica.jpg
"""
import os

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.base import clone
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# Compatibilidad entre versiones de Streamlit: use_container_width fue reemplazado por width="stretch"
from packaging.version import Version

STRETCH = ({"width": "stretch"} if Version(st.__version__) >= Version("1.50.0")
           else {"use_container_width": True})

# >>> Tu lógica de negocio: la UI NO entrena ni calcula probabilidades por su cuenta
from predict import cargar_artefactos, predecir_especies

# ----------------------------------------------------------------------------
# Configuración general
# ----------------------------------------------------------------------------
st.set_page_config(page_title="Iris · Demo ML", page_icon="🌸", layout="wide")

st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem;}
    .hero {padding: 1.2rem 1.5rem; border-radius: 14px;
           background: linear-gradient(120deg, #4b3f9e 0%, #7b5cd6 100%);
           color: white; margin-bottom: 1rem;}
    .hero h1 {margin: 0; font-size: 2rem; color: white;}
    .hero p {margin: .3rem 0 0 0; opacity: .9;}
    </style>
    """,
    unsafe_allow_html=True,
)

FEATURES = [
    "sepal length (cm)",
    "sepal width (cm)",
    "petal length (cm)",
    "petal width (cm)",
]
LABELS_ES = {
    "sepal length (cm)": "Largo del sépalo (cm)",
    "sepal width (cm)": "Ancho del sépalo (cm)",
    "petal length (cm)": "Largo del pétalo (cm)",
    "petal width (cm)": "Ancho del pétalo (cm)",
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
HEALTH_NOTE = (
    "⚠️ Información de carácter cultural y divulgativo. Muchas partes de los "
    "iris son tóxicas: no es consejo médico ni una recomendación de consumo."
)


# Claves que espera TU predecir_especies (mismo orden que FEATURES)
MODEL_KEYS = ["longitud_sepalo", "ancho_sepalo", "longitud_petalo", "ancho_petalo"]
CLASSES = ["setosa", "versicolor", "virginica"]
GENERIC_INFO = {
    "emoji": "🌸",
    "desc": "Especie sin ficha descriptiva en esta demo.",
    "usos": ["Sin información disponible."],
}


def norm(name) -> str:
    """'Iris-setosa' / 'Iris setosa' / 'setosa' -> 'setosa' (para colores y fichas)."""
    return str(name).lower().replace("iris-", "").replace("iris ", "").strip()


# ----------------------------------------------------------------------------
# Modelo entrenado (tu lógica en predict.py)
# ----------------------------------------------------------------------------
@st.cache_resource
def get_model():
    """Carga pipeline y encoder una sola vez (usa tu cargar_artefactos)."""
    return cargar_artefactos()


try:
    pipeline, encoder = get_model()
except Exception as err:  # artefactos ausentes, versión de sklearn distinta, etc.
    st.error(f"No se pudieron cargar los artefactos del modelo: {err}")
    st.stop()

LDA_NAME = "LDA (tu pipeline)"
FINAL_STEP = pipeline[-1] if hasattr(pipeline, "steps") else pipeline


# ----------------------------------------------------------------------------
# Datos de referencia (solo para gráficos; NO para entrenar)
# ----------------------------------------------------------------------------
@st.cache_data
def load_data():
    iris = load_iris(as_frame=True)
    d = iris.frame.copy()
    d["species"] = d["target"].map(dict(enumerate(iris.target_names)))
    return d


df = load_data()
RANGES = (df[FEATURES].min(), df[FEATURES].max())


def as_model_input(values):
    """Convierte valores (n, 4) al formato con el que se entrenó tu pipeline."""
    arr = np.asarray(values, dtype=float).reshape(-1, 4)
    names = getattr(pipeline, "feature_names_in_", None)
    return pd.DataFrame(arr, columns=list(names)) if names is not None else arr


def project_2d(values):
    """Proyecta a los ejes discriminantes usando los pasos de TU pipeline."""
    X = as_model_input(values)
    steps = getattr(pipeline, "steps", [])
    Xs = pipeline[:-1].transform(X) if len(steps) > 1 else X
    return FINAL_STEP.transform(Xs)


@st.cache_data
def reference_projection():
    """Proyección 2D de las 150 flores (None si el pipeline no permite proyectar)."""
    try:
        Z = project_2d(df[FEATURES].to_numpy())
        return Z if Z.shape[1] >= 2 else None
    except Exception:
        return None


@st.cache_data
def evaluate():
    """Validación cruzada: reentrena COPIAS (clone) de tu pipeline en cada fold,
    así nunca se evalúa con datos vistos en el entrenamiento."""
    X = as_model_input(df[FEATURES].to_numpy())
    y = df["species"].to_numpy()
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    candidates = {
        LDA_NAME: clone(pipeline),
        "Regresión logística": make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)),
        "KNN (k=5)": make_pipeline(StandardScaler(), KNeighborsClassifier(5)),
        "SVM (RBF)": make_pipeline(StandardScaler(), SVC()),
        "Random Forest": RandomForestClassifier(random_state=42),
    }
    rows = []
    for name, mdl in candidates.items():
        s = cross_val_score(mdl, X, y, cv=cv)
        rows.append({"Modelo": name, "Accuracy medio (CV)": s.mean(), "Desv. estándar": s.std()})
    comparison = pd.DataFrame(rows).sort_values("Accuracy medio (CV)", ascending=False)
    y_pred = cross_val_predict(clone(pipeline), X, y, cv=cv)
    return {"comparison": comparison, "y_true": y, "y_pred": y_pred}


try:
    EVAL, EVAL_ERR = evaluate(), None
except Exception as err:
    EVAL, EVAL_ERR = None, str(err)


def show_species_image(species: str):
    path = os.path.join("assets", f"{species}.jpg")
    if os.path.exists(path):
        st.image(path, **STRETCH, caption=f"Iris {species}")
    else:
        st.markdown(
            f"<div style='font-size:7rem;text-align:center'>{SPECIES_INFO[species]['emoji']}</div>",
            unsafe_allow_html=True,
        )
        st.caption("Agrega assets/<especie>.jpg para mostrar una foto real.")


@st.cache_data
def build_lda_animation():
    """Animación didáctica: gira un 'ángulo de mirada' y mide qué tan separadas quedan las especies.
    Usa solo 2 variables (pétalo) para que se vea en 2D; el modelo real usa las 4."""
    from plotly.subplots import make_subplots

    cols = ["petal length (cm)", "petal width (cm)"]
    Xc = df[cols].to_numpy() - df[cols].to_numpy().mean(axis=0)
    sp = df["species"].to_numpy()
    angles = np.arange(0, 180, 5)

    def fisher(theta):
        w = np.array([np.cos(np.radians(theta)), np.sin(np.radians(theta))])
        p = Xc @ w
        m = p.mean()
        between = sum((sp == c).sum() * (p[sp == c].mean() - m) ** 2 for c in CLASSES)
        within = sum(((p[sp == c] - p[sp == c].mean()) ** 2).sum() for c in CLASSES)
        return between / within

    J = np.array([fisher(a) for a in angles])
    best = int(np.argmax(J))
    L = float(np.abs(Xc).max()) * 1.15

    def frame_traces(i):
        t = np.radians(angles[i])
        w = np.array([np.cos(t), np.sin(t)])
        proj = Xc @ w
        out = [go.Scatter(x=[-L * w[0], L * w[0]], y=[-L * w[1], L * w[1]], mode="lines",
                          line=dict(color="black", width=3), showlegend=False, hoverinfo="skip")]
        for c in CLASSES:
            m = sp == c
            out.append(go.Scatter(x=proj[m] * w[0], y=proj[m] * w[1], mode="markers",
                                  marker=dict(size=7, color=COLORS[c]), showlegend=False,
                                  hoverinfo="skip"))
        return out, go.Scatter(x=[angles[i]], y=[J[i]], mode="markers",
                               marker=dict(size=14, color="black"), showlegend=False,
                               hoverinfo="skip")

    fig = make_subplots(rows=1, cols=2, column_widths=[0.58, 0.42],
                        subplot_titles=("Mirando las flores desde un ángulo",
                                        "¿Qué tan separadas quedan las especies?"))
    # 0-2: puntos originales (fijos, tenues)
    for c in CLASSES:
        m = sp == c
        fig.add_trace(go.Scatter(x=Xc[m, 0], y=Xc[m, 1], mode="markers", name=f"Iris {c}",
                                 marker=dict(size=6, color=COLORS[c], opacity=0.25)), row=1, col=1)
    # 3-6: línea y puntos proyectados (animados)
    left0, marker0 = frame_traces(0)
    for tr in left0:
        fig.add_trace(tr, row=1, col=1)
    # 7: curva de separación (fija)  ·  8: marcador actual (animado)
    fig.add_trace(go.Scatter(x=angles, y=J, mode="lines", line=dict(color="#7b5cd6", width=3),
                             showlegend=False, hovertemplate="%{x}°: %{y:.1f}<extra></extra>"), row=1, col=2)
    fig.add_trace(marker0, row=1, col=2)
    fig.add_annotation(x=angles[best], y=J[best], xref="x2", yref="y2", text=f"Mejor ángulo ≈ {angles[best]}°",
                       showarrow=True, arrowhead=2, ax=-40, ay=-40, font=dict(size=12))

    frames = []
    for i in range(len(angles)):
        left, mk = frame_traces(i)
        frames.append(go.Frame(name=f"f{i}", data=left + [mk], traces=[3, 4, 5, 6, 8]))
    fig.frames = frames

    fig.update_xaxes(range=[-L, L], showgrid=False, zeroline=False, showticklabels=False, row=1, col=1)
    fig.update_yaxes(range=[-L, L], showgrid=False, zeroline=False, showticklabels=False,
                     scaleanchor="x", scaleratio=1, row=1, col=1)
    fig.update_xaxes(title_text="Ángulo de mirada (°)", row=1, col=2)
    fig.update_yaxes(title_text="Separación (más alto = mejor)", range=[0, float(J.max()) * 1.2], row=1, col=2)

    anim = lambda dur: {"frame": {"duration": dur, "redraw": True}, "mode": "immediate",
                        "transition": {"duration": 0}}
    fig.update_layout(
        height=470, margin=dict(l=0, r=0, t=50, b=70),
        legend=dict(orientation="h", y=-0.28, x=0),
        updatemenus=[dict(type="buttons", direction="left", x=0.0, y=-0.12, xanchor="left", yanchor="top",
                          buttons=[dict(label="▶ Reproducir", method="animate",
                                        args=[None, {**anim(180), "fromcurrent": True}]),
                                   dict(label="⏸ Pausa", method="animate", args=[[None], anim(0)])])],
        sliders=[dict(x=0.25, y=-0.1, len=0.75, currentvalue=dict(prefix="Ángulo: "),
                      steps=[dict(label=f"{a}°", method="animate", args=[[f"f{i}"], anim(0)])
                             for i, a in enumerate(angles)])],
    )
    return fig


# ----------------------------------------------------------------------------
# Sidebar: entradas
# ----------------------------------------------------------------------------
PRESETS = {
    "— Manual —": None,
    "Ejemplo típico: setosa": [5.0, 3.4, 1.5, 0.2],
    "Ejemplo típico: versicolor": [5.9, 2.8, 4.3, 1.3],
    "Ejemplo típico: virginica": [6.6, 3.0, 5.6, 2.0],
    "Caso difícil (zona de solape)": [6.0, 2.9, 4.9, 1.6],
}
DEFAULTS = {FEATURES[0]: 5.8, FEATURES[1]: 3.0, FEATURES[2]: 4.3, FEATURES[3]: 1.3}
for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)


def apply_preset():
    vals = PRESETS[st.session_state["preset"]]
    if vals:
        for f, v in zip(FEATURES, vals):
            st.session_state[f] = v


with st.sidebar:
    st.header("🌸 Medidas de la flor")
    st.selectbox("Cargar un ejemplo", list(PRESETS), key="preset", on_change=apply_preset)
    for f in FEATURES:
        lo, hi = float(df[f].min()) - 1.0, float(df[f].max()) + 1.5
        st.slider(LABELS_ES[f], max(0.1, round(lo, 1)), round(hi, 1), key=f, step=0.1)
    predict = st.button("🔮 Predecir especie", type="primary", **STRETCH)
    st.divider()
    st.caption(f"Modelo: {type(FINAL_STEP).__name__} · Dataset: Iris (3 clases)")

# ----------------------------------------------------------------------------
# Inferencia: se delega 100 % en TU predecir_especies
# ----------------------------------------------------------------------------
if predict:
    input_data = {k: float(st.session_state[f]) for f, k in zip(FEATURES, MODEL_KEYS)}
    try:
        result = predecir_especies(input_data, pipeline, encoder)
        st.session_state["pred"] = {"input": input_data, "result": result}
        st.session_state["pred_error"] = None
    except (FileNotFoundError, ValueError, TypeError) as err:
        st.session_state["pred"] = None
        st.session_state["pred_error"] = str(err)

# Flor "en vivo" (sliders) para el gráfico de exploración
x_new = pd.DataFrame([[st.session_state[f] for f in FEATURES]], columns=FEATURES)

# ----------------------------------------------------------------------------
# Encabezado
# ----------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
      <h1>🌸 Clasificador de Iris</h1>
      <p>Clasificación multiclase con Análisis Discriminante Lineal (LDA)</p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_pred, tab_batch, tab_data, tab_lda, tab_perf, tab_proj = st.tabs(
    ["🔮 Predicción", "📂 Predicción por lote", "📊 Exploración", "🧠 Algoritmo LDA",
     "📈 Rendimiento", "📘 Proyecto"]
)

# ----------------------------------------------------------------------------
# TAB 1: Predicción
# ----------------------------------------------------------------------------
with tab_pred:
    pred = st.session_state.get("pred")
    if st.session_state.get("pred_error"):
        st.error(f"No se pudo realizar la predicción: {st.session_state['pred_error']}")
    elif not pred:
        st.info("👈 Ingresa las medidas en la barra lateral y presiona **Predecir especie**.")
    else:
        inp, result = pred["input"], pred["result"]
        # Salida de TU función: {"prediction": ..., "probabilities_pct": {clase: %}}
        probs = {norm(k): float(v) for k, v in result["probabilities_pct"].items()}
        species = norm(result["prediction"])
        conf = probs.get(species, max(probs.values())) / 100
        info = SPECIES_INFO.get(species, GENERIC_INFO)

        # Alertas de calidad de la predicción
        lo, hi = RANGES
        out = [LABELS_ES[f] for f, k in zip(FEATURES, MODEL_KEYS) if not (lo[f] <= inp[k] <= hi[f])]
        if out:
            st.warning("Valores fuera del rango visto en entrenamiento: " + ", ".join(out)
                       + ". La predicción puede ser poco fiable (extrapolación).")
        if conf < 0.80:
            st.warning(f"Confianza moderada ({conf:.0%}): la flor está en una zona de solape entre clases.")

        c1, c2, c3 = st.columns([1, 1.3, 1.5])
        with c1:
            st.metric("Especie predicha", f"Iris {species}")
            st.metric("Confianza", f"{conf:.1%}")
            show_species_image(species)
        with c2:
            st.subheader(f"Iris {species} {info['emoji']}")
            st.write(info["desc"])
            st.markdown("**Usos**")
            for u in info["usos"]:
                st.markdown(f"- {u}")
            st.caption(HEALTH_NOTE)
        with c3:
            st.subheader("Probabilidades")
            pdf = pd.DataFrame({"Especie": list(probs), "Probabilidad (%)": list(probs.values())})
            fig = px.bar(pdf, x="Probabilidad (%)", y="Especie", orientation="h", color="Especie",
                         color_discrete_map=COLORS, text=pdf["Probabilidad (%)"].map("{:.1f}%".format))
            fig.update_layout(showlegend=False, xaxis_range=[0, 100], height=260,
                              margin=dict(l=0, r=0, t=10, b=0))
            st.plotly_chart(fig, **STRETCH)

        st.subheader("¿Dónde cae tu flor respecto al dataset?")
        Zref = reference_projection()
        try:
            if Zref is None:
                raise ValueError("el pipeline no expone una proyección discriminante")
            zn = project_2d([inp[k] for k in MODEL_KEYS])
            zdf = pd.DataFrame(Zref[:, :2], columns=["LD1", "LD2"])
            zdf["Especie"] = df["species"].to_numpy()
            fig2 = px.scatter(zdf, x="LD1", y="LD2", color="Especie", color_discrete_map=COLORS, opacity=0.7)
            fig2.add_trace(go.Scatter(x=[zn[0, 0]], y=[zn[0, 1]], mode="markers", name="Tu flor",
                                      marker=dict(size=18, symbol="star", color="black",
                                                  line=dict(width=2, color="white"))))
            fig2.update_layout(height=420, margin=dict(l=0, r=0, t=10, b=0))
            st.plotly_chart(fig2, **STRETCH)
            st.caption("Proyección de las 4 medidas a 2 ejes discriminantes (LD1, LD2), calculada con "
                       "los pasos de tu pipeline. Cuanto más lejos está tu flor de las otras nubes, "
                       "más segura es la predicción.")
        except Exception as err:
            st.info(f"No se pudo dibujar la proyección LDA ({err}).")

        with st.expander("🎓 Explicación corta para un trainee"):
            st.write("LDA toma las 4 medidas y las 'aplasta' en 2 ejes elegidos para separar lo mejor "
                     "posible las 3 especies. Tu flor se ubica en ese mapa y el modelo calcula a qué "
                     "nube está más cerca: eso se traduce en las probabilidades que ves arriba.")

# ----------------------------------------------------------------------------
# TAB 2: Lote
# ----------------------------------------------------------------------------
with tab_batch:
    st.subheader("Predicción por lote (CSV)")
    st.write("Sube un CSV con las columnas: " + ", ".join(f"`{k}`" for k in MODEL_KEYS))
    template = df[FEATURES].head(5).set_axis(MODEL_KEYS, axis=1).to_csv(index=False).encode()
    st.download_button("⬇️ Descargar plantilla", template, "plantilla_iris.csv", "text/csv")
    up = st.file_uploader("Archivo CSV", type="csv")
    if up:
        try:
            bdf = pd.read_csv(up)
            missing = [k for k in MODEL_KEYS if k not in bdf.columns]
            if missing:
                st.error(f"Faltan columnas: {missing}")
            else:
                preds, confs = [], []
                for _, r in bdf.iterrows():  # misma función que la predicción individual
                    res = predecir_especies({k: float(r[k]) for k in MODEL_KEYS}, pipeline, encoder)
                    preds.append(norm(res["prediction"]))
                    confs.append(round(max(res["probabilities_pct"].values()) / 100, 3))
                bdf["predicción"], bdf["confianza"] = preds, confs
                st.dataframe(bdf, **STRETCH)
                st.download_button("⬇️ Descargar resultados", bdf.to_csv(index=False).encode(),
                                   "resultados_iris.csv", "text/csv")
        except (FileNotFoundError, ValueError, TypeError) as e:
            st.error(f"No se pudo procesar el archivo: {e}")

# ----------------------------------------------------------------------------
# TAB 3: Exploración
# ----------------------------------------------------------------------------
with tab_data:
    st.subheader("Exploración del dataset")
    a, b = st.columns(2)
    xf = a.selectbox("Eje X", FEATURES, index=2, format_func=LABELS_ES.get)
    yf = b.selectbox("Eje Y", FEATURES, index=3, format_func=LABELS_ES.get)
    fig = px.scatter(df, x=xf, y=yf, color="species", color_discrete_map=COLORS,
                     labels=LABELS_ES | {"species": "Especie"})
    fig.add_trace(go.Scatter(x=x_new[xf], y=x_new[yf], mode="markers", name="Tu flor",
                             marker=dict(size=16, symbol="star", color="black")))
    st.plotly_chart(fig, **STRETCH)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Distribución por variable**")
        vf = st.selectbox("Variable", FEATURES, format_func=LABELS_ES.get, key="vf")
        st.plotly_chart(px.box(df, x="species", y=vf, color="species", color_discrete_map=COLORS),
                        **STRETCH)
    with c2:
        st.markdown("**Correlaciones**")
        st.plotly_chart(px.imshow(df[FEATURES].corr().round(2), text_auto=True,
                                  color_continuous_scale="RdBu_r", zmin=-1, zmax=1),
                        **STRETCH)
    with st.expander("Ver datos y estadísticas"):
        st.dataframe(df.drop(columns="target").describe().T, **STRETCH)

# ----------------------------------------------------------------------------
# TAB 4: Algoritmo LDA
# ----------------------------------------------------------------------------
with tab_lda:
    lda_cv = (EVAL["comparison"].loc[EVAL["comparison"]["Modelo"] == LDA_NAME, "Accuracy medio (CV)"].iloc[0]
              if EVAL else None)

    st.subheader("🧠 El algoritmo seleccionado: Análisis Discriminante Lineal (LDA)")
    st.success(
        "✅ **LDA fue el algoritmo seleccionado para este proyecto.** Lo elegimos porque "
        "logra una precisión excelente, es muy rápido y, sobre todo, se puede explicar "
        "con claridad a cualquier persona."
    )

    k1, k2, k3 = st.columns(3)
    k1.metric("Precisión (validación cruzada)", f"{lda_cv:.1%}" if lda_cv is not None else "N/D")
    k2.metric("Tiempo de entrenamiento", "< 1 segundo")
    k3.metric("Entrega probabilidades", "Sí ✅")

    st.markdown("### En una frase")
    st.info(
        "LDA aprende **qué medidas distinguen a una especie de otra** y, con eso, "
        "decide a cuál se parece más una flor nueva."
    )

    st.markdown("### Una analogía cotidiana")
    st.write(
        "Imagina que un frutero mezcla manzanas, peras y naranjas y tú debes separarlas "
        "mirando solo su tamaño y color. LDA hace algo parecido: encuentra la "
        "**mejor forma de mirar los datos** para que cada grupo quede lo más separado "
        "posible del resto. Después, cuando llega una flor nueva, la ubica en ese "
        "'mapa' y revisa de qué grupo está más cerca."
    )

    st.markdown("### Míralo en acción")
    st.plotly_chart(build_lda_animation(), **STRETCH)
    st.caption(
        "Presiona ▶ Reproducir o mueve el control. Izquierda: la línea negra es el 'ángulo de mirada' "
        "y los puntos sobre ella son las flores vistas desde ahí. Derecha: qué tan separadas quedan las "
        "3 especies; LDA elige el ángulo donde esa curva alcanza su punto más alto. "
        "(Por simplicidad se usan solo 2 medidas del pétalo; el modelo real usa las 4.)"
    )

    st.markdown("### Cómo funciona, en 4 pasos")
    s1, s2, s3, s4 = st.columns(4)
    with s1:
        st.markdown("**1️⃣ Aprende de ejemplos**")
        st.caption("Recibe muchas flores ya identificadas, con sus 4 medidas y su especie.")
    with s2:
        st.markdown("**2️⃣ Busca el mejor 'ángulo'**")
        st.caption("Combina las 4 medidas en 2 ejes nuevos donde las especies se ven más separadas.")
    with s3:
        st.markdown("**3️⃣ Ubica la flor nueva**")
        st.caption("Coloca la flor que ingresas en ese mapa, junto a las demás.")
    with s4:
        st.markdown("**4️⃣ Decide y da su confianza**")
        st.caption("Elige la especie más cercana y calcula la probabilidad de cada una.")

    st.markdown("### ¿Por qué lo elegimos?")
    st.markdown(
        "- **Muy buen desempeño:** acierta casi siempre en este problema, al nivel de modelos más complejos.\n"
        "- **Fácil de explicar:** su lógica se puede visualizar (el mapa de la pestaña *Predicción*).\n"
        "- **Rápido y liviano:** se entrena al instante y no necesita mucha infraestructura.\n"
        "- **Funciona con pocos datos:** Iris tiene solo 150 muestras.\n"
        "- **Da probabilidades:** no solo dice 'es setosa', también dice con qué seguridad."
    )
    st.caption(
        "En la pestaña **Rendimiento** se compara LDA con otros 4 modelos. Varios rinden "
        "parecido, por eso pesó también la simplicidad y la facilidad de explicarlo."
    )

    st.markdown("### Limitaciones (lo que hay que saber)")
    st.markdown(
        "- Solo traza **fronteras rectas** entre grupos; si los grupos estuvieran muy entrelazados, rendiría peor.\n"
        "- Funciona mejor cuando los datos de cada grupo son parecidos en forma y dispersión.\n"
        "- Los valores extremos o muy raros pueden afectarlo."
    )

    with st.expander("🔬 Detalle técnico (opcional)"):
        st.markdown(
            "LDA es un algoritmo **supervisado**. Busca las direcciones $w$ que maximizan la "
            "separación **entre** clases ($S_B$) respecto a la dispersión **dentro** de cada "
            "clase ($S_W$):"
        )
        st.latex(r"J(w)=\frac{w^{T}S_B\,w}{w^{T}S_W\,w}\quad\Rightarrow\quad S_W^{-1}S_B\,w=\lambda w")
        st.markdown(
            "Con $K$ clases se obtienen como máximo $K-1$ ejes (aquí, 2). Para clasificar, "
            "asume que cada clase sigue una distribución gaussiana con la misma covarianza y "
            "aplica la regla de Bayes para obtener las probabilidades."
        )
        ev = getattr(FINAL_STEP, "explained_variance_ratio_", None)
        if ev is not None:
            fig = px.bar(x=["LD1", "LD2"][:len(ev)], y=ev, text=[f"{v:.1%}" for v in ev],
                         labels={"x": "Eje discriminante", "y": "Capacidad de separación"})
            fig.update_layout(height=280)
            st.plotly_chart(fig, **STRETCH)
            st.caption("LD1 concentra casi toda la capacidad de separar las especies.")

    with st.expander("🎓 Explicación corta para un trainee"):
        st.write(
            "LDA no 'memoriza' flores: aprende un mapa donde las 3 especies quedan separadas "
            "y clasifica según la cercanía. Es un excelente primer modelo porque es simple, "
            "rápido y te obliga a entender tus datos antes de usar algo más complejo."
        )

# ----------------------------------------------------------------------------
# TAB 5: Rendimiento
# ----------------------------------------------------------------------------
with tab_perf:
    st.subheader("Rendimiento del modelo (validación cruzada de 5 folds)")
    if EVAL is None:
        st.warning(f"No se pudo calcular la evaluación: {EVAL_ERR}")
    else:
        y_true, y_pred = EVAL["y_true"], EVAL["y_pred"]
        comp = EVAL["comparison"]
        k1, k2, k3 = st.columns(3)
        k1.metric("Accuracy (CV, tu pipeline)", f"{accuracy_score(y_true, y_pred):.1%}")
        k2.metric("Predicciones evaluadas", len(y_true))
        k3.metric("Mejor modelo (CV)", comp.iloc[0]["Modelo"])

        c1, c2 = st.columns(2)
        with c1:
            cm = confusion_matrix(y_true, y_pred, labels=CLASSES)
            st.plotly_chart(px.imshow(cm, x=CLASSES, y=CLASSES, text_auto=True,
                                      color_continuous_scale="Purples",
                                      labels=dict(x="Predicho", y="Real"), title="Matriz de confusión"),
                            **STRETCH)
        with c2:
            rep = pd.DataFrame(classification_report(y_true, y_pred, labels=CLASSES,
                                                     output_dict=True)).T.round(3)
            st.markdown("**Precision / Recall / F1**")
            st.dataframe(rep, **STRETCH)

        st.markdown("**Comparación contra otros modelos (mismo esquema de validación)**")
        st.plotly_chart(px.bar(comp, x="Modelo", y="Accuracy medio (CV)", error_y="Desv. estándar",
                               text=comp["Accuracy medio (CV)"].map("{:.1%}".format)).update_yaxes(range=[0.8, 1.0]),
                        **STRETCH)
        st.caption("Las métricas se calculan reentrenando copias de tu pipeline en cada fold, de modo que "
                   "ninguna flor se evalúa con un modelo que ya la vio. Iris es un dataset pequeño: "
                   "usamos validación cruzada para que un solo error no distorsione el resultado.")

# ----------------------------------------------------------------------------
# TAB 6: Proyecto
# ----------------------------------------------------------------------------
with tab_proj:
    st.subheader("Descripción del proyecto")
    st.markdown(
        """
        **Objetivo:** clasificar flores Iris en *setosa*, *versicolor* o *virginica* a partir de
        4 medidas morfológicas.

        **Dataset:** Iris de Fisher (1936): 150 muestras, 50 por clase, 4 variables numéricas.

        **Pipeline:** carga → exploración → entrenamiento del pipeline → evaluación → empaquetado de
        artefactos (`predict.py`) → despliegue en Streamlit.

        **Stack:** Python · scikit-learn · pandas · Plotly · Streamlit.
        """
    )
    steps_txt = " → ".join(type(s).__name__ for _, s in getattr(pipeline, "steps", [("m", pipeline)]))
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Model card**")
        st.table(pd.DataFrame({
            "Campo": ["Modelo", "Pasos del pipeline", "Tipo de tarea", "Entradas", "Salidas"],
            "Detalle": [type(FINAL_STEP).__name__, steps_txt, "Clasificación multiclase",
                        "4 medidas en cm", "Especie + probabilidades (%)"],
        }).set_index("Campo"))
    with c2:
        st.markdown("**Limitaciones y uso responsable**")
        st.markdown(
            "- Solo conoce 3 especies: cualquier otra flor será forzada a una de ellas.\n"
            "- Dataset pequeño y de laboratorio; no generaliza a fotos ni a otras poblaciones.\n"
            "- Es una demo educativa, no una herramienta de identificación botánica."
        )

    with st.expander("🎓 Explicación corta para un trainee"):
        st.write("Iris es el 'Hola mundo' del ML. Lo importante de esta demo no es la flor, "
                 "sino ver el flujo completo: datos → modelo entrenado → función de predicción → app usable.")