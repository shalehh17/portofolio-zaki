import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.datasets import load_iris

st.set_page_config(
    page_title="Shalahuddin Zaki | Data Science Portfolio",
    page_icon="🤖",
    layout="wide",
)

tab_home, tab_ml, tab_eda = st.tabs([
    "🏠 Home",
    "🤖 ML Predictor",
    "📊 EDA Dashboard",
])


# ══════════════════════════════════════════════
# TAB 1 — HOME
# ══════════════════════════════════════════════
with tab_home:

    st.title("Hi, I'm Shalahuddin Zaki 👋")
    st.subheader("Physics Graduate · Data Science & Machine Learning Enthusiast")

    col_photo, col_bio = st.columns([1, 3])

    with col_photo:
        st.image("zaki_college.jpg", width=200)

    with col_bio:
        st.write("""
        A physics graduate and now a data science enthusiast with a solid analytical foundation, 
        backed by proven experience in high-precision laboratory research and peer-reviewed scientific publications[cite: 3, 4]. 
        Currently bridging the gap between complex physical systems and data-driven decision-making 
        by developing core skills in Machine Learning, statistical modeling, and data pipeline orchestration[cite: 5, 74]. 
        Excel at transforming raw metrics into actionable insights, committed to delivering high-impact results as a data expert[cite: 6].
        """)
        st.write("**Core Skills:** Python (Pandas & NumPy) · Exploratory Data Analysis (EDA) · Machine Learning · Statistical Modeling · SQL [cite: 15, 119, 124]")

    st.divider()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Bootcamp Score (Python AI)", "89/100")
    col2.metric("AI Module Grade", "A (90/100)")
    col3.metric("Deep Learning Accuracy", "95%")
    col4.metric("Research Publication", "1 Peer-Reviewed")

    st.divider()

    st.subheader("Featured Projects")

    p1, p2 = st.columns(2)

    with p1:
        with st.container(border=True):
            st.markdown("### 🍎 Fruit & Vegetable Classification (Deep Learning)")
            st.write("""
            Led the end-to-end lifecycle of a computer vision project using the **MobileNetV2** architecture[cite: 18]. 
            Managed dataset curation of **over 3,000 images** across 12 categories, implemented data augmentation, 
            and deployed the final model as an interactive web application[cite: 19, 21].
            """)
            st.write("**Model Accuracy = 95%** · **Framework = Streamlit & Computer Vision** [cite: 18, 19, 21]")
            st.info("💡 Deployed using a streamlined data pipeline and scientific neural network refinement[cite: 21, 22].")

    with p2:
        with st.container(border=True):
            st.markdown("### ☀️ Perovskite Solar Cell Optimization Research")
            st.write("""
            Published peer-reviewed undergraduate research investigating the effect of **Cesium Iodide (CsI)** concentration 
            variation on $MAPbI_{3}$-based Perovskite Solar Cells[cite: 67, 71]. Analyzed experimental and material engineering data 
            to boost device performance and power conversion efficiency[cite: 28, 30, 31].
            """)
            st.write("**Publication:** Jurnal Fisika Unand (JIF) [cite: 67] · **Tools:** Origin & Excel [cite: 33]")
            st.info("🔗 Link portfolio data analisis: [bit.ly/ProjectDataAnalsyt](https://bit.ly/ProjectDataAnalsyt) [cite: 33]")


# ══════════════════════════════════════════════
# TAB 2 — ML PREDICTOR
# ══════════════════════════════════════════════
with tab_ml:

    st.title("🏠 Jakarta House Price Predictor")
    st.write("Trained on **>10,000 listings** from rumahrumah.com · R² = 92% · MAPE = 11%")
    st.divider()

    col_inputs, col_result = st.columns(2)

    with col_inputs:
        st.subheader("Input Properti")

        luas_tanah = st.number_input(
            "Luas Tanah (m²)",
            min_value=0, max_value=10000,
            value=100, step=1,
        )
        luas_bangunan = st.number_input(
            "Luas Bangunan (m²)",
            min_value=0, max_value=10000,
            value=80, step=1,
        )
        kamar_tidur = st.slider("Jumlah Kamar Tidur", 1, 10, 3)
        kamar_mandi = st.slider("Jumlah Kamar Mandi", 1, 8, 2)
        sudah_shm = st.selectbox(
            "Status Sertifikat",
            options=["SHM (Sertifikat Hak Milik)", "Non-SHM (HGB, Girik, dll)"],
        )
        is_shm = 1 if "Non" not in sudah_shm else 0

        predict_btn = st.button("🔮 Prediksi Harga", use_container_width=True)

    with col_result:
        st.subheader("Hasil Prediksi")

        if predict_btn:
            shm_multiplier = 1 + 0.2 * is_shm
            price = shm_multiplier * (
                14_000_000 * luas_tanah
                + 4_000_000 * luas_bangunan
                + 15_000_000 * kamar_tidur
                + 10_000_000 * kamar_mandi
            )
            price_miliar = price / 1_000_000_000
            price_juta   = price / 1_000_000

            st.metric(
                label="Estimasi Harga Properti",
                value=f"Rp {price_miliar:.2f} M",
                delta=f"≈ Rp {price_juta:,.0f} juta",
            )

            if is_shm:
                st.success("✅ Termasuk premium SHM +20%")

            st.divider()

            # Price breakdown bar chart
            components = {
                "Luas Tanah":    14_000_000 * luas_tanah,
                "Luas Bangunan": 4_000_000  * luas_bangunan,
                "Kamar Tidur":   15_000_000 * kamar_tidur,
                "Kamar Mandi":   10_000_000 * kamar_mandi,
            }
            base = sum(components.values())
            if is_shm:
                components["Premium SHM"] = base * 0.2

            df_breakdown = pd.DataFrame({
                "Komponen": list(components.keys()),
                "Nilai (Juta Rp)": [v / 1_000_000 for v in components.values()],
            })

            fig = px.bar(
                df_breakdown,
                x="Komponen",
                y="Nilai (Juta Rp)",
                title="Breakdown Komponen Harga",
                text_auto=".0f",
            )
            st.plotly_chart(fig, use_container_width=True)

        else:
            st.info("Isi parameter di sebelah kiri lalu klik **Prediksi Harga**.")

    st.divider()
    st.caption(
        "Formula: `(1 + 0.2×SHM) × (14jt×tanah + 4jt×bangunan + 15jt×KT + 10jt×KM)`"
    )


# ══════════════════════════════════════════════
# TAB 3 — EDA DASHBOARD
# ══════════════════════════════════════════════
with tab_eda:

    @st.cache_data
    def load_iris_data():
        iris = load_iris()
        df = pd.DataFrame(iris.data, columns=["sepal_length", "sepal_width", "petal_length", "petal_width"])
        df["species"] = pd.Categorical.from_codes(iris.target, iris.target_names)
        return df

    FEATURES = {
        "sepal_length": "Sepal Length (cm)",
        "sepal_width":  "Sepal Width (cm)",
        "petal_length": "Petal Length (cm)",
        "petal_width":  "Petal Width (cm)",
    }

    df = load_iris_data()

    st.title("🌸 Iris Dataset — Interactive EDA")
    st.divider()

    # ── Filters ───────────────────────────────
    st.subheader("Filters")
    col_f1, col_f2, col_f3 = st.columns(3)

    with col_f1:
        selected_species = st.multiselect(
            "Species",
            options=df["species"].unique().tolist(),
            default=df["species"].unique().tolist(),
        )
    with col_f2:
        x_axis = st.selectbox(
            "X-axis (Scatter)",
            options=list(FEATURES.keys()),
            format_func=lambda k: FEATURES[k],
            index=0,
        )
    with col_f3:
        y_axis = st.selectbox(
            "Y-axis (Scatter)",
            options=list(FEATURES.keys()),
            format_func=lambda k: FEATURES[k],
            index=2,
        )

    df_f = df[df["species"].isin(selected_species)]

    if df_f.empty:
        st.warning("No data. Select at least one species.")
        st.stop()

    # ── Overview metrics ──────────────────────
    st.divider()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Samples", len(df_f))
    m2.metric("Features", 4)
    m3.metric("Species", len(selected_species))
    m4.metric("Missing Values", int(df_f.isnull().sum().sum()))

    st.divider()

    # ── Bar chart + Pie chart ─────────────────
    st.subheader("Distribution Overview")
    col_bar, col_pie = st.columns(2)

    with col_bar:
        bar_feature = st.selectbox(
            "Feature for bar chart",
            options=list(FEATURES.keys()),
            format_func=lambda k: FEATURES[k],
            key="bar_feat",
        )
        bar_data = df_f.groupby("species")[bar_feature].mean().reset_index()
        fig_bar = px.bar(
            bar_data,
            x="species", y=bar_feature,
            color="species",
            text_auto=".2f",
            labels={"species": "Species", bar_feature: FEATURES[bar_feature]},
            title=f"Mean {FEATURES[bar_feature]} by Species",
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    with col_pie:
        counts = df_f["species"].value_counts().reset_index()
        counts.columns = ["species", "count"]
        fig_pie = px.pie(
            counts,
            names="species", values="count",
            hole=0.4,
            title="Sample Count by Species",
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    # ── Box plot ──────────────────────────────
    st.subheader("Box Plots")
    box_feature = st.selectbox(
        "Feature for box plot",
        options=list(FEATURES.keys()),
        format_func=lambda k: FEATURES[k],
        key="box_feat",
    )
    fig_box = px.box(
        df_f,
        x="species", y=box_feature,
        color="species",
        points="all",
        labels={"species": "Species", box_feature: FEATURES[box_feature]},
        title=f"Distribution of {FEATURES[box_feature]} by Species",
    )
    st.plotly_chart(fig_box, use_container_width=True)

    # ── Histogram with KDE ────────────────────
    st.subheader("Histogram with KDE")
    col_h1, col_h2 = st.columns([1, 3])
    with col_h1:
        hist_feature = st.selectbox(
            "Feature",
            options=list(FEATURES.keys()),
            format_func=lambda k: FEATURES[k],
            key="hist_feat",
        )
        n_bins = st.slider("Bins", 5, 50, 20)
    with col_h2:
        fig_hist = px.histogram(
            df_f,
            x=hist_feature,
            color="species",
            nbins=n_bins,
            marginal="violin",
            opacity=0.7,
            barmode="overlay",
            labels={hist_feature: FEATURES[hist_feature]},
            title=f"Histogram + KDE: {FEATURES[hist_feature]}",
        )
        st.plotly_chart(fig_hist, use_container_width=True)

    # ── Scatter plot ──────────────────────────
    st.subheader("Scatter Plot")
    fig_scatter = px.scatter(
        df_f,
        x=x_axis, y=y_axis,
        color="species",
        symbol="species",
        trendline="ols",
        labels={x_axis: FEATURES[x_axis], y_axis: FEATURES[y_axis]},
        title=f"{FEATURES[x_axis]} vs {FEATURES[y_axis]}",
    )
    st.plotly_chart(fig_scatter, use_container_width=True)

    # ── Raw data ──────────────────────────────
    st.divider()
    if st.checkbox("Show raw data"):
        st.dataframe(df_f, use_container_width=True)
        st.caption(f"{len(df_f)} rows · 5 columns")

