import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Iris AI | Flower Classification",
    page_icon="🌸",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>

    /* -------------------------------------------------------
       GLOBAL
    ------------------------------------------------------- */

    .stApp {
        background: #f7faf8;
    }

    #MainMenu {
        visibility: hidden;
    }

    footer {
        visibility: hidden;
    }

    header {
        background: transparent !important;
    }

    .block-container {
        max-width: 1200px;
        padding-top: 1.5rem;
        padding-bottom: 3rem;
    }


    /* -------------------------------------------------------
       HERO
    ------------------------------------------------------- */

    .hero {
        background:
            linear-gradient(
                135deg,
                #e6f5ed 0%,
                #f8fbf9 55%,
                #edf7f1 100%
            );

        border: 1px solid #d8ebe0;
        border-radius: 28px;
        padding: 48px 50px;
        margin-bottom: 30px;
        position: relative;
        overflow: hidden;
    }

    .hero:after {
        content: "🌸";
        position: absolute;
        right: 45px;
        top: 25px;
        font-size: 100px;
        opacity: 0.12;
    }

    .hero-badge {
        display: inline-block;
        background: #d8eee1;
        color: #176044;
        padding: 7px 15px;
        border-radius: 30px;
        font-size: 13px;
        font-weight: 700;
        letter-spacing: 0.5px;
        margin-bottom: 15px;
    }

    .hero-title {
        font-size: 52px;
        line-height: 1.05;
        font-weight: 850;
        color: #173f35;
        margin: 0;
    }

    .hero-subtitle {
        font-size: 20px;
        color: #61756c;
        margin-top: 15px;
        max-width: 680px;
        line-height: 1.6;
    }

    .hero-note {
        font-size: 14px;
        color: #73857d;
        margin-top: 18px;
    }


    /* -------------------------------------------------------
       SECTION TITLES
    ------------------------------------------------------- */

    .section-label {
        color: #176044;
        font-size: 13px;
        font-weight: 800;
        letter-spacing: 1.5px;
        text-transform: uppercase;
        margin-bottom: 5px;
    }

    .section-title {
        color: #173f35;
        font-size: 30px;
        font-weight: 800;
        margin-top: 0;
        margin-bottom: 8px;
    }

    .section-description {
        color: #718079;
        font-size: 15px;
        margin-bottom: 22px;
    }


    /* -------------------------------------------------------
       CARDS
    ------------------------------------------------------- */

    .card {
        background: #ffffff;
        border: 1px solid #e2ebe5;
        border-radius: 22px;
        padding: 28px;
        box-shadow: 0 8px 30px rgba(30, 65, 50, 0.055);
    }

    .small-card {
        background: #ffffff;
        border: 1px solid #e2ebe5;
        border-radius: 18px;
        padding: 22px;
        height: 100%;
        box-shadow: 0 5px 20px rgba(30, 65, 50, 0.04);
    }


    /* -------------------------------------------------------
       INPUTS
    ------------------------------------------------------- */

    div[data-baseweb="input"] {
        border-radius: 12px;
    }

    div[data-baseweb="input"] > div {
        background: #fbfdfb;
    }

    label {
        font-weight: 650 !important;
        color: #35584c !important;
    }


    /* -------------------------------------------------------
       BUTTONS
    ------------------------------------------------------- */

    .stButton > button {
        width: 100%;
        height: 52px;
        border-radius: 14px;
        border: 0;
        background: #176044;
        color: white;
        font-size: 16px;
        font-weight: 750;
        transition: 0.2s ease;
    }

    .stButton > button:hover {
        background: #0f4d35;
        border: 0;
        color: white;
    }


    /* -------------------------------------------------------
       PREDICTION
    ------------------------------------------------------- */

    .prediction-card {
        background:
            linear-gradient(
                145deg,
                #edf9f1,
                #ffffff
            );

        border: 2px solid #cfe8d8;
        border-radius: 24px;
        padding: 35px 25px;
        text-align: center;
        min-height: 280px;
        display: flex;
        flex-direction: column;
        justify-content: center;
    }

    .prediction-flower {
        font-size: 65px;
        margin-bottom: 5px;
    }

    .prediction-label {
        font-size: 12px;
        font-weight: 800;
        color: #789087;
        letter-spacing: 2px;
        text-transform: uppercase;
    }

    .prediction-name {
        font-size: 42px;
        font-weight: 850;
        color: #176044;
        margin: 5px 0 8px;
    }

    .prediction-description {
        color: #667970;
        font-size: 14px;
        line-height: 1.5;
    }


    /* -------------------------------------------------------
       METRICS
    ------------------------------------------------------- */

    .metric {
        background: white;
        border: 1px solid #e2ebe5;
        border-radius: 18px;
        padding: 22px 15px;
        text-align: center;
        box-shadow: 0 5px 20px rgba(30, 65, 50, 0.04);
    }

    .metric-value {
        color: #176044;
        font-size: 28px;
        font-weight: 850;
    }

    .metric-label {
        color: #7a8982;
        font-size: 12px;
        margin-top: 4px;
    }


    /* -------------------------------------------------------
       SPECIES CARDS
    ------------------------------------------------------- */

    .species {
        background: white;
        border: 1px solid #e2ebe5;
        border-radius: 20px;
        padding: 25px;
        min-height: 190px;
        box-shadow: 0 5px 20px rgba(30, 65, 50, 0.04);
    }

    .species-icon {
        font-size: 38px;
    }

    .species-name {
        color: #173f35;
        font-size: 20px;
        font-weight: 800;
        margin-top: 8px;
    }

    .species-text {
        color: #718079;
        font-size: 14px;
        line-height: 1.6;
    }


    /* -------------------------------------------------------
       PIPELINE
    ------------------------------------------------------- */

    .step {
        background: white;
        border: 1px solid #e2ebe5;
        border-radius: 18px;
        padding: 22px;
        text-align: center;
        min-height: 150px;
    }

    .step-number {
        display: inline-block;
        background: #e5f3ea;
        color: #176044;
        width: 35px;
        height: 35px;
        line-height: 35px;
        border-radius: 50%;
        font-weight: 800;
        margin-bottom: 10px;
    }

    .step-title {
        color: #173f35;
        font-weight: 750;
        font-size: 16px;
    }

    .step-text {
        color: #75847e;
        font-size: 13px;
        line-height: 1.5;
    }


    /* -------------------------------------------------------
       NAVIGATION
    ------------------------------------------------------- */

    .nav-title {
        color: #173f35;
        font-size: 15px;
        font-weight: 750;
    }


    /* -------------------------------------------------------
       FOOTER
    ------------------------------------------------------- */

    .footer {
        text-align: center;
        color: #809088;
        font-size: 13px;
        padding-top: 20px;
        padding-bottom: 10px;
    }


    /* -------------------------------------------------------
       MOBILE
    ------------------------------------------------------- */

    @media (max-width: 768px) {

        .hero {
            padding: 30px 25px;
        }

        .hero-title {
            font-size: 38px;
        }

        .hero-subtitle {
            font-size: 17px;
        }

        .prediction-name {
            font-size: 34px;
        }

    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# LOAD DATASET
# ============================================================

iris = load_iris()

X = iris.data
y = iris.target


# ============================================================
# TRAIN / TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# ============================================================
# FEATURE SCALING
# ============================================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# ============================================================
# FIND BEST K
# ============================================================

k_values = list(range(1, 21))
k_accuracies = []

for k in k_values:

    temp_model = KNeighborsClassifier(
        n_neighbors=k
    )

    temp_model.fit(
        X_train_scaled,
        y_train
    )

    temp_prediction = temp_model.predict(
        X_test_scaled
    )

    temp_accuracy = accuracy_score(
        y_test,
        temp_prediction
    )

    k_accuracies.append(temp_accuracy)


best_index = int(
    np.argmax(k_accuracies)
)

best_k = k_values[best_index]
best_accuracy = k_accuracies[best_index]


# ============================================================
# FINAL MODEL
# ============================================================

model = KNeighborsClassifier(
    n_neighbors=best_k
)

model.fit(
    X_train_scaled,
    y_train
)

test_predictions = model.predict(
    X_test_scaled
)

final_accuracy = accuracy_score(
    y_test,
    test_predictions
)

conf_matrix = confusion_matrix(
    y_test,
    test_predictions
)

report = classification_report(
    y_test,
    test_predictions,
    target_names=iris.target_names,
    output_dict=True
)


# ============================================================
# SESSION STATE
# ============================================================

if "sepal_length" not in st.session_state:
    st.session_state.sepal_length = 5.1

if "sepal_width" not in st.session_state:
    st.session_state.sepal_width = 3.5

if "petal_length" not in st.session_state:
    st.session_state.petal_length = 1.4

if "petal_width" not in st.session_state:
    st.session_state.petal_width = 0.2


# ============================================================
# HEADER / NAVIGATION
# ============================================================

header_left, header_right = st.columns(
    [2.5, 1]
)

with header_left:

    st.markdown(
        """
        <div class="nav-title">
            🌸 IRIS AI
        </div>
        """,
        unsafe_allow_html=True
    )

with header_right:

    page = st.selectbox(
        "Navigate",
        [
            "Predictor",
            "Model",
            "About"
        ],
        label_visibility="collapsed"
    )


# ============================================================
# HERO
# ============================================================

st.markdown(
    """
    <div class="hero">

        <div class="hero-badge">
            MACHINE LEARNING • KNN CLASSIFICATION
        </div>

        <div class="hero-title">
            Iris Flower<br>
            Classification
        </div>

        <div class="hero-subtitle">
            Discover the species of an Iris flower using
            its four physical measurements and a
            K-Nearest Neighbors machine learning model.
        </div>

        <div class="hero-note">
            🌿 Simple input • 🤖 Intelligent prediction • 📊 Explainable results
        </div>

    </div>
    """,
    unsafe_allow_html=True
)


# ============================================================
# PREDICTOR PAGE
# ============================================================

if page == "Predictor":

    st.markdown(
        '<div class="section-label">PREDICTOR</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-title">Identify an Iris flower</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-description">'
        'Enter the four measurements below. The trained KNN '
        'model will classify the flower.'
        '</div>',
        unsafe_allow_html=True
    )


    # --------------------------------------------------------
    # SAMPLE BUTTON
    # --------------------------------------------------------

    sample_col, empty_col = st.columns(
        [1, 4]
    )

    with sample_col:

        if st.button(
            "🎲 Try Sample Flower"
        ):

            st.session_state.sepal_length = 5.1
            st.session_state.sepal_width = 3.5
            st.session_state.petal_length = 1.4
            st.session_state.petal_width = 0.2

            st.rerun()


    st.write("")


    # --------------------------------------------------------
    # INPUT + RESULT
    # --------------------------------------------------------

    input_col, result_col = st.columns(
        [1, 1],
        gap="large"
    )


    # --------------------------------------------------------
    # INPUT CARD
    # --------------------------------------------------------

    with input_col:

        st.markdown(
            '<div class="card">',
            unsafe_allow_html=True
        )

        st.markdown(
            "### 🌿 Flower Measurements"
        )

        st.caption(
            "All measurements are in centimeters."
        )

        sepal_length = st.number_input(
            "Sepal Length",
            min_value=0.0,
            max_value=10.0,
            value=st.session_state.sepal_length,
            step=0.1,
            format="%.1f"
        )

        sepal_width = st.number_input(
            "Sepal Width",
            min_value=0.0,
            max_value=10.0,
            value=st.session_state.sepal_width,
            step=0.1,
            format="%.1f"
        )

        petal_length = st.number_input(
            "Petal Length",
            min_value=0.0,
            max_value=10.0,
            value=st.session_state.petal_length,
            step=0.1,
            format="%.1f"
        )

        petal_width = st.number_input(
            "Petal Width",
            min_value=0.0,
            max_value=10.0,
            value=st.session_state.petal_width,
            step=0.1,
            format="%.1f"
        )

        st.write("")

        classify = st.button(
            "🔍  CLASSIFY FLOWER"
        )

        st.markdown(
            '</div>',
            unsafe_allow_html=True
        )


    # --------------------------------------------------------
    # RESULT CARD
    # --------------------------------------------------------

    with result_col:

        if classify:

            new_flower = np.array(
                [
                    [
                        sepal_length,
                        sepal_width,
                        petal_length,
                        petal_width
                    ]
                ]
            )

            new_flower_scaled = scaler.transform(
                new_flower
            )

            prediction = model.predict(
                new_flower_scaled
            )

            probabilities = model.predict_proba(
                new_flower_scaled
            )[0]

            predicted_index = int(
                prediction[0]
            )

            flower_name = iris.target_names[
                predicted_index
            ].title()

            confidence = (
                probabilities[predicted_index] * 100
            )


            descriptions = {
                "Setosa":
                    "A compact Iris species with "
                    "shorter petals and sepals.",

                "Versicolor":
                    "An intermediate Iris species "
                    "with medium-sized floral features.",

                "Virginica":
                    "A larger Iris species with "
                    "comparatively longer petals."
            }


            st.markdown(
                f"""
                <div class="prediction-card">

                    <div class="prediction-flower">
                        🌸
                    </div>

                    <div class="prediction-label">
                        Predicted Species
                    </div>

                    <div class="prediction-name">
                        {flower_name}
                    </div>

                    <div class="prediction-description">
                        {descriptions[flower_name]}
                    </div>

                </div>
                """,
                unsafe_allow_html=True
            )

            st.write("")

            st.progress(
                min(confidence / 100, 1.0)
            )

            st.markdown(
                f"**Prediction confidence: {confidence:.1f}%**"
            )

        else:

            st.markdown(
                """
                <div class="prediction-card">

                    <div class="prediction-flower">
                        🌱
                    </div>

                    <div class="prediction-label">
                        AI Prediction
                    </div>

                    <div class="prediction-name">
                        Ready
                    </div>

                    <div class="prediction-description">
                        Enter the flower measurements
                        and click <b>Classify Flower</b>
                        to receive a prediction.
                    </div>

                </div>
                """,
                unsafe_allow_html=True
            )


    # --------------------------------------------------------
    # PERFORMANCE
    # --------------------------------------------------------

    st.write("")
    st.markdown(
        '<div class="section-label">MODEL OVERVIEW</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-title">Performance at a glance</div>',
        unsafe_allow_html=True
    )

    m1, m2, m3, m4 = st.columns(4)


    with m1:

        st.markdown(
            f"""
            <div class="metric">
                <div class="metric-value">
                    {final_accuracy * 100:.1f}%
                </div>
                <div class="metric-label">
                    TEST ACCURACY
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )


    with m2:

        st.markdown(
            f"""
            <div class="metric">
                <div class="metric-value">
                    {best_k}
                </div>
                <div class="metric-label">
                    BEST K
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )


    with m3:

        st.markdown(
            """
            <div class="metric">
                <div class="metric-value">
                    150
                </div>
                <div class="metric-label">
                    SAMPLES
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )


    with m4:

        st.markdown(
            """
            <div class="metric">
                <div class="metric-value">
                    4
                </div>
                <div class="metric-label">
                    FEATURES
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )


    # --------------------------------------------------------
    # PIPELINE
    # --------------------------------------------------------

    st.write("")
    st.write("")

    st.markdown(
        '<div class="section-label">MACHINE LEARNING PIPELINE</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-title">How the prediction works</div>',
        unsafe_allow_html=True
    )

    p1, p2, p3, p4 = st.columns(4)


    pipeline = [
        (
            p1,
            "01",
            "Input",
            "Enter the four measurements."
        ),
        (
            p2,
            "02",
            "Scale",
            "Standardize the measurements."
        ),
        (
            p3,
            "03",
            "KNN",
            "Compare with nearby examples."
        ),
        (
            p4,
            "04",
            "Predict",
            "Select the most likely species."
        )
    ]


    for col, number, title, text in pipeline:

        with col:

            st.markdown(
                f"""
                <div class="step">

                    <div class="step-number">
                        {number}
                    </div>

                    <div class="step-title">
                        {title}
                    </div>

                    <div class="step-text">
                        {text}
                    </div>

                </div>
                """,
                unsafe_allow_html=True
            )


# ============================================================
# MODEL PAGE
# ============================================================

elif page == "Model":

    st.markdown(
        '<div class="section-label">MODEL ANALYSIS</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-title">Understand the KNN model</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-description">'
        'Explore how K was selected and how the final model '
        'performed on unseen test data.'
        '</div>',
        unsafe_allow_html=True
    )


    # --------------------------------------------------------
    # MODEL METRICS
    # --------------------------------------------------------

    m1, m2, m3 = st.columns(3)


    with m1:

        st.markdown(
            f"""
            <div class="metric">
                <div class="metric-value">
                    {final_accuracy * 100:.2f}%
                </div>
                <div class="metric-label">
                    FINAL TEST ACCURACY
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )


    with m2:

        st.markdown(
            f"""
            <div class="metric">
                <div class="metric-value">
                    K = {best_k}
                </div>
                <div class="metric-label">
                    SELECTED K
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )


    with m3:

        st.markdown(
            """
            <div class="metric">
                <div class="metric-value">
                    80 / 20
                </div>
                <div class="metric-label">
                    TRAIN / TEST SPLIT
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )


    st.write("")
    st.write("")


    # --------------------------------------------------------
    # K GRAPH
    # --------------------------------------------------------

    left, right = st.columns(
        [1.15, 0.85],
        gap="large"
    )


    with left:

        st.markdown(
            '<div class="card">',
            unsafe_allow_html=True
        )

        st.markdown(
            "### 📈 Choosing the best K"
        )

        st.caption(
            "Accuracy for K values from 1 through 20."
        )

        fig, ax = plt.subplots(
            figsize=(8, 4.5)
        )

        ax.plot(
            k_values,
            k_accuracies,
            marker="o"
        )

        ax.axvline(
            best_k,
            linestyle="--",
            alpha=0.6
        )

        ax.set_xlabel(
            "Number of Neighbors (K)"
        )

        ax.set_ylabel(
            "Accuracy"
        )

        ax.set_xticks(
            k_values
        )

        ax.grid(
            alpha=0.2
        )

        st.pyplot(
            fig,
            use_container_width=True
        )

        st.markdown(
            '</div>',
            unsafe_allow_html=True
        )


    # --------------------------------------------------------
    # K EXPLANATION
    # --------------------------------------------------------

    with right:

        st.markdown(
            '<div class="card">',
            unsafe_allow_html=True
        )

        st.markdown(
            "### 🎯 Why K matters"
        )

        st.write(
            f"""
            The experiment tested K values from **1 to 20**.
            The selected value was **K = {best_k}** because
            it produced the highest test accuracy in this
            train/test experiment.
            """
        )

        st.info(
            "K represents the number of nearby training "
            "examples considered when making a prediction."
        )

        st.markdown(
            '</div>',
            unsafe_allow_html=True
        )


    # --------------------------------------------------------
    # CONFUSION MATRIX
    # --------------------------------------------------------

    st.write("")
    st.markdown(
        '<div class="section-title">Confusion Matrix</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-description">'
        'The confusion matrix shows how the model classified '
        'the three Iris species.'
        '</div>',
        unsafe_allow_html=True
    )


    fig2, ax2 = plt.subplots(
        figsize=(7, 5)
    )

    matrix_display = ax2.imshow(
        conf_matrix
    )

    ax2.set_xticks(
        range(3)
    )

    ax2.set_yticks(
        range(3)
    )

    ax2.set_xticklabels(
        iris.target_names
    )

    ax2.set_yticklabels(
        iris.target_names
    )

    ax2.set_xlabel(
        "Predicted Label"
    )

    ax2.set_ylabel(
        "Actual Label"
    )

    ax2.set_title(
        "Iris Classification Confusion Matrix"
    )


    for i in range(3):

        for j in range(3):

            ax2.text(
                j,
                i,
                conf_matrix[i, j],
                ha="center",
                va="center"
            )


    st.pyplot(
        fig2,
        use_container_width=False
    )


    # --------------------------------------------------------
    # CLASS METRICS
    # --------------------------------------------------------

    st.markdown(
        '<div class="section-title">Classification Metrics</div>',
        unsafe_allow_html=True
    )

    metric_table = pd.DataFrame(
        {
            "Species": iris.target_names,
            "Precision": [
                report[name]["precision"]
                for name in iris.target_names
            ],
            "Recall": [
                report[name]["recall"]
                for name in iris.target_names
            ],
            "F1 Score": [
                report[name]["f1-score"]
                for name in iris.target_names
            ]
        }
    )

    st.dataframe(
        metric_table.style.format(
            {
                "Precision": "{:.2f}",
                "Recall": "{:.2f}",
                "F1 Score": "{:.2f}"
            }
        ),
        use_container_width=True,
        hide_index=True
    )


# ============================================================
# ABOUT PAGE
# ============================================================

else:

    st.markdown(
        '<div class="section-label">ABOUT THE PROJECT</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-title">Iris Flower Classification</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-description">'
        'A supervised machine learning project using '
        'the classic Iris dataset and K-Nearest Neighbors.'
        '</div>',
        unsafe_allow_html=True
    )


    # --------------------------------------------------------
    # PROJECT OBJECTIVE
    # --------------------------------------------------------

    st.markdown(
        '<div class="card">',
        unsafe_allow_html=True
    )

    st.markdown(
        "### 🎯 Project Objective"
    )

    st.write(
        """
        The goal of this project is to classify Iris flowers
        into one of three species using four physical
        measurements:

        **Sepal Length, Sepal Width, Petal Length, and
        Petal Width.**

        A K-Nearest Neighbors classifier is trained on the
        Iris dataset and then used to predict the species
        of previously unseen flowers.
        """
    )

    st.markdown(
        '</div>',
        unsafe_allow_html=True
    )


    st.write("")


    # --------------------------------------------------------
    # SPECIES
    # --------------------------------------------------------

    st.markdown(
        '<div class="section-title">🌺 Iris Species</div>',
        unsafe_allow_html=True
    )

    s1, s2, s3 = st.columns(3)


    species_data = [
        (
            s1,
            "🌼",
            "Setosa",
            "Class 0",
            "Typically has shorter petals and "
            "is relatively easy to distinguish."
        ),
        (
            s2,
            "🌷",
            "Versicolor",
            "Class 1",
            "An intermediate species with "
            "moderate flower measurements."
        ),
        (
            s3,
            "🌺",
            "Virginica",
            "Class 2",
            "Generally has larger measurements "
            "than the other two species."
        )
    ]


    for col, icon, name, class_name, description in species_data:

        with col:

            st.markdown(
                f"""
                <div class="species">

                    <div class="species-icon">
                        {icon}
                    </div>

                    <div class="species-name">
                        {name}
                    </div>

                    <div class="species-text">
                        <b>{class_name}</b><br><br>
                        {description}
                    </div>

                </div>
                """,
                unsafe_allow_html=True
            )


    # --------------------------------------------------------
    # KNN EXPLANATION
    # --------------------------------------------------------

    st.write("")
    st.markdown(
        '<div class="section-title">🤖 What is KNN?</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        """
        <div class="card">

        <p>
        <b>K-Nearest Neighbors (KNN)</b> is a supervised
        machine learning algorithm used for classification.
        </p>

        <p>
        When a new flower is entered, the algorithm measures
        its similarity to flowers in the training dataset.
        It then looks at the nearest examples and uses their
        classes to determine the prediction.
        </p>

        <p>
        The value of <b>K</b> determines how many neighboring
        examples participate in the decision.
        </p>

        </div>
        """,
        unsafe_allow_html=True
    )


    # --------------------------------------------------------
    # WORKFLOW
    # --------------------------------------------------------

    st.write("")
    st.markdown(
        '<div class="section-title">⚙️ Complete ML Workflow</div>',
        unsafe_allow_html=True
    )

    w1, w2, w3, w4 = st.columns(4)


    workflow = [
        (
            w1,
            "01",
            "Dataset",
            "Load the 150 Iris flower samples."
        ),
        (
            w2,
            "02",
            "Preprocess",
            "Split and standardize the features."
        ),
        (
            w3,
            "03",
            "Train",
            "Train the KNN classification model."
        ),
        (
            w4,
            "04",
            "Evaluate",
            "Measure accuracy and classification metrics."
        )
    ]


    for col, number, title, text in workflow:

        with col:

            st.markdown(
                f"""
                <div class="step">

                    <div class="step-number">
                        {number}
                    </div>

                    <div class="step-title">
                        {title}
                    </div>

                    <div class="step-text">
                        {text}
                    </div>

                </div>
                """,
                unsafe_allow_html=True
            )


    # --------------------------------------------------------
    # TECH STACK
    # --------------------------------------------------------

    st.write("")
    st.markdown(
        '<div class="section-title">🛠️ Technology Stack</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        """
        <div class="card">

        🐍 <b>Python</b> — Programming language<br><br>

        📊 <b>Scikit-learn</b> — Machine learning model<br><br>

        🧮 <b>NumPy / Pandas</b> — Data processing<br><br>

        📈 <b>Matplotlib</b> — Model visualization<br><br>

        🌐 <b>Streamlit</b> — Interactive web application

        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.markdown(
    """
    <div class="footer">

        🌸 <b>Iris AI</b><br>

        Iris Flower Classification using
        K-Nearest Neighbors<br><br>

        Built with Python • Scikit-learn • Streamlit

    </div>
    """,
    unsafe_allow_html=True
)
