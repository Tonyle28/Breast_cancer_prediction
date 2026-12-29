from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# Resolve files relative to this script so the app runs from any directory
BASE_DIR = Path(__file__).resolve().parent


@st.cache_resource
def load_model():
    model = joblib.load(BASE_DIR / 'breast_cancer_model.pkl')
    scaler = joblib.load(BASE_DIR / 'scaler.pkl')
    feature_names = joblib.load(BASE_DIR / 'feature_names.pkl')
    outlier_bounds = joblib.load(BASE_DIR / 'outlier_bounds.pkl')
    return model, scaler, feature_names, outlier_bounds


@st.cache_data
def get_clean_data():
    data = pd.read_csv(BASE_DIR / 'breast-cancer.csv')
    data = data.drop('id', axis=1)
    data['diagnosis'] = np.where(data['diagnosis'] == 'M', 1, 0)
    return data


def add_sidebar(data):
    st.sidebar.header('Cell Measurements')

    slider_labels = [
        ("Radius (mean)", "radius_mean"),
        ("Texture (mean)", "texture_mean"),
        ("Perimeter (mean)", "perimeter_mean"),
        ("Area (mean)", "area_mean"),
        ("Smoothness (mean)", "smoothness_mean"),
        ("Compactness (mean)", "compactness_mean"),
        ("Concavity (mean)", "concavity_mean"),
        ("Concave points (mean)", "concave points_mean"),
        ("Symmetry (mean)", "symmetry_mean"),
        ("Fractal dimension (mean)", "fractal_dimension_mean"),
        ("Radius (SE)", "radius_se"),
        ("Texture (SE)", "texture_se"),
        ("Perimeter (SE)", "perimeter_se"),
        ("Area (SE)", "area_se"),
        ("Smoothness (SE)", "smoothness_se"),
        ("Compactness (SE)", "compactness_se"),
        ("Concavity (SE)", "concavity_se"),
        ("Concave points (SE)", "concave points_se"),
        ("Symmetry (SE)", "symmetry_se"),
        ("Fractal dimension (SE)", "fractal_dimension_se"),
        ("Radius (worst)", "radius_worst"),
        ("Texture (worst)", "texture_worst"),
        ("Perimeter (worst)", "perimeter_worst"),
        ("Area (worst)", "area_worst"),
        ("Smoothness (worst)", "smoothness_worst"),
        ("Compactness (worst)", "compactness_worst"),
        ("Concavity (worst)", "concavity_worst"),
        ("Concave points (worst)", "concave points_worst"),
        ("Symmetry (worst)", "symmetry_worst"),
        ("Fractal dimension (worst)", "fractal_dimension_worst")
    ]

    input_dict = {}
    for label, key in slider_labels:
        # Use the dataset to set the slider range and default value
        col_data = data[key]
        input_dict[key] = st.sidebar.slider(
            label,
            min_value=float(col_data.min()),
            max_value=float(col_data.max()),
            value=float(col_data.mean()),
            format="%.4f")
    return input_dict


def add_predictions(input_data, model, scaler, feature_names, outlier_bounds):
    try:
        # Put the columns in the same order as during training
        input_df = pd.DataFrame([input_data])[feature_names]

        # Cap outliers using the bounds computed on the training set
        for col in feature_names:
            input_df[col] = input_df[col].clip(
                outlier_bounds[col]['lower'], outlier_bounds[col]['upper'])

        # Standardize the data
        scaled_data = scaler.transform(input_df)

        # Predict
        prediction = model.predict(scaled_data)
        probability = model.predict_proba(scaled_data)

        st.subheader("🔬 Prediction Result")

        col1, col2 = st.columns(2)

        with col1:
            if prediction[0] == 0:
                st.success("✅ **BENIGN**")
                st.markdown(f"### Confidence: {probability[0][0]*100:.2f}%")
            else:
                st.error("⚠️ **MALIGNANT**")
                st.markdown(f"### Confidence: {probability[0][1]*100:.2f}%")

        with col2:
            # Probability chart
            prob_df = pd.DataFrame({
                'Class': ['Benign', 'Malignant'],
                'Probability (%)': [probability[0][0]*100, probability[0][1]*100]
            })
            st.bar_chart(prob_df.set_index('Class'))

        # Show detailed probabilities
        st.write("---")
        st.write("**📊 Detailed probability distribution:**")

        metric_col1, metric_col2 = st.columns(2)
        with metric_col1:
            st.metric(
                label="🟢 Benign",
                value=f"{probability[0][0]*100:.2f}%"
            )
        with metric_col2:
            st.metric(
                label="🔴 Malignant",
                value=f"{probability[0][1]*100:.2f}%"
            )

        st.write("---")
        st.warning("""
        ⚠️ **IMPORTANT NOTICE:**
        - This result is for reference only and comes from an AI model
        - The model reached an F1 score of 99.21% on a single test split (95.96% in cross-validation)
        - Please consult a medical specialist for an accurate diagnosis
        - Do not self-treat based on this result
        """)

        # Model information
        with st.expander("ℹ️ Model information"):
            st.write("""
            **Model:** Logistic Regression

            **Parameters:**
            - Solver: liblinear
            - Penalty: L2 (Ridge)
            - Regularization (C): 0.1
            - Class Weight: Balanced

            **Performance:**
            - Cross-validation F1 (5-fold): 95.96%
            - Test F1 (30% hold-out, seed 42): 99.21%

            **Training data:**
            - Dataset: Breast Cancer Wisconsin (Diagnostic)
            - Samples: 569 patients (70% train / 30% test)
            - Features: 30 features from cell nucleus images
            """)

    except Exception as e:
        st.error(f"❌ An error occurred during prediction: {str(e)}")
        st.info("💡 Please check the input data and the model files")


def main():
    st.set_page_config(
        page_title="Breast Cancer Prediction",
        layout="wide",
        page_icon="🩺"
    )

    # Load the model and data; stop with a clear message if a file is missing
    try:
        model, scaler, feature_names, outlier_bounds = load_model()
        data = get_clean_data()
    except FileNotFoundError as e:
        st.error(f"File not found: {e.filename}. Please make sure the .pkl files and "
                 "breast-cancer.csv are in the same folder as this script.")
        st.stop()

    # Header
    with st.container():
        st.title("🩺 Breast Cancer Prediction with Logistic Regression")
        st.write("""
        This app uses the **Breast Cancer Wisconsin** dataset to support the early diagnosis of breast cancer,
        the most common cancer in women. By analyzing cell nucleus features with
        **Logistic Regression**, it turns complex medical measurements
        into a prediction of whether a tumor is benign or malignant.
        """)
        st.info("💡 **Instructions:** Adjust the sliders on the left to enter the values from the test results, then click the 'PREDICT' button below.")

    # Build the sidebar
    sidebar_data = add_sidebar(data)

    # Main content
    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("📊 Input Data")
        st.write("Some key values from the sliders:")
        st.write("* Note when adjusting: features such as area, perimeter, radius and texture can have a larger effect on the model!")

        # Show the key values
        st.metric("Concave points (mean)", f"{sidebar_data['concave points_mean']:.4f}")
        st.metric("Area (SE)", f"{sidebar_data['area_se']:.4f}")
        st.metric("Radius (worst)", f"{sidebar_data['radius_worst']:.4f}")
        st.metric("Texture (worst)", f"{sidebar_data['texture_worst']:.4f}")
        st.metric("Area (worst)", f"{sidebar_data['area_worst']:.4f}")
        st.metric("Smoothness (worst)", f"{sidebar_data['smoothness_worst']:.4f}")
        st.metric("Concave points (worst)", f"{sidebar_data['concave points_worst']:.4f}")
        st.metric("Symmetry (worst)", f"{sidebar_data['symmetry_worst']:.4f}")

    with col2:
        st.subheader("📋 Information")
        st.write(f" * Number of features entered: **{len(sidebar_data)}**")
        st.write(" * Loaded model: **Logistic Regression**")
        st.write(" * Loaded scaler: **StandardScaler**")
        st.write(" * Model F1: **95.96% (cross-validation), 99.21% (test)**")

    # Predict button
    st.write("---")
    if st.button("🔍 PREDICT", type="primary", width="stretch"):
        with st.spinner("⏳ Analyzing data and predicting..."):
            add_predictions(sidebar_data, model, scaler, feature_names, outlier_bounds)


if __name__ == "__main__":
    main()
