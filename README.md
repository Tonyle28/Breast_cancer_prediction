# 🩺 Breast Cancer Prediction

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.8-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.52-FF4B4B?logo=streamlit&logoColor=white)

A machine learning project that classifies breast tumors as **benign** or **malignant** from 30 cell nucleus measurements. It covers the full workflow, from exploratory analysis to an interactive web app.

The final model, a tuned Logistic Regression, caught **63 of 64 malignant tumors** in the held-out test set with **no false alarms**.

![App home screen](images/app-home.png)

## Results

Two models were tuned with 5-fold stratified cross-validation, then evaluated on 171 held-out samples:

| Model | CV F1 | Test F1 | Precision (malignant) | Recall (malignant) | Missed cancers |
|---|---|---|---|---|---|
| **Logistic Regression** | **95.96%** | **99.21%** | **100%** | **98.4%** | **1 of 64** |
| Decision Tree | 90.37% | 91.67% | 98.2% | 85.9% | 9 of 64 |

Missing a cancer is the most costly mistake here, so the number of missed cases mattered as much as F1 when choosing the model. The cross-validation score is the more realistic guide to performance on new data, because the test score comes from a single split.

## How it works

1. **Explore:** check class balance (357 benign, 212 malignant), distributions, outliers and correlations.
2. **Split:** 70% train and 30% test, stratified by diagnosis.
3. **Cap outliers:** limit extreme values with the IQR rule instead of deleting rows, which keeps all 569 samples.
4. **Scale:** standardize every feature. Capping bounds and scaling are learned from the training set only, so nothing leaks from the test set.
5. **Tune:** search hyperparameters with `RandomizedSearchCV`, optimizing F1.
6. **Deploy:** save the model and preprocessing steps, then serve them with Streamlit.

**Why Logistic Regression with L2?** Radius, perimeter and area are almost perfectly correlated. L2 regularization handles this by shrinking coefficients without dropping features. The final settings are `C=0.1`, `penalty=l2` and `class_weight=balanced`.

## Run it locally

Requires Python 3.11 or later.

```bash
git clone https://github.com/Tonyle28/Breast_cancer_prediction.git
cd Breast_cancer_prediction

python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m streamlit run streamlit_application.py
```

Then open http://localhost:8501, adjust the sliders and click **PREDICT**.

![Prediction result](images/app-result.png)

## Project structure

| File | Description |
|---|---|
| `streamlit_application.py` | Web app |
| `ML09_gg_collab.ipynb` | Analysis, training and evaluation (built for Google Colab) |
| `breast-cancer.csv` | Dataset |
| `breast_cancer_model.pkl` | Trained Logistic Regression model |
| `scaler.pkl`, `outlier_bounds.pkl`, `feature_names.pkl` | Saved preprocessing steps |
| `ML09_Report.pdf` | Full project report (in Vietnamese) |
| `requirements.txt` | Python dependencies |

To retrain the model, open the notebook in Colab, change the dataset path in the third cell to your own copy of `breast-cancer.csv`, and run all cells.

## Dataset

[Breast Cancer Wisconsin (Diagnostic)](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic): 569 samples taken by fine needle aspiration. Ten properties of the cell nuclei, such as radius, texture and concavity, are each recorded as a mean, a standard error and a "worst" (largest) value.

## Limitations

- The dataset is small and comes from a single source, so results may not carry over to other hospitals or populations.
- The test set was used to compare the two models as well as to report the final score, which can make that score slightly optimistic.
- The model has not been clinically validated.

> ⚠️ **This is an educational project, not a medical device.** Do not use it to diagnose or treat any condition. Always consult a qualified doctor.

## Presentation

🎥 [Watch the project presentation](https://drive.google.com/file/d/1vA-v5xZIxJqWdxfuR2XaBB8_BZjyuR1-/view?usp=sharing)

## Author

**Tony Le** · [@Tonyle28](https://github.com/Tonyle28)
