# Task 02: Train and Compare Models – Breast Cancer Classification

**UpStartInterns Machine Learning Internship**
**Author:** V. Srimathi

## Project Description
This project trains three machine learning models to classify breast tumours as **malignant** (cancerous) or **benign** (non-cancerous), and compares them on the same test data. Recall is given priority because missing a cancer case can delay treatment.

## Dataset Information
- **Name:** Breast Cancer Wisconsin (Diagnostic)
- **Source:** `sklearn.datasets.load_breast_cancer` (originally from the UCI Machine Learning Repository)
- **Samples:** 569 (357 benign, 212 malignant)
- **Features:** 30 numeric measurements of cell nuclei
- **Missing values / duplicate rows:** none
- **Target:** 1 = malignant, 0 = benign (reversed from scikit-learn's default, so that the metrics measure cancer detection)

## Method
- One stratified 80/20 split with `random_state=42` (455 training, 114 testing)
- The same split is used for all models
- Features are standardised for Logistic Regression only, with the scaler fitted on training data

## Algorithms Used
1. Logistic Regression
2. Decision Tree Classifier
3. Random Forest Classifier

## Evaluation Metrics
| Metric | Meaning |
|---|---|
| Accuracy | Share of all predictions that are correct |
| Precision | Of the tumours predicted malignant, how many really are |
| **Recall** | Of the truly malignant tumours, how many are detected |
| F1-score | Balance between Precision and Recall |

## Model Comparison Results
Test set: 114 samples, including 42 malignant cases.

| Model | Accuracy | Precision | Recall | F1-score | Missed cancers | False alarms |
|---|---|---|---|---|---|---|
| **Random Forest** | **0.9737** | **1.0000** | **0.9286** | **0.9630** | 3 | 0 |
| Logistic Regression | 0.9649 | 0.9750 | 0.9286 | 0.9512 | 3 | 1 |
| Decision Tree | 0.9298 | 0.9048 | 0.9048 | 0.9048 | 4 | 4 |

The notebook also shows a comparison bar graph and confusion matrices.

## Final Conclusion
**Random Forest** is the best-performing model in this experiment. It ties with Logistic Regression on Recall (0.9286), and is ahead on F1-score, Precision and Accuracy. The Decision Tree scored lowest on all four metrics.

**Limitations**
- The gap between Random Forest and Logistic Regression is only one test sample, so it does not prove that Random Forest is generally better.
- Results come from a single split and may change with a different one.
- Every model missed at least 3 of 42 cancer cases. This is a learning project and is not suitable for medical diagnosis.

**Possible improvements:** cross-validation, hyperparameter tuning, and adjusting the decision threshold to raise Recall (chosen using training or validation data, not the test set).

## How to Run the Notebook
**Google Colab**
1. Open [Google Colab](https://colab.research.google.com).
2. Choose **File → Upload notebook** and select `task02_train_compare_models.ipynb`.
3. Choose **Runtime → Run all**.

**Jupyter Notebook**
```bash
pip install numpy pandas matplotlib scikit-learn notebook
jupyter notebook task02_train_compare_models.ipynb
```
Then choose **Run → Run All Cells**.

Scores above were generated with scikit-learn 1.9.1. Other versions may give slightly different values.
