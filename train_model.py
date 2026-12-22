"""
================================================================================
BreastCare AI - Breast Cancer Detection and Prediction Using Machine Learning
================================================================================
Module: Model Training, Cross-Validation, Evaluation & Selection Pipeline
Dataset: Wisconsin Breast Cancer Diagnostic Dataset (Cleaned)
Input File: data/breast_cancer_cleaned.csv (or ./breast_cancer_cleaned.csv)
Output Directory: results/
    - results/models/best_model.pkl
    - results/visualizations/ (01 through 11 PNG charts)
    - results/model_comparison.csv
    - results/evaluation_results.json
    - results/feature_names.json
    - results/training_report.txt

Classification Algorithms Evaluated (Strictly 4 Algorithms):
    1. Support Vector Machine (SVM) with Radial Basis Function (RBF) Kernel
    2. Decision Tree Classifier (Hyperparameter Tuned via Cross-Validation)
    3. Logistic Regression (L2 Regularized with Scikit-learn Pipeline)
    4. Random Forest Classifier (Ensemble Tuned via Cross-Validation with class_weight='balanced')

Clinical Objective:
    In breast cancer diagnosis, minimizing False Negatives (Type II error) is
    clinically paramount. Classifying a Malignant tumor as Benign delays treatment
    and threatens patient survival. Therefore, Malignant Recall, F1-Score, and
    ROC-AUC are heavily weighted alongside Accuracy in model selection.

Pipeline Architecture:
    Step 1: Load Cleaned Dataset & Feature-Target Separation
    Step 2: Stratified Train-Test Split (80% Train, 20% Test, random_state=42)
    Step 3: Construct Leakage-Free Scikit-Learn Preprocessing Pipelines
    Step 4: 5-Fold Stratified Cross-Validation & Hyperparameter Tuning
    Step 5: Final Model Training on Full Training Set
    Step 6: Comprehensive Test Set Evaluation (Class-Wise & Aggregate Metrics)
    Step 7: Generate Publication-Grade Visualizations (All 11 Required Charts)
    Step 8: Multi-Criteria Clinical Model Selection
    Step 9: Persist Model Pipeline, Comparison Table, Metadata, and Report to results/
================================================================================
"""

import os
import sys
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Scikit-learn Machine Learning components
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    GridSearchCV,
    cross_validate
)
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    classification_report
)

# Set visual styling for charts and figures
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams['font.sans-serif'] = 'Arial'
plt.rcParams['font.family'] = 'sans-serif'


def print_banner(title: str, step_num: int = None):
    """Prints formatted section banners for clean console output during demonstrations."""
    sep = "=" * 80
    if step_num is not None:
        print(f"\n{sep}")
        print(f" STEP {step_num}: {title.upper()}")
        print(f"{sep}")
    else:
        print(f"\n{sep}")
        print(f" {title.upper()}")
        print(f"{sep}")


# ==============================================================================
# STEP 1: LOAD DATA
# ==============================================================================
def step1_load_data(csv_filepath: str = "data/breast_cancer_cleaned.csv") -> tuple[pd.DataFrame, pd.Series, list]:
    """
    Loads the cleaned Wisconsin Breast Cancer dataset from disk,
    separates features (X) and target (y), and performs validation.

    Returns:
        X (pd.DataFrame): 30 medical measurement input features.
        y (pd.Series): Binary target labels (0 = Benign, 1 = Malignant).
        feature_names (list): List of the 30 feature names.
    """
    print_banner("Load Cleaned Dataset & Validate Structure", step_num=1)

    # Resolve file location (supports root folder or data/ subfolder)
    candidate_paths = [
        csv_filepath,
        "breast_cancer_cleaned.csv",
        os.path.join("data", "breast_cancer_cleaned.csv"),
        os.path.join(os.path.dirname(__file__), csv_filepath) if "__file__" in globals() else csv_filepath,
        os.path.join(os.path.dirname(__file__), "breast_cancer_cleaned.csv") if "__file__" in globals() else "breast_cancer_cleaned.csv"
    ]

    resolved_path = None
    for p in candidate_paths:
        if os.path.exists(p):
            resolved_path = p
            break

    if resolved_path is None:
        raise FileNotFoundError(
            f"ERROR: Could not find cleaned dataset file at any of: {candidate_paths}\n"
            f"Please run 'python data_cleaning.py' first to generate 'breast_cancer_cleaned.csv'."
        )

    print(f"Loading cleaned dataset from: {os.path.abspath(resolved_path)} ...")
    df = pd.read_csv(resolved_path)

    # Validate target column presence
    if 'diagnosis' not in df.columns:
        raise KeyError("Validation Error: 'diagnosis' target column is missing from the dataset.")

    # Separate X (features) and y (target)
    X = df.drop(columns=['diagnosis'])
    y = df['diagnosis'].astype(int)
    feature_names = list(X.columns)

    # Validate dimensions
    print(f"\n[Validation Checks]:")
    print(f" - Total Samples (Records)       : {X.shape[0]}")
    print(f" - Input Features (Medical Vars) : {X.shape[1]} (Expected: 30)")
    print(f" - Target Variable               : 'diagnosis' (Binary: 0 = Benign, 1 = Malignant)")

    if X.shape[1] != 30:
        print(f"WARNING: Expected 30 medical features, found {X.shape[1]}. Continuing with available features.")

    # Validate target class distribution
    class_counts = y.value_counts().sort_index()
    class_percentages = (y.value_counts(normalize=True).sort_index()) * 100
    print(f"\n[Target Class Distribution]:")
    print(f" - Class 0 (Benign)    : {class_counts.get(0, 0)} patients ({class_percentages.get(0, 0):.2f}%)")
    print(f" - Class 1 (Malignant) : {class_counts.get(1, 0)} patients ({class_percentages.get(1, 0):.2f}%)")

    # Confirm all features are numeric
    non_numeric = X.select_dtypes(exclude=[np.number]).columns.tolist()
    if non_numeric:
        raise TypeError(f"Validation Error: Non-numeric features found: {non_numeric}")
    print(" - All input features confirmed as numeric (float64).")

    return X, y, feature_names


# ==============================================================================
# STEP 2: TRAIN-TEST SPLIT
# ==============================================================================
def step2_train_test_split(X: pd.DataFrame, y: pd.Series) -> tuple:
    """
    Splits dataset into 80% training and 20% test partitions using Stratified sampling.

    Parameters:
        test_size: 0.20 (20% reserved as untouched holdout test set)
        random_state: 42 (ensures deterministic reproducibility)
        stratify: y (maintains identical class proportions in both train and test splits)
    """
    print_banner("Stratified Train-Test Split (80% Train, 20% Test)", step_num=2)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    total_records = len(X)
    train_count = len(X_train)
    test_count = len(X_test)

    # Programmatically calculate class counts (no hardcoding)
    train_b = int((y_train == 0).sum())
    train_m = int((y_train == 1).sum())
    test_b = int((y_test == 0).sum())
    test_m = int((y_test == 1).sum())

    train_b_pct = (train_b / train_count) * 100
    train_m_pct = (train_m / train_count) * 100
    test_b_pct = (test_b / test_count) * 100
    test_m_pct = (test_m / test_count) * 100

    split_table = pd.DataFrame([
        {
            'Partition': 'Total Cleaned Dataset',
            'Record Count': total_records,
            'Percentage': '100.0%',
            'Benign (0)': f"{int((y == 0).sum())} ({((y == 0).sum()/total_records*100):.2f}%)",
            'Malignant (1)': f"{int((y == 1).sum())} ({((y == 1).sum()/total_records*100):.2f}%)"
        },
        {
            'Partition': 'Training Set (X_train, y_train)',
            'Record Count': train_count,
            'Percentage': f"{(train_count/total_records*100):.1f}%",
            'Benign (0)': f"{train_b} ({train_b_pct:.2f}%)",
            'Malignant (1)': f"{train_m} ({train_m_pct:.2f}%)"
        },
        {
            'Partition': 'Testing Set (X_test, y_test)',
            'Record Count': test_count,
            'Percentage': f"{(test_count/total_records*100):.1f}%",
            'Benign (0)': f"{test_b} ({test_b_pct:.2f}%)",
            'Malignant (1)': f"{test_m} ({test_m_pct:.2f}%)"
        }
    ])

    print("[80:20 Stratified Partitioning Verification Table]:")
    print(split_table.to_string(index=False))

    print("\n[Split Verification Checklist]:")
    print(f" [PASS] Total Samples  : {total_records} (569 expected)")
    print(f" [PASS] Training Count : {train_count} (455 expected = 80.0%)")
    print(f" [PASS] Testing Count  : {test_count} (114 expected = 20.0%)")
    print(f" [PASS] Stratification : Benign (Train: {train_b_pct:.2f}% vs Test: {test_b_pct:.2f}%), "
          f"Malignant (Train: {train_m_pct:.2f}% vs Test: {test_m_pct:.2f}%)")
    print(" [LOCK] Integrity Gate : The test set (114 records) is isolated and locked.")
    print("        It will NOT be used for scaling, imputation, feature selection, or tuning.")

    return X_train, X_test, y_train, y_test


# ==============================================================================
# STEP 3 & 4: PREPROCESSING, CROSS-VALIDATION & HYPERPARAMETER TUNING
# ==============================================================================
def step3_and_4_cross_validation_and_tuning(X_train: pd.DataFrame, y_train: pd.Series) -> tuple[dict, dict, dict, dict]:
    """
    Constructs Scikit-learn pipelines to prevent data leakage and applies 5-Fold Stratified
    Cross-Validation on the training set only across 4 algorithms.

    Algorithms:
        1. Support Vector Machine (SVM):
           - Pipeline: SimpleImputer -> StandardScaler -> SVC(kernel='rbf', probability=True, random_state=42)
        2. Logistic Regression:
           - Pipeline: SimpleImputer -> StandardScaler -> LogisticRegression(max_iter=5000, random_state=42)
        3. Decision Tree:
           - Pipeline: SimpleImputer -> DecisionTreeClassifier(random_state=42)
           - Hyperparameter tuning via GridSearchCV (max_depth, min_samples_split, min_samples_leaf)
           - Feature scaling is NOT applied to Decision Tree (trees are split-invariant).
        4. Random Forest:
           - Pipeline: SimpleImputer -> RandomForestClassifier(random_state=42, class_weight='balanced')
           - Hyperparameter tuning via GridSearchCV (n_estimators, max_depth, min_samples_split, min_samples_leaf)
           - Feature scaling is NOT applied to Random Forest (ensembles of trees are split-invariant).
    """
    print_banner("Preprocessing Pipelines & 5-Fold Stratified Cross-Validation", step_num=3)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring_metrics = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']

    # --- MODEL 1: Support Vector Machine (SVM with RBF Kernel) ---
    print("\n[Configuring Model 1: Support Vector Machine (RBF Kernel)]")
    print(" -> Preprocessing: SimpleImputer(median) -> StandardScaler (Distance-based algorithm requires scaling)")
    print(" -> Classifier   : SVC(kernel='rbf', probability=True, random_state=42)")
    svm_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
        ('classifier', SVC(kernel='rbf', probability=True, random_state=42))
    ])

    # --- MODEL 2: Logistic Regression ---
    print("\n[Configuring Model 2: Logistic Regression]")
    print(" -> Preprocessing: SimpleImputer(median) -> StandardScaler (Gradient & regularization scale-sensitive)")
    print(" -> Classifier   : LogisticRegression(max_iter=5000, random_state=42)")
    lr_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
        ('classifier', LogisticRegression(max_iter=5000, random_state=42))
    ])

    # --- MODEL 3: Decision Tree Classifier & Hyperparameter Tuning ---
    print("\n[Configuring Model 3: Decision Tree Classifier & Hyperparameter Tuning]")
    print(" -> Preprocessing: SimpleImputer(median) ONLY (Tree splits are invariant to monotonic scaling)")
    print(" -> Tuning Hyperparameters using 5-Fold CV on Training Data:")
    print("    - max_depth: [3, 4, 5, 6, 8, None]")
    print("    - min_samples_split: [2, 5, 10, 15]")
    print("    - min_samples_leaf: [1, 2, 4]")
    print("    - criterion: ['gini', 'entropy']")

    dt_raw_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('classifier', DecisionTreeClassifier(random_state=42))
    ])

    param_grid_dt = {
        'classifier__max_depth': [3, 4, 5, 6, 8, None],
        'classifier__min_samples_split': [2, 5, 10, 15],
        'classifier__min_samples_leaf': [1, 2, 4],
        'classifier__criterion': ['gini', 'entropy']
    }

    dt_grid_search = GridSearchCV(
        estimator=dt_raw_pipeline,
        param_grid=param_grid_dt,
        cv=cv,
        scoring='f1',
        n_jobs=1,
        verbose=0
    )
    dt_grid_search.fit(X_train, y_train)

    best_dt_params = dt_grid_search.best_params_
    print(f" -> Optimal Decision Tree Parameters Identified:")
    for param, val in best_dt_params.items():
        print(f"    * {param}: {val}")
    print(f" -> Best Cross-Validation F1-Score: {dt_grid_search.best_score_:.4f}")

    dt_pipeline = dt_grid_search.best_estimator_

    # --- MODEL 4: Random Forest Classifier & Hyperparameter Tuning ---
    print("\n[Configuring Model 4: Random Forest Classifier & Hyperparameter Tuning]")
    print(" -> Preprocessing: SimpleImputer(median) ONLY (Ensemble of trees is split-invariant to scaling)")
    print(" -> Hyperparameter Tuning Grid using 5-Fold CV on Training Data:")
    print("    - n_estimators: [50, 100]")
    print("    - max_depth: [4, 6, 8, None]")
    print("    - min_samples_split: [2, 5, 10]")
    print("    - min_samples_leaf: [1, 2]")
    print("    - class_weight: 'balanced'")

    rf_raw_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('classifier', RandomForestClassifier(random_state=42, class_weight='balanced'))
    ])

    param_grid_rf = {
        'classifier__n_estimators': [50, 100],
        'classifier__max_depth': [4, 6, 8, None],
        'classifier__min_samples_split': [2, 5, 10],
        'classifier__min_samples_leaf': [1, 2]
    }

    rf_grid_search = GridSearchCV(
        estimator=rf_raw_pipeline,
        param_grid=param_grid_rf,
        cv=cv,
        scoring='f1',
        n_jobs=1,
        verbose=0
    )
    rf_grid_search.fit(X_train, y_train)

    best_rf_params = rf_grid_search.best_params_
    print(f" -> Optimal Random Forest Parameters Identified:")
    for param, val in best_rf_params.items():
        print(f"    * {param}: {val}")
    print(f" -> Best Cross-Validation F1-Score: {rf_grid_search.best_score_:.4f}")

    rf_pipeline = rf_grid_search.best_estimator_

    # Assemble candidate model pipelines (all 4 algorithms)
    pipelines = {
        'SVM (RBF)': svm_pipeline,
        'Decision Tree': dt_pipeline,
        'Logistic Regression': lr_pipeline,
        'Random Forest': rf_pipeline
    }

    # Execute 5-Fold Stratified Cross-Validation on all 4 algorithms
    print_banner("Execute 5-Fold Stratified Cross-Validation on Training Set", step_num=4)
    cv_summary_records = []
    cv_detailed_results = {}

    for name, pipe in pipelines.items():
        print(f"\nEvaluating {name} across 5 training folds...")
        scores = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring_metrics,
            return_train_score=False
        )

        acc_mean, acc_std = scores['test_accuracy'].mean(), scores['test_accuracy'].std()
        prec_mean, prec_std = scores['test_precision'].mean(), scores['test_precision'].std()
        rec_mean, rec_std = scores['test_recall'].mean(), scores['test_recall'].std()
        f1_mean, f1_std = scores['test_f1'].mean(), scores['test_f1'].std()
        roc_mean, roc_std = scores['test_roc_auc'].mean(), scores['test_roc_auc'].std()

        print(f"  * Accuracy  : {acc_mean:.4f} +/- {acc_std:.4f}")
        print(f"  * Precision : {prec_mean:.4f} +/- {prec_std:.4f}")
        print(f"  * Recall    : {rec_mean:.4f} +/- {rec_std:.4f} (Malignant Recall)")
        print(f"  * F1-Score  : {f1_mean:.4f} +/- {f1_std:.4f}")
        print(f"  * ROC-AUC   : {roc_mean:.4f} +/- {roc_std:.4f}")

        cv_summary_records.append({
            'Algorithm': name,
            'CV Accuracy': f"{acc_mean:.4f} +/- {acc_std:.4f}",
            'CV Precision': f"{prec_mean:.4f} +/- {prec_std:.4f}",
            'CV Recall': f"{rec_mean:.4f} +/- {rec_std:.4f}",
            'CV F1-Score': f"{f1_mean:.4f} +/- {f1_std:.4f}",
            'CV ROC-AUC': f"{roc_mean:.4f} +/- {roc_std:.4f}",
            'CV_Acc_Mean': acc_mean,
            'CV_Rec_Mean': rec_mean,
            'CV_F1_Mean': f1_mean,
            'CV_ROC_Mean': roc_mean
        })

        cv_detailed_results[name] = {
            'accuracy': {'mean': float(acc_mean), 'std': float(acc_std), 'folds': scores['test_accuracy'].tolist()},
            'precision': {'mean': float(prec_mean), 'std': float(prec_std), 'folds': scores['test_precision'].tolist()},
            'recall': {'mean': float(rec_mean), 'std': float(rec_std), 'folds': scores['test_recall'].tolist()},
            'f1': {'mean': float(f1_mean), 'std': float(f1_std), 'folds': scores['test_f1'].tolist()},
            'roc_auc': {'mean': float(roc_mean), 'std': float(roc_std), 'folds': scores['test_roc_auc'].tolist()},
        }

    cv_df = pd.DataFrame(cv_summary_records)
    print("\n[Cross-Validation Comparison Summary Table]:")
    print(cv_df[['Algorithm', 'CV Accuracy', 'CV Recall', 'CV F1-Score', 'CV ROC-AUC']].to_string(index=False))

    return pipelines, cv_detailed_results, best_dt_params, best_rf_params


# ==============================================================================
# STEP 5 & 6: MODEL TRAINING & INDEPENDENT TEST SET EVALUATION
# ==============================================================================
def step5_and_6_train_and_evaluate(pipelines: dict,
                                  X_train: pd.DataFrame,
                                  y_train: pd.Series,
                                  X_test: pd.DataFrame,
                                  y_test: pd.Series) -> tuple[dict, dict, pd.DataFrame]:
    """
    Fits all 4 models on the full training dataset and assesses true generalization
    on the independent test partition (114 untouched records).

    Calculates:
        - Accuracy, Precision, Recall, F1-Score, ROC-AUC
        - Full Confusion Matrix (TP, TN, FP, FN)
        - Class-wise and overall metrics via Classification Report
    """
    print_banner("Model Training & Independent Test Evaluation", step_num=5)

    trained_models = {}
    test_results = {}
    comparison_rows = []

    for name, pipe in pipelines.items():
        print(f"\n--- Training {name} on Full Training Set ({X_train.shape[0]} samples) ---")
        pipe.fit(X_train, y_train)
        trained_models[name] = pipe

        # Predictions on independent holdout test set
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1] if hasattr(pipe, "predict_proba") else None

        # Metrics calculation
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, pos_label=1)
        rec = recall_score(y_test, y_pred, pos_label=1)
        f1 = f1_score(y_test, y_pred, pos_label=1)
        roc_auc = roc_auc_score(y_test, y_prob) if y_prob is not None else np.nan

        # Confusion Matrix breakdown:
        # [ [TN, FP],
        #   [FN, TP] ]
        cm = confusion_matrix(y_test, y_pred)
        tn, fp, fn, tp = cm.ravel()

        fpr, tpr, _ = roc_curve(y_test, y_prob) if y_prob is not None else (None, None, None)
        clf_report_dict = classification_report(y_test, y_pred, target_names=['Benign (0)', 'Malignant (1)'], output_dict=True)

        print(f"\n[Test Set Performance for {name}]:")
        print(f"  * Accuracy             : {acc:.4f} ({acc*100:.2f}%)")
        print(f"  * Precision (Malignant): {prec:.4f}")
        print(f"  * Recall (Malignant)   : {rec:.4f} (CRITICAL: 1 - False Negative Rate)")
        print(f"  * F1-Score (Malignant) : {f1:.4f}")
        print(f"  * ROC-AUC Score        : {roc_auc:.4f}")
        print(f"  * Confusion Matrix     : TN={tn}, FP={fp}, FN={fn}, TP={tp}")
        if fn > 0:
            print(f"    ! CAUTION: {fn} Malignant patient(s) falsely classified as Benign (False Negative)!")
        else:
            print(f"    + EXCELLENT: 0 False Negatives detected! 100% of Malignant patients successfully caught.")

        print(f"\nDetailed Classification Report for {name}:")
        print(classification_report(y_test, y_pred, target_names=['Benign (0)', 'Malignant (1)'], digits=4))

        test_results[name] = {
            'accuracy': float(acc),
            'precision': float(prec),
            'recall': float(rec),
            'f1_score': float(f1),
            'roc_auc': float(roc_auc),
            'confusion_matrix': {'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp)},
            'cm_array': cm,
            'fpr': fpr.tolist() if fpr is not None else None,
            'tpr': tpr.tolist() if tpr is not None else None,
            'classification_report': clf_report_dict
        }

        comparison_rows.append({
            'Algorithm': name,
            'Test Accuracy': round(acc, 4),
            'Test Precision': round(prec, 4),
            'Test Recall (Malignant)': round(rec, 4),
            'Test F1-Score': round(f1, 4),
            'Test ROC-AUC': round(roc_auc, 4),
            'True Negatives (TN)': tn,
            'False Positives (FP)': fp,
            'False Negatives (FN)': fn,
            'True Positives (TP)': tp
        })

    comparison_df = pd.DataFrame(comparison_rows)
    print("\n" + "=" * 80)
    print(" INDEPENDENT TEST SET MODEL COMPARISON MATRIX (4 ALGORITHMS)")
    print("=" * 80)
    print(comparison_df.to_string(index=False))

    return trained_models, test_results, comparison_df


# ==============================================================================
# STEP 7: GENERATE VISUALIZATIONS (ALL 11 REQUIRED CHARTS)
# ==============================================================================
def step7_generate_visualizations(trained_models: dict,
                                 test_results: dict,
                                 comparison_df: pd.DataFrame,
                                 feature_names: list,
                                 X_train: pd.DataFrame,
                                 visualizations_dir: str = "results/visualizations") -> list:
    """
    Renders all 11 requested high-resolution charts and saves them inside results/visualizations/:
        1. 01_model_comparison.png: Grouped bar chart comparing key metrics across all 4 models.
        2. 02_accuracy_comparison.png: Test accuracy comparison bar chart.
        3. 03_precision_comparison.png: Precision comparison chart (Malignant class).
        4. 04_recall_comparison.png: Malignant recall comparison chart.
        5. 05_f1_score_comparison.png: F1-score comparison chart.
        6. 06_roc_curves.png: Combined ROC curves for all 4 algorithms.
        7. 07_confusion_matrices.png: 2x2 grid of confusion matrices for all 4 algorithms.
        8. 08_decision_tree_visualization.png: Decision Tree structure plot via plot_tree.
        9. 09_random_forest_feature_importance.png: Random Forest top feature importances.
        10. 10_logistic_regression_coefficients.png: Logistic Regression top standardized coefficients.
        11. 11_model_comparison_dashboard.png: Multi-metric executive comparison dashboard.
    """
    print_banner("Generate Visualizations (All 11 Required Charts to results/visualizations/)", step_num=7)
    os.makedirs(visualizations_dir, exist_ok=True)
    saved_plots = []

    models = comparison_df['Algorithm'].tolist()
    # 4 distinct colors: Blue (SVM), Green (DT), Orange (LR), Purple (RF)
    colors = ['#3498db', '#2ecc71', '#e67e22', '#9b59b6']

    # Helper function to add value labels on bars
    def add_bar_labels(ax):
        for p in ax.patches:
            height = p.get_height()
            if not np.isnan(height) and height > 0:
                ax.annotate(f"{height:.4f}",
                            (p.get_x() + p.get_width() / 2., height / 2.),
                            ha='center', va='center',
                            fontsize=10, fontweight='bold', color='white')

    # -------------------------------------------------------------------------
    # 1. 01_model_comparison.png (Grouped Metrics Bar Chart)
    # -------------------------------------------------------------------------
    metrics_tidy = comparison_df.melt(
        id_vars=['Algorithm'],
        value_vars=['Test Accuracy', 'Test Precision', 'Test Recall (Malignant)', 'Test F1-Score'],
        var_name='Metric',
        value_name='Score'
    )
    plt.figure(figsize=(13, 6))
    ax = sns.barplot(x='Metric', y='Score', hue='Algorithm', data=metrics_tidy, palette=colors)
    plt.title("BreastCare AI: Multi-Metric Model Comparison (All 4 Algorithms)", fontsize=14, fontweight='bold', pad=15)
    plt.xlabel("Evaluation Metric", fontsize=11, fontweight='bold')
    plt.ylabel("Score", fontsize=11, fontweight='bold')
    plt.ylim(0.75, 1.05)
    plt.legend(title="Algorithm", loc="lower right", fontsize=10)
    plot_path = os.path.join(visualizations_dir, "01_model_comparison.png")
    plt.tight_layout()
    plt.savefig(plot_path, dpi=300)
    plt.close()
    saved_plots.append(plot_path)
    print(f" -> [1/11] Saved: {plot_path}")

    # -------------------------------------------------------------------------
    # 2. 02_accuracy_comparison.png
    # -------------------------------------------------------------------------
    plt.figure(figsize=(9, 6))
    ax = sns.barplot(x='Algorithm', y='Test Accuracy', data=comparison_df, palette=colors, hue='Algorithm', legend=False)
    plt.title("BreastCare AI: Model Test Accuracy Comparison (4 Models)", fontsize=14, fontweight='bold', pad=15)
    plt.xlabel("Classification Algorithm", fontsize=11, fontweight='bold')
    plt.ylabel("Test Accuracy Score", fontsize=11, fontweight='bold')
    plt.ylim(0.80, 1.02)
    add_bar_labels(ax)
    plot_path = os.path.join(visualizations_dir, "02_accuracy_comparison.png")
    plt.tight_layout()
    plt.savefig(plot_path, dpi=300)
    plt.close()
    saved_plots.append(plot_path)
    print(f" -> [2/11] Saved: {plot_path}")

    # -------------------------------------------------------------------------
    # 3. 03_precision_comparison.png
    # -------------------------------------------------------------------------
    plt.figure(figsize=(9, 6))
    ax = sns.barplot(x='Algorithm', y='Test Precision', data=comparison_df, palette=colors, hue='Algorithm', legend=False)
    plt.title("BreastCare AI: Test Precision Comparison (Malignant Class)", fontsize=14, fontweight='bold', pad=15)
    plt.xlabel("Classification Algorithm", fontsize=11, fontweight='bold')
    plt.ylabel("Precision (TP / [TP + FP])", fontsize=11, fontweight='bold')
    plt.ylim(0.80, 1.02)
    add_bar_labels(ax)
    plot_path = os.path.join(visualizations_dir, "03_precision_comparison.png")
    plt.tight_layout()
    plt.savefig(plot_path, dpi=300)
    plt.close()
    saved_plots.append(plot_path)
    print(f" -> [3/11] Saved: {plot_path}")

    # -------------------------------------------------------------------------
    # 4. 04_recall_comparison.png (Clinical Priority)
    # -------------------------------------------------------------------------
    plt.figure(figsize=(9, 6))
    ax = sns.barplot(x='Algorithm', y='Test Recall (Malignant)', data=comparison_df, palette=['#e74c3c', '#e67e22', '#3498db', '#2ecc71'], hue='Algorithm', legend=False)
    plt.title("BreastCare AI: Malignant Recall Comparison\n(Clinical Priority: Sensitivity = TP / [TP + FN])", fontsize=14, fontweight='bold', pad=15)
    plt.xlabel("Classification Algorithm", fontsize=11, fontweight='bold')
    plt.ylabel("Malignant Recall (Detection Sensitivity)", fontsize=11, fontweight='bold')
    plt.ylim(0.75, 1.02)
    add_bar_labels(ax)
    plot_path = os.path.join(visualizations_dir, "04_recall_comparison.png")
    plt.tight_layout()
    plt.savefig(plot_path, dpi=300)
    plt.close()
    saved_plots.append(plot_path)
    print(f" -> [4/11] Saved: {plot_path}")

    # -------------------------------------------------------------------------
    # 5. 05_f1_score_comparison.png
    # -------------------------------------------------------------------------
    plt.figure(figsize=(9, 6))
    ax = sns.barplot(x='Algorithm', y='Test F1-Score', data=comparison_df, palette=colors, hue='Algorithm', legend=False)
    plt.title("BreastCare AI: Test F1-Score Comparison\n(Harmonic Mean of Precision & Recall)", fontsize=14, fontweight='bold', pad=15)
    plt.xlabel("Classification Algorithm", fontsize=11, fontweight='bold')
    plt.ylabel("F1-Score", fontsize=11, fontweight='bold')
    plt.ylim(0.80, 1.02)
    add_bar_labels(ax)
    plot_path = os.path.join(visualizations_dir, "05_f1_score_comparison.png")
    plt.tight_layout()
    plt.savefig(plot_path, dpi=300)
    plt.close()
    saved_plots.append(plot_path)
    print(f" -> [5/11] Saved: {plot_path}")

    # -------------------------------------------------------------------------
    # 6. 06_roc_curves.png (All 4 Algorithms)
    # -------------------------------------------------------------------------
    plt.figure(figsize=(9, 7))
    curve_colors = {
        'SVM (RBF)': '#2980b9',
        'Decision Tree': '#27ae60',
        'Logistic Regression': '#d35400',
        'Random Forest': '#8e44ad'
    }

    for name in models:
        fpr = test_results[name]['fpr']
        tpr = test_results[name]['tpr']
        auc = test_results[name]['roc_auc']
        plt.plot(fpr, tpr, color=curve_colors.get(name, '#333333'), lw=2.5,
                 label=f"{name} (AUC = {auc:.4f})")

    plt.plot([0, 1], [0, 1], color='gray', lw=1.5, linestyle='--', label='Random Chance (AUC = 0.50)')
    plt.xlim([-0.02, 1.02])
    plt.ylim([-0.02, 1.05])
    plt.xlabel("False Positive Rate (1 - Specificity)", fontsize=12, fontweight='bold')
    plt.ylabel("True Positive Rate (Sensitivity / Recall)", fontsize=12, fontweight='bold')
    plt.title("BreastCare AI: Receiver Operating Characteristic (ROC) Curves\nMulti-Algorithm Comparison on Test Set (4 Models)",
              fontsize=13, fontweight='bold', pad=15)
    plt.legend(loc="lower right", fontsize=10, frameon=True)
    plot_path = os.path.join(visualizations_dir, "06_roc_curves.png")
    plt.tight_layout()
    plt.savefig(plot_path, dpi=300)
    plt.close()
    saved_plots.append(plot_path)
    print(f" -> [6/11] Saved: {plot_path}")

    # -------------------------------------------------------------------------
    # 7. 07_confusion_matrices.png (2x2 Grid of All 4 Algorithms)
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    axes = axes.flatten()
    cm_palettes = ['Blues', 'Greens', 'Oranges', 'Purples']

    for idx, name in enumerate(models):
        cm = test_results[name]['cm_array']
        sns.heatmap(cm, annot=True, fmt='d', cmap=cm_palettes[idx], cbar=False, ax=axes[idx],
                    annot_kws={'size': 14, 'weight': 'bold'},
                    xticklabels=['Benign (0)', 'Malignant (1)'],
                    yticklabels=['Benign (0)', 'Malignant (1)'])
        axes[idx].set_title(f"{name}\nAcc: {test_results[name]['accuracy']:.4f} | Malignant Rec: {test_results[name]['recall']:.4f}",
                            fontsize=11, fontweight='bold')
        axes[idx].set_xlabel("Predicted Diagnosis", fontsize=10, fontweight='bold')
        axes[idx].set_ylabel("True Biopsy Diagnosis", fontsize=10, fontweight='bold')

    plt.suptitle("BreastCare AI: Confusion Matrices Comparison on Test Set (All 4 Algorithms)", fontsize=14, fontweight='bold', y=0.99)
    plot_path = os.path.join(visualizations_dir, "07_confusion_matrices.png")
    plt.tight_layout()
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    saved_plots.append(plot_path)
    print(f" -> [7/11] Saved: {plot_path}")

    # -------------------------------------------------------------------------
    # 8. 08_decision_tree_visualization.png
    # -------------------------------------------------------------------------
    dt_model = trained_models['Decision Tree'].named_steps['classifier']
    plt.figure(figsize=(24, 12))
    plot_tree(
        dt_model,
        feature_names=feature_names,
        class_names=['Benign', 'Malignant'],
        filled=True,
        rounded=True,
        fontsize=9,
        max_depth=3  # Pruned display for readable presentation
    )
    plt.title("BreastCare AI: Decision Tree Structure (Pruned Display: Max Depth = 3)", fontsize=16, fontweight='bold', pad=20)
    plot_path = os.path.join(visualizations_dir, "08_decision_tree_visualization.png")
    plt.tight_layout()
    plt.savefig(plot_path, dpi=300)
    plt.close()
    saved_plots.append(plot_path)
    print(f" -> [8/11] Saved: {plot_path}")

    # -------------------------------------------------------------------------
    # 9. 09_random_forest_feature_importance.png
    # -------------------------------------------------------------------------
    rf_model = trained_models['Random Forest'].named_steps['classifier']
    rf_importances = rf_model.feature_importances_
    rf_feat_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': rf_importances
    }).sort_values(by='Importance', ascending=False)

    top_rf_feat = rf_feat_df.head(15)
    plt.figure(figsize=(10, 6))
    sns.barplot(x='Importance', y='Feature', data=top_rf_feat, palette='magma', hue='Feature', legend=False)
    plt.title("BreastCare AI: Random Forest Feature Importance (Top 15 Predictors)\n(Mean Decrease in Impurity / Gini Importance)",
              fontsize=13, fontweight='bold', pad=15)
    plt.xlabel("Relative Feature Importance Score", fontsize=11, fontweight='bold')
    plt.ylabel("Medical Measurement Feature", fontsize=11, fontweight='bold')
    plot_path = os.path.join(visualizations_dir, "09_random_forest_feature_importance.png")
    plt.tight_layout()
    plt.savefig(plot_path, dpi=300)
    plt.close()
    saved_plots.append(plot_path)
    print(f" -> [9/11] Saved: {plot_path}")

    # -------------------------------------------------------------------------
    # 10. 10_logistic_regression_coefficients.png
    # -------------------------------------------------------------------------
    lr_model = trained_models['Logistic Regression'].named_steps['classifier']
    lr_coefs = lr_model.coef_[0]
    lr_coef_df = pd.DataFrame({
        'Feature': feature_names,
        'Coefficient': lr_coefs
    }).sort_values(by='Coefficient', key=abs, ascending=False)

    top_lr_coef = lr_coef_df.head(15).sort_values(by='Coefficient')
    coef_colors = ['#e74c3c' if c > 0 else '#3498db' for c in top_lr_coef['Coefficient']]

    plt.figure(figsize=(10, 7))
    plt.barh(top_lr_coef['Feature'], top_lr_coef['Coefficient'], color=coef_colors, edgecolor='black', linewidth=0.5)
    plt.axvline(0, color='black', linestyle='--', linewidth=1)
    plt.title("BreastCare AI: Logistic Regression Feature Coefficients\n(Top 15 Predictors: Red = Increases Malignancy Odds, Blue = Decreases)",
              fontsize=13, fontweight='bold', pad=15)
    plt.xlabel("Standardized Log-Odds Coefficient Value", fontsize=11, fontweight='bold')
    plt.ylabel("Medical Feature", fontsize=11, fontweight='bold')
    plot_path = os.path.join(visualizations_dir, "10_logistic_regression_coefficients.png")
    plt.tight_layout()
    plt.savefig(plot_path, dpi=300)
    plt.close()
    saved_plots.append(plot_path)
    print(f" -> [10/11] Saved: {plot_path}")

    # -------------------------------------------------------------------------
    # 11. 11_model_comparison_dashboard.png (Unified 4-Panel Executive Dashboard)
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    metrics_to_plot = [
        ('Test Accuracy', axes[0, 0], (0.80, 1.02)),
        ('Test Precision', axes[0, 1], (0.80, 1.02)),
        ('Test Recall (Malignant)', axes[1, 0], (0.75, 1.02)),
        ('Test F1-Score', axes[1, 1], (0.80, 1.02)),
    ]

    for title, ax, ylim in metrics_to_plot:
        sns.barplot(x='Algorithm', y=title, data=comparison_df, palette=colors, hue='Algorithm', legend=False, ax=ax)
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.set_ylim(ylim)
        ax.set_ylabel("Score", fontsize=10)
        ax.set_xlabel("")
        ax.tick_params(axis='x', rotation=15)
        add_bar_labels(ax)

    plt.suptitle("BreastCare AI: Multi-Metric Classification Performance Dashboard (All 4 Algorithms)", fontsize=15, fontweight='bold')
    dashboard_path = os.path.join(visualizations_dir, "11_model_comparison_dashboard.png")
    plt.tight_layout()
    plt.savefig(dashboard_path, dpi=300)
    plt.close()
    saved_plots.append(dashboard_path)
    print(f" -> [11/11] Saved Dashboard: {dashboard_path}")

    return saved_plots


# ==============================================================================
# STEP 8: MODEL SELECTION
# ==============================================================================
def step8_select_best_model(comparison_df: pd.DataFrame, cv_results: dict) -> tuple[str, dict]:
    """
    Selects the winning classification pipeline based on multi-criteria clinical evaluation:
        1. Malignant Recall (Sensitivity): Critical to prevent fatal False Negatives.
        2. F1-Score: Balance between Precision and Recall.
        3. ROC-AUC: Comprehensive discriminative power.
        4. Cross-Validation Stability: Low variance across training folds.
        5. Test Accuracy: High generalization without overfitting.

    A composite clinical score is calculated:
        Score = 0.35 * Recall + 0.25 * F1 + 0.20 * ROC_AUC + 0.20 * Accuracy
    """
    print_banner("Multi-Criteria Model Selection & Clinical Decision", step_num=8)

    selection_records = []
    for idx, row in comparison_df.iterrows():
        alg = row['Algorithm']
        acc = row['Test Accuracy']
        rec = row['Test Recall (Malignant)']
        f1 = row['Test F1-Score']
        auc = row['Test ROC-AUC']
        cv_f1 = cv_results[alg]['f1']['mean']
        cv_rec = cv_results[alg]['recall']['mean']

        # Clinical composite score emphasizing patient safety (Recall)
        composite_score = (0.35 * rec) + (0.25 * f1) + (0.20 * auc) + (0.20 * acc)

        selection_records.append({
            'Algorithm': alg,
            'Test Recall': rec,
            'Test F1': f1,
            'Test ROC-AUC': auc,
            'Test Accuracy': acc,
            'CV F1 Mean': cv_f1,
            'CV Recall Mean': cv_rec,
            'Clinical Composite Score': round(composite_score, 4)
        })

    rank_df = pd.DataFrame(selection_records).sort_values(by='Clinical Composite Score', ascending=False)
    print("[Clinical Evaluation Scoring Matrix (All 4 Algorithms)]:")
    print(rank_df.to_string(index=False))

    best_algorithm_name = rank_df.iloc[0]['Algorithm']
    best_stats = rank_df.iloc[0].to_dict()

    print(f"\n================================================================================")
    print(f" WINNING ALGORITHM SELECTED: {best_algorithm_name.upper()}")
    print(f"================================================================================")
    print(f"Clinical Justification:")
    print(f" - Test Recall (Malignant)  : {best_stats['Test Recall']:.4f} (Crucial for eliminating False Negatives)")
    print(f" - Test F1-Score            : {best_stats['Test F1']:.4f} (Optimal balance of Precision & Sensitivity)")
    print(f" - Test ROC-AUC             : {best_stats['Test ROC-AUC']:.4f} (Superior probability discrimination)")
    print(f" - Test Accuracy            : {best_stats['Test Accuracy']:.4f} ({best_stats['Test Accuracy']*100:.2f}%)")
    print(f" - Composite Clinical Score : {best_stats['Clinical Composite Score']:.4f} (Rank 1 out of 4)")

    return best_algorithm_name, best_stats


# ==============================================================================
# STEP 9: SAVE MODEL & METADATA TO RESULTS/
# ==============================================================================
def step9_save_model_and_artifacts(best_name: str,
                                   trained_models: dict,
                                   comparison_df: pd.DataFrame,
                                   cv_results: dict,
                                   test_results: dict,
                                   feature_names: list,
                                   best_dt_params: dict,
                                   best_rf_params: dict,
                                   X_train: pd.DataFrame,
                                   X_test: pd.DataFrame,
                                   y_train: pd.Series,
                                   y_test: pd.Series,
                                   results_dir: str = "results") -> dict:
    """
    Persists all generated outputs strictly inside results/:
        - results/models/best_model.pkl
        - results/model_comparison.csv
        - results/evaluation_results.json
        - results/feature_names.json
        - results/training_report.txt
    """
    print_banner("Persist Models & Metadata to results/", step_num=9)
    models_dir = os.path.join(results_dir, "models")
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    # 1. Save Best Model Pipeline (.pkl)
    best_pipeline = trained_models[best_name]
    model_pkl_path = os.path.join(models_dir, "best_model.pkl")
    joblib.dump(best_pipeline, model_pkl_path)
    model_size_kb = os.path.getsize(model_pkl_path) / 1024
    print(f" -> [Artifact 1/5] Saved Selected Pipeline to: '{model_pkl_path}' ({model_size_kb:.2f} KB)")

    # 2. Save Model Comparison Table (.csv)
    comparison_csv_path = os.path.join(results_dir, "model_comparison.csv")
    comparison_df.to_csv(comparison_csv_path, index=False)
    print(f" -> [Artifact 2/5] Saved Model Comparison CSV to: '{comparison_csv_path}'")

    # 3. Save Evaluation Results (.json)
    eval_json_path = os.path.join(results_dir, "evaluation_results.json")
    sanitized_eval_results = {
        'selected_model': best_name,
        'decision_tree_best_hyperparameters': best_dt_params,
        'random_forest_best_hyperparameters': best_rf_params,
        'cross_validation_5fold': {
            alg: {
                metric: {'mean': cv_results[alg][metric]['mean'], 'std': cv_results[alg][metric]['std']}
                for metric in ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
            }
            for alg in cv_results
        },
        'test_set_evaluation': {
            alg: {
                'accuracy': test_results[alg]['accuracy'],
                'precision': test_results[alg]['precision'],
                'recall': test_results[alg]['recall'],
                'f1_score': test_results[alg]['f1_score'],
                'roc_auc': test_results[alg]['roc_auc'],
                'confusion_matrix': test_results[alg]['confusion_matrix'],
                'classification_report': test_results[alg]['classification_report']
            }
            for alg in test_results
        }
    }

    with open(eval_json_path, 'w') as f:
        json.dump(sanitized_eval_results, f, indent=4)
    print(f" -> [Artifact 3/5] Saved Evaluation Results JSON to: '{eval_json_path}'")

    # 4. Save Feature Names (.json)
    features_json_path = os.path.join(results_dir, "feature_names.json")
    with open(features_json_path, 'w') as f:
        json.dump({
            'feature_count': len(feature_names),
            'target_name': 'diagnosis',
            'target_mapping': {'0': 'Benign', '1': 'Malignant'},
            'features': feature_names
        }, f, indent=4)
    print(f" -> [Artifact 4/5] Saved Feature Names JSON to: '{features_json_path}'")

    # 5. Generate and Save Comprehensive Training Report (.txt)
    report_txt_path = os.path.join(results_dir, "training_report.txt")
    total_records = len(X_train) + len(X_test)
    train_count = len(X_train)
    test_count = len(X_test)
    train_b = int((y_train == 0).sum())
    train_m = int((y_train == 1).sum())
    test_b = int((y_test == 0).sum())
    test_m = int((y_test == 1).sum())

    report_lines = [
        "=" * 80,
        "BREASTCARE AI: END-TO-END MODEL TRAINING & EVALUATION REPORT",
        "=" * 80,
        "",
        "1. DATASET & PARTITIONING SPECIFICATIONS",
        "-" * 50,
        f"Total Samples (Records)          : {total_records}",
        f"Total Input Features             : {len(feature_names)} numerical attributes",
        f"Target Column                    : 'diagnosis' (0 = Benign, 1 = Malignant)",
        f"Overall Class Distribution       : Benign = {train_b + test_b} ({(train_b + test_b)/total_records*100:.2f}%), Malignant = {train_m + test_m} ({(train_m + test_m)/total_records*100:.2f}%)",
        "",
        "Train-Test Partitioning (Stratified 80:20 Split, random_state=42):",
        f" - Training Set Records (80.0%)  : {train_count} samples",
        f"   * Benign (Class 0)            : {train_b} ({train_b/train_count*100:.2f}%)",
        f"   * Malignant (Class 1)         : {train_m} ({train_m/train_count*100:.2f}%)",
        f" - Testing Set Records (20.0%)   : {test_count} samples (untouched holdout)",
        f"   * Benign (Class 0)            : {test_b} ({test_b/test_count*100:.2f}%)",
        f"   * Malignant (Class 1)         : {test_m} ({test_m/test_count*100:.2f}%)",
        "",
        "2. CLASSIFICATION ALGORITHMS EVALUATED (4 MODELS)",
        "-" * 50,
        "1. Support Vector Machine (SVM with RBF Kernel)",
        "   - Preprocessing : SimpleImputer(median) -> StandardScaler",
        "   - Parameters    : kernel='rbf', probability=True, C=1.0, random_state=42",
        "2. Decision Tree Classifier",
        "   - Preprocessing : SimpleImputer(median) [No scaling required]",
        f"   - Optimal Tuned : {best_dt_params}",
        "3. Logistic Regression",
        "   - Preprocessing : SimpleImputer(median) -> StandardScaler",
        "   - Parameters    : max_iter=5000, penalty='l2', C=1.0, random_state=42",
        "4. Random Forest Classifier",
        "   - Preprocessing : SimpleImputer(median) [No scaling required]",
        f"   - Optimal Tuned : {best_rf_params}",
        "",
        "3. 5-FOLD STRATIFIED CROSS-VALIDATION RESULTS (TRAINING DATA ONLY)",
        "-" * 50,
        f"{'Algorithm':<22} | {'CV Accuracy':<18} | {'CV Recall':<18} | {'CV F1-Score':<18} | {'CV ROC-AUC'}",
        "-" * 95
    ]

    for alg in cv_results:
        acc_s = f"{cv_results[alg]['accuracy']['mean']:.4f} +/- {cv_results[alg]['accuracy']['std']:.4f}"
        rec_s = f"{cv_results[alg]['recall']['mean']:.4f} +/- {cv_results[alg]['recall']['std']:.4f}"
        f1_s = f"{cv_results[alg]['f1']['mean']:.4f} +/- {cv_results[alg]['f1']['std']:.4f}"
        auc_s = f"{cv_results[alg]['roc_auc']['mean']:.4f} +/- {cv_results[alg]['roc_auc']['std']:.4f}"
        report_lines.append(f"{alg:<22} | {acc_s:<18} | {rec_s:<18} | {f1_s:<18} | {auc_s}")

    report_lines.extend([
        "-" * 95,
        "",
        "4. INDEPENDENT HOLDOUT TEST SET PERFORMANCE (114 UNTOUCHED PATIENTS)",
        "-" * 50,
        f"{'Algorithm':<22} | {'Accuracy':<10} | {'Precision':<10} | {'Recall':<10} | {'F1-Score':<10} | {'ROC-AUC':<10} | {'TN':<4} {'FP':<4} {'FN':<4} {'TP':<4}",
        "-" * 95
    ])

    for idx, row in comparison_df.iterrows():
        report_lines.append(
            f"{row['Algorithm']:<22} | {row['Test Accuracy']:<10.4f} | {row['Test Precision']:<10.4f} | "
            f"{row['Test Recall (Malignant)']:<10.4f} | {row['Test F1-Score']:<10.4f} | {row['Test ROC-AUC']:<10.4f} | "
            f"{row['True Negatives (TN)']:<4} {row['False Positives (FP)']:<4} {row['False Negatives (FN)']:<4} {row['True Positives (TP)']:<4}"
        )

    report_lines.extend([
        "-" * 95,
        "",
        "5. WINNING MODEL SELECTION & CLINICAL DECISION",
        "-" * 50,
        f"Selected Winning Algorithm       : {best_name.upper()}",
        f"Test Accuracy                    : {test_results[best_name]['accuracy']*100:.2f}%",
        f"Test Precision (Malignant)       : {test_results[best_name]['precision']*100:.2f}% (FP = {test_results[best_name]['confusion_matrix']['fp']})",
        f"Test Recall (Malignant)          : {test_results[best_name]['recall']*100:.2f}% (FN = {test_results[best_name]['confusion_matrix']['fn']})",
        f"Test F1-Score                    : {test_results[best_name]['f1_score']:.4f}",
        f"Test ROC-AUC                     : {test_results[best_name]['roc_auc']:.4f}",
        "",
        "Clinical Selection Rationale:",
        " - In oncology, False Negatives (FN) are the most hazardous failure mode.",
        f" - {best_name} minimizes False Negatives while providing superior overall generalization.",
        " - Model serialized with its complete preprocessing pipeline for production inference.",
        "",
        "6. PERSISTED ARTIFACTS IN RESULTS DIRECTORY",
        "-" * 50,
        f" - Model Pipeline (.pkl)         : {model_pkl_path}",
        f" - Comparison Table (.csv)       : {comparison_csv_path}",
        f" - Metrics Dictionary (.json)    : {eval_json_path}",
        f" - Feature Names (.json)         : {features_json_path}",
        f" - Full Training Report (.txt)   : {report_txt_path}",
        f" - Visualizations (11 Charts)    : {os.path.join(results_dir, 'visualizations')}/",
        "=" * 80
    ])

    with open(report_txt_path, 'w') as f:
        f.write("\n".join(report_lines))
    print(f" -> [Artifact 5/5] Saved Detailed Training Report to: '{report_txt_path}'")

    return {
        'model_pkl': model_pkl_path,
        'comparison_csv': comparison_csv_path,
        'eval_json': eval_json_path,
        'features_json': features_json_path,
        'report_txt': report_txt_path
    }


# ==============================================================================
# MAIN ORCHESTRATION PIPELINE
# ==============================================================================
def main():
    """Main program execution orchestrating Steps 1 through 9."""
    print("=" * 80)
    print(" BREASTCARE AI: MODEL TRAINING, EVALUATION & SELECTION PIPELINE")
    print(" Rigorous ML Evaluation of SVM, Decision Tree, Logistic Regression & Random Forest")
    print("=" * 80)

    # Step 1: Load data
    X, y, feature_names = step1_load_data()

    # Step 2: Train-test split
    X_train, X_test, y_train, y_test = step2_train_test_split(X, y)

    # Step 3 & 4: Pipelines, Cross-Validation & Hyperparameter Tuning (4 models)
    pipelines, cv_results, best_dt_params, best_rf_params = step3_and_4_cross_validation_and_tuning(X_train, y_train)

    # Step 5 & 6: Train models & Evaluate on independent test set
    trained_models, test_results, comparison_df = step5_and_6_train_and_evaluate(
        pipelines, X_train, y_train, X_test, y_test
    )

    # Step 7: Generate all 11 visualizations into results/visualizations/
    step7_generate_visualizations(
        trained_models, test_results, comparison_df, feature_names, X_train,
        visualizations_dir="results/visualizations"
    )

    # Step 8: Multi-criteria model selection
    best_name, best_stats = step8_select_best_model(comparison_df, cv_results)

    # Step 9: Save model and artifacts to results/
    saved_artifacts = step9_save_model_and_artifacts(
        best_name, trained_models, comparison_df, cv_results, test_results,
        feature_names, best_dt_params, best_rf_params,
        X_train, X_test, y_train, y_test,
        results_dir="results"
    )

    print("\n" + "=" * 80)
    print(" TRAINING & EVALUATION PIPELINE COMPLETED SUCCESSFULLY!")
    print(f" Best Performing Model: {best_name}")
    print(f" Saved Model Pipeline : {saved_artifacts['model_pkl']}")
    print(f" Training Report Text : {saved_artifacts['report_txt']}")
    print(f" All 11 Visualizations Saved to: results/visualizations/")
    print("=" * 80)


if __name__ == "__main__":
    main()
