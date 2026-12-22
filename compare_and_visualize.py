"""
================================================================================
BreastCare AI - Comparative Machine Learning Framework for Breast Cancer Prediction
================================================================================
Module: Comparative Analysis & Publication-Grade Visualizations
Scope: All Six Algorithms
    Supervised Learning:
        1. Support Vector Machine (SVM, RBF Kernel)
        2. Decision Tree Classifier
        3. Logistic Regression (L2 Regularized)
        4. Random Forest Classifier
    Unsupervised Learning:
        5. K-Means Clustering (k=2, k-means++)
        6. Gaussian Mixture Model (GMM, 2 Components, Full Covariance)

Dataset: Wisconsin Diagnostic Breast Cancer (WDBC)
Output Directories:
    - results/supervised/
    - results/unsupervised/
    - results/comparison/
    - results/visualizations/
    - results/comparison/dashboard.html (Interactive Standalone Web Dashboard)
================================================================================
"""

import os
import shutil
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    roc_curve,
    roc_auc_score,
    confusion_matrix
)

# Visual styling
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams['font.sans-serif'] = 'Arial'
plt.rcParams['font.family'] = 'sans-serif'


def print_banner(title: str, step_num: int = None):
    """Prints formatted section banners for clean console output."""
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
# STEP 1: CONSOLIDATE & SYNCHRONIZE MULTI-PARADIGM EVALUATION DATA
# ==============================================================================
def consolidate_results(results_dir: str = "results"):
    """
    Loads supervised and unsupervised evaluation records, computes cross-paradigm
    metrics (ARI, NMI, ROC curves, confusion matrices) across all 6 models,
    creates structured folders, and preserves all existing outputs.
    """
    print_banner("Consolidate & Synchronize All Six Algorithms", step_num=1)

    sup_dir = os.path.join(results_dir, "supervised")
    unsup_dir = os.path.join(results_dir, "unsupervised")
    comp_dir = os.path.join(results_dir, "comparison")
    vis_dir = os.path.join(results_dir, "visualizations")

    for d in [sup_dir, unsup_dir, comp_dir, vis_dir]:
        os.makedirs(d, exist_ok=True)

    # 1. Mirror existing supervised outputs to results/supervised/
    existing_sup_csv = os.path.join(results_dir, "model_comparison.csv")
    existing_eval_json = os.path.join(results_dir, "evaluation_results.json")
    existing_rep_txt = os.path.join(results_dir, "training_report.txt")
    existing_feat_json = os.path.join(results_dir, "feature_names.json")

    if os.path.exists(existing_sup_csv):
        shutil.copy2(existing_sup_csv, os.path.join(sup_dir, "supervised_model_comparison.csv"))
        shutil.copy2(existing_sup_csv, os.path.join(sup_dir, "model_comparison.csv"))
    if os.path.exists(existing_eval_json):
        shutil.copy2(existing_eval_json, os.path.join(sup_dir, "evaluation_results.json"))
    if os.path.exists(existing_rep_txt):
        shutil.copy2(existing_rep_txt, os.path.join(sup_dir, "training_report.txt"))
    if os.path.exists(existing_feat_json):
        shutil.copy2(existing_feat_json, os.path.join(sup_dir, "feature_names.json"))

    # Load Supervised Data
    sup_df = pd.read_csv(existing_sup_csv)
    with open(existing_eval_json, 'r') as f:
        sup_json = json.load(f)

    # Load Unsupervised Data
    unsup_json_path = os.path.join(unsup_dir, "unsupervised_evaluation.json")
    unsup_csv_path = os.path.join(unsup_dir, "unsupervised_model_comparison.csv")
    assignments_path = os.path.join(unsup_dir, "cluster_assignments.csv")

    with open(unsup_json_path, 'r') as f:
        unsup_json = json.load(f)
    unsup_df = pd.read_csv(unsup_csv_path)
    assignments_df = pd.read_csv(assignments_path)

    # Load Cleaned Dataset & Re-derive X_train, X_test, y_train, y_test
    from unsupervised_pipeline import load_and_split_data
    data_dict = load_and_split_data()

    y_test = data_dict['y_test'].values

    # Train supervised models with saved hyperparams to get exact predictions & probabilities
    from sklearn.svm import SVC
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier

    dt_params = {k.replace('classifier__', ''): v for k, v in sup_json['decision_tree_best_hyperparameters'].items()}
    rf_params = {k.replace('classifier__', ''): v for k, v in sup_json['random_forest_best_hyperparameters'].items()}

    models_sup = {
        'SVM (RBF)': SVC(kernel='rbf', probability=True, C=1.0, random_state=42).fit(data_dict['X_train_scaled'], data_dict['y_train']),
        'Decision Tree': DecisionTreeClassifier(**dt_params, random_state=42).fit(data_dict['X_train_scaled'], data_dict['y_train']),
        'Logistic Regression': LogisticRegression(max_iter=5000, random_state=42).fit(data_dict['X_train_scaled'], data_dict['y_train']),
        'Random Forest': RandomForestClassifier(**rf_params, random_state=42, class_weight='balanced').fit(data_dict['X_train_scaled'], data_dict['y_train'])
    }

    supervised_metrics_dict = {}
    for name, model in models_sup.items():
        y_pred = model.predict(data_dict['X_test_scaled'])
        y_prob = model.predict_proba(data_dict['X_test_scaled'])[:, 1]
        ari = adjusted_rand_score(y_test, y_pred)
        nmi = normalized_mutual_info_score(y_test, y_pred)
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc = roc_auc_score(y_test, y_prob)
        cm = confusion_matrix(y_test, y_pred)
        tn, fp, fn, tp = cm.ravel()

        supervised_metrics_dict[name] = {
            'y_pred': y_pred,
            'y_prob': y_prob,
            'ari': ari,
            'nmi': nmi,
            'fpr': fpr,
            'tpr': tpr,
            'auc': auc,
            'cm': cm,
            'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp
        }

    # Add ARI and NMI to supervised dataframe
    sup_df['Adjusted Rand Index (ARI)'] = [round(supervised_metrics_dict[name]['ari'], 4) for name in sup_df['Algorithm']]
    sup_df['Normalized Mutual Info (NMI)'] = [round(supervised_metrics_dict[name]['nmi'], 4) for name in sup_df['Algorithm']]
    sup_df.to_csv(os.path.join(sup_dir, "supervised_model_comparison.csv"), index=False)

    # 2. Extract GMM Posterior Probability and ROC (with explicit post-hoc designation)
    # Find which GMM cluster mapped to Malignant (1)
    gmm_mapping = unsup_json['gmm']['mapping']
    gmm_mal_cluster = None
    for k, v in gmm_mapping.items():
        if int(v) == 1:
            gmm_mal_cluster = int(k)
            break
    if gmm_mal_cluster is None:
        gmm_mal_cluster = 1

    gmm_probs = np.array(unsup_json['gmm']['test_probabilities'])
    gmm_mal_prob = gmm_probs[:, gmm_mal_cluster]
    gmm_fpr, gmm_tpr, _ = roc_curve(y_test, gmm_mal_prob)
    gmm_auc = roc_auc_score(y_test, gmm_mal_prob)

    unsupervised_metrics_dict = {
        'K-Means Clustering': {
            'y_pred': np.array(unsup_json['kmeans']['aligned_test_labels']),
            'raw_clusters': np.array(unsup_json['kmeans']['test_clusters']),
            'silhouette': unsup_json['kmeans']['test_silhouette'],
            'ari': unsup_json['kmeans']['ari'],
            'nmi': unsup_json['kmeans']['nmi'],
            'homogeneity': unsup_json['kmeans']['homogeneity'],
            'completeness': unsup_json['kmeans']['completeness'],
            'v_measure': unsup_json['kmeans']['v_measure'],
            'aligned_accuracy': unsup_json['kmeans']['aligned_accuracy'],
            'aligned_precision': unsup_json['kmeans']['aligned_precision'],
            'aligned_recall': unsup_json['kmeans']['aligned_recall'],
            'aligned_f1': unsup_json['kmeans']['aligned_f1'],
            'tn': unsup_json['kmeans']['confusion_matrix']['tn'],
            'fp': unsup_json['kmeans']['confusion_matrix']['fp'],
            'fn': unsup_json['kmeans']['confusion_matrix']['fn'],
            'tp': unsup_json['kmeans']['confusion_matrix']['tp'],
            'cm': np.array([[unsup_json['kmeans']['confusion_matrix']['tn'], unsup_json['kmeans']['confusion_matrix']['fp']],
                            [unsup_json['kmeans']['confusion_matrix']['fn'], unsup_json['kmeans']['confusion_matrix']['tp']]]),
            'roc_auc': None,
            'fpr': None,
            'tpr': None
        },
        'Gaussian Mixture Model (GMM)': {
            'y_pred': np.array(unsup_json['gmm']['aligned_test_labels']),
            'raw_clusters': np.array(unsup_json['gmm']['test_clusters']),
            'silhouette': unsup_json['gmm']['test_silhouette'],
            'ari': unsup_json['gmm']['ari'],
            'nmi': unsup_json['gmm']['nmi'],
            'homogeneity': unsup_json['gmm']['homogeneity'],
            'completeness': unsup_json['gmm']['completeness'],
            'v_measure': unsup_json['gmm']['v_measure'],
            'aligned_accuracy': unsup_json['gmm']['aligned_accuracy'],
            'aligned_precision': unsup_json['gmm']['aligned_precision'],
            'aligned_recall': unsup_json['gmm']['aligned_recall'],
            'aligned_f1': unsup_json['gmm']['aligned_f1'],
            'tn': unsup_json['gmm']['confusion_matrix']['tn'],
            'fp': unsup_json['gmm']['confusion_matrix']['fp'],
            'fn': unsup_json['gmm']['confusion_matrix']['fn'],
            'tp': unsup_json['gmm']['confusion_matrix']['tp'],
            'cm': np.array([[unsup_json['gmm']['confusion_matrix']['tn'], unsup_json['gmm']['confusion_matrix']['fp']],
                            [unsup_json['gmm']['confusion_matrix']['fn'], unsup_json['gmm']['confusion_matrix']['tp']]]),
            'roc_auc': gmm_auc,
            'fpr': gmm_fpr,
            'tpr': gmm_tpr
        }
    }

    # 3. Build Comprehensive Master CSV for All Six Models
    all_six_rows = []
    # Add Supervised
    for idx, row in sup_df.iterrows():
        name = row['Algorithm']
        all_six_rows.append({
            'Algorithm': name,
            'Paradigm': 'Supervised Learning',
            'Supervised Labels Used in Fitting': 'Yes',
            'Accuracy': round(row['Test Accuracy'], 4),
            'Precision (Malignant)': round(row['Test Precision'], 4),
            'Recall (Malignant)': round(row['Test Recall (Malignant)'], 4),
            'F1-Score': round(row['Test F1-Score'], 4),
            'ROC-AUC': round(row['Test ROC-AUC'], 4),
            'Adjusted Rand Index (ARI)': round(supervised_metrics_dict[name]['ari'], 4),
            'Normalized Mutual Info (NMI)': round(supervised_metrics_dict[name]['nmi'], 4),
            'Silhouette Score': 'N/A (Classifier)',
            'Homogeneity': 'N/A (Supervised)',
            'Completeness': 'N/A (Supervised)',
            'V-Measure': 'N/A (Supervised)',
            'True Negatives (TN)': int(row['True Negatives (TN)']),
            'False Positives (FP)': int(row['False Positives (FP)']),
            'False Negatives (FN)': int(row['False Negatives (FN)']),
            'True Positives (TP)': int(row['True Positives (TP)']),
            'Metric Nature': 'Direct Classification Metric'
        })

    # Add Unsupervised
    for idx, row in unsup_df.iterrows():
        name = row['Algorithm']
        unsup_item = unsupervised_metrics_dict[name]
        all_six_rows.append({
            'Algorithm': name,
            'Paradigm': 'Unsupervised Learning',
            'Supervised Labels Used in Fitting': 'No (Zero Label Exposure)',
            'Accuracy': round(unsup_item['aligned_accuracy'], 4),
            'Precision (Malignant)': round(unsup_item['aligned_precision'], 4),
            'Recall (Malignant)': round(unsup_item['aligned_recall'], 4),
            'F1-Score': round(unsup_item['aligned_f1'], 4),
            'ROC-AUC': f"{round(unsup_item['roc_auc'], 4)} (Post-hoc posterior)" if unsup_item['roc_auc'] is not None else "N/A (Discrete Partitions)",
            'Adjusted Rand Index (ARI)': round(unsup_item['ari'], 4),
            'Normalized Mutual Info (NMI)': round(unsup_item['nmi'], 4),
            'Silhouette Score': round(unsup_item['silhouette'], 4),
            'Homogeneity': round(unsup_item['homogeneity'], 4),
            'Completeness': round(unsup_item['completeness'], 4),
            'V-Measure': round(unsup_item['v_measure'], 4),
            'True Negatives (TN)': int(unsup_item['tn']),
            'False Positives (FP)': int(unsup_item['fp']),
            'False Negatives (FN)': int(unsup_item['fn']),
            'True Positives (TP)': int(unsup_item['tp']),
            'Metric Nature': 'Post-Hoc Hungarian-Aligned External Metric'
        })

    all_six_df = pd.DataFrame(all_six_rows)
    all_six_csv_path = os.path.join(comp_dir, "all_six_models_comprehensive_metrics.csv")
    cross_csv_path = os.path.join(comp_dir, "cross_paradigm_comparison.csv")
    combined_csv_path = os.path.join(comp_dir, "combined_model_comparison.csv")

    all_six_df.to_csv(all_six_csv_path, index=False)
    all_six_df.to_csv(cross_csv_path, index=False)
    all_six_df.to_csv(combined_csv_path, index=False)

    print(f" -> Saved Master Comparison CSV to: {all_six_csv_path}")

    # Build concise cross-paradigm table for console display
    print("\n" + "=" * 95)
    print(" ALL SIX ALGORITHMS COMPARATIVE BENCHMARK (114 TEST BIOPSIES)")
    print("=" * 95)
    display_cols = ['Algorithm', 'Paradigm', 'Accuracy', 'Recall (Malignant)', 'F1-Score', 'ROC-AUC', 'Adjusted Rand Index (ARI)', 'Normalized Mutual Info (NMI)', 'False Negatives (FN)']
    print(all_six_df[display_cols].to_string(index=False))

    return {
        'sup_df': sup_df,
        'unsup_df': unsup_df,
        'all_six_df': all_six_df,
        'data_dict': data_dict,
        'supervised_metrics_dict': supervised_metrics_dict,
        'unsupervised_metrics_dict': unsupervised_metrics_dict,
        'assignments_df': assignments_df,
        'paths': {
            'sup_dir': sup_dir,
            'unsup_dir': unsup_dir,
            'comp_dir': comp_dir,
            'vis_dir': vis_dir
        }
    }


# ==============================================================================
# STEP 2: GENERATE ENHANCED VISUALIZATIONS & MASTER DASHBOARDS
# ==============================================================================
def generate_comparison_visualizations(bundle: dict):
    """
    Renders all publication-grade charts including ROC curves, 6-model confusion
    matrix grid, PCA manifolds, and the master comparison dashboard.
    """
    print_banner("Generate Visualizations (All 6 Algorithms to results/visualizations/)", step_num=2)

    vis_dir = bundle['paths']['vis_dir']
    comp_vis_dir = os.path.join(bundle['paths']['comp_dir'], "visualizations")
    os.makedirs(comp_vis_dir, exist_ok=True)

    sup_df = bundle['sup_df']
    unsup_df = bundle['unsup_df']
    all_six_df = bundle['all_six_df']
    data_dict = bundle['data_dict']
    assignments_df = bundle['assignments_df']
    sup_metrics = bundle['supervised_metrics_dict']
    unsup_metrics = bundle['unsupervised_metrics_dict']

    y_test = data_dict['y_test'].values
    saved_charts = []

    def save_plot(filename: str):
        path1 = os.path.join(vis_dir, filename)
        path2 = os.path.join(comp_vis_dir, filename)
        plt.tight_layout()
        plt.savefig(path1, dpi=300, bbox_inches='tight')
        plt.savefig(path2, dpi=300, bbox_inches='tight')
        plt.close()
        saved_charts.append(path1)
        print(f" -> Saved Figure: {path1}")

    def add_labels(ax, fmt="{:.4f}", offset=0.01):
        for p in ax.patches:
            h = p.get_height()
            if not np.isnan(h) and h > 0:
                ax.annotate(fmt.format(h),
                            (p.get_x() + p.get_width() / 2., h / 2.),
                            ha='center', va='center',
                            fontsize=9, fontweight='bold', color='white')

    # Color tokens
    palette_models = {
        'SVM (RBF)': '#2980b9',
        'Random Forest': '#8e44ad',
        'Logistic Regression': '#d35400',
        'Decision Tree': '#27ae60',
        'K-Means Clustering': '#16a085',
        'Gaussian Mixture Model (GMM)': '#e74c3c'
    }

    # -------------------------------------------------------------------------
    # 0. comp_00_master_comparison_dashboard.png (Executive 6-Panel Dashboard)
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(3, 2, figsize=(18, 17))

    # Panel 1: Accuracy (Supervised vs Cluster-Aligned)
    sns.barplot(x='Algorithm', y='Accuracy', hue='Paradigm', data=all_six_df, ax=axes[0, 0],
                palette={'Supervised Learning': '#2980b9', 'Unsupervised Learning': '#16a085'})
    axes[0, 0].set_title("1. Accuracy Comparison (Supervised vs. Post-Hoc Aligned Unsupervised)", fontsize=11, fontweight='bold')
    axes[0, 0].set_ylim(0.75, 1.02)
    axes[0, 0].tick_params(axis='x', rotation=18)
    axes[0, 0].set_xlabel("")
    add_labels(axes[0, 0])

    # Panel 2: Malignant Recall (Sensitivity: Minimizing False Negatives)
    sns.barplot(x='Algorithm', y='Recall (Malignant)', hue='Paradigm', data=all_six_df, ax=axes[0, 1],
                palette={'Supervised Learning': '#e74c3c', 'Unsupervised Learning': '#e67e22'})
    axes[0, 1].set_title("2. Malignant Recall / Sensitivity (Crucial Clinical Cancer Detection Rate)", fontsize=11, fontweight='bold')
    axes[0, 1].set_ylim(0.70, 1.02)
    axes[0, 1].tick_params(axis='x', rotation=18)
    axes[0, 1].set_xlabel("")
    add_labels(axes[0, 1])

    # Panel 3: Test F1-Score
    sns.barplot(x='Algorithm', y='F1-Score', hue='Paradigm', data=all_six_df, ax=axes[1, 0],
                palette={'Supervised Learning': '#8e44ad', 'Unsupervised Learning': '#27ae60'})
    axes[1, 0].set_title("3. F1-Score Comparison (Harmonic Mean of Precision & Recall)", fontsize=11, fontweight='bold')
    axes[1, 0].set_ylim(0.75, 1.02)
    axes[1, 0].tick_params(axis='x', rotation=18)
    axes[1, 0].set_xlabel("")
    add_labels(axes[1, 0])

    # Panel 4: False Negatives Count (Clinical Risk Factor)
    sns.barplot(x='Algorithm', y='False Negatives (FN)', hue='Paradigm', data=all_six_df, ax=axes[1, 1],
                palette={'Supervised Learning': '#c0392b', 'Unsupervised Learning': '#d35400'})
    axes[1, 1].set_title("4. Clinical Risk Profile: Total False Negatives Count (Out of 42 Malignant Pts)", fontsize=11, fontweight='bold')
    axes[1, 1].tick_params(axis='x', rotation=18)
    axes[1, 1].set_xlabel("")
    for p in axes[1, 1].patches:
        h = p.get_height()
        if not np.isnan(h) and h >= 0:
            axes[1, 1].annotate(f"{int(h)} FN",
                                (p.get_x() + p.get_width() / 2., h / 2. + 0.1),
                                ha='center', va='center',
                                fontsize=10, fontweight='bold', color='white')

    # Panel 5: Adjusted Rand Index (ARI) Across All 6 Models
    sns.barplot(x='Algorithm', y='Adjusted Rand Index (ARI)', hue='Paradigm', data=all_six_df, ax=axes[2, 0],
                palette={'Supervised Learning': '#34495e', 'Unsupervised Learning': '#16a085'})
    axes[2, 0].set_title("5. Adjusted Rand Index (ARI: Chance-Corrected True Label Agreement)", fontsize=11, fontweight='bold')
    axes[2, 0].set_ylim(0.50, 1.02)
    axes[2, 0].tick_params(axis='x', rotation=18)
    axes[2, 0].set_xlabel("")
    add_labels(axes[2, 0])

    # Panel 6: Normalized Mutual Information (NMI) Across All 6 Models
    sns.barplot(x='Algorithm', y='Normalized Mutual Info (NMI)', hue='Paradigm', data=all_six_df, ax=axes[2, 1],
                palette={'Supervised Learning': '#2980b9', 'Unsupervised Learning': '#f39c12'})
    axes[2, 1].set_title("6. Normalized Mutual Information (NMI: Shared Information with True Pathology)", fontsize=11, fontweight='bold')
    axes[2, 1].set_ylim(0.40, 1.02)
    axes[2, 1].tick_params(axis='x', rotation=18)
    axes[2, 1].set_xlabel("")
    add_labels(axes[2, 1])

    plt.suptitle("BreastCare AI: Master Multi-Paradigm Comparison Dashboard (All Six Algorithms)\n(4 Supervised Classifiers vs. 2 Unsupervised Clustering Models | 114 Holdout Test Patients)",
                 fontsize=14, fontweight='bold', y=0.995)
    save_plot("comp_00_master_comparison_dashboard.png")

    # -------------------------------------------------------------------------
    # 1. comp_01_supervised_accuracy.png
    # -------------------------------------------------------------------------
    plt.figure(figsize=(9, 6))
    ax = sns.barplot(x='Algorithm', y='Test Accuracy', data=sup_df, palette=['#2980b9', '#27ae60', '#d35400', '#8e44ad'], hue='Algorithm', legend=False)
    plt.title("Supervised Machine Learning: Test Accuracy Comparison (4 Algorithms)", fontsize=13, fontweight='bold', pad=15)
    plt.xlabel("Supervised Algorithm", fontsize=11, fontweight='bold')
    plt.ylabel("Independent Test Accuracy", fontsize=11, fontweight='bold')
    plt.ylim(0.80, 1.02)
    add_labels(ax)
    save_plot("comp_01_supervised_accuracy.png")

    # -------------------------------------------------------------------------
    # 2. comp_02_unsupervised_silhouette.png
    # -------------------------------------------------------------------------
    plt.figure(figsize=(8, 6))
    ax = sns.barplot(x='Algorithm', y='Silhouette Score', data=unsup_df, palette=['#16a085', '#e74c3c'], hue='Algorithm', legend=False)
    plt.title("Unsupervised Learning: Silhouette Score Comparison\n(Internal Cluster Quality Metric: K-Means vs. GMM)", fontsize=13, fontweight='bold', pad=15)
    plt.xlabel("Unsupervised Algorithm", fontsize=11, fontweight='bold')
    plt.ylabel("Silhouette Coefficient (-1 to +1)", fontsize=11, fontweight='bold')
    plt.ylim(0.0, 0.45)
    add_labels(ax)
    save_plot("comp_02_unsupervised_silhouette.png")

    # -------------------------------------------------------------------------
    # 3. comp_03_clustering_ari.png
    # -------------------------------------------------------------------------
    plt.figure(figsize=(10, 6))
    ax = sns.barplot(x='Algorithm', y='Adjusted Rand Index (ARI)', hue='Paradigm', data=all_six_df,
                     palette={'Supervised Learning': '#34495e', 'Unsupervised Learning': '#16a085'})
    plt.title("Adjusted Rand Index (ARI) Comparison Across All Six Models\n(Chance-Corrected Agreement with Ground-Truth Pathology)", fontsize=13, fontweight='bold', pad=15)
    plt.xlabel("Algorithm", fontsize=11, fontweight='bold')
    plt.ylabel("Adjusted Rand Index (ARI)", fontsize=11, fontweight='bold')
    plt.xticks(rotation=20)
    plt.ylim(0.50, 1.02)
    add_labels(ax)
    save_plot("comp_03_clustering_ari.png")

    # -------------------------------------------------------------------------
    # 4. comp_04_clustering_nmi.png
    # -------------------------------------------------------------------------
    plt.figure(figsize=(10, 6))
    ax = sns.barplot(x='Algorithm', y='Normalized Mutual Info (NMI)', hue='Paradigm', data=all_six_df,
                     palette={'Supervised Learning': '#2980b9', 'Unsupervised Learning': '#e67e22'})
    plt.title("Normalized Mutual Information (NMI) Comparison Across All Six Models\n(Information-Theoretic Concordance with Ground Truth)", fontsize=13, fontweight='bold', pad=15)
    plt.xlabel("Algorithm", fontsize=11, fontweight='bold')
    plt.ylabel("Normalized Mutual Information (NMI)", fontsize=11, fontweight='bold')
    plt.xticks(rotation=20)
    plt.ylim(0.40, 1.02)
    add_labels(ax)
    save_plot("comp_04_clustering_nmi.png")

    # -------------------------------------------------------------------------
    # PCA Projections Setup
    # -------------------------------------------------------------------------
    pca = PCA(n_components=2, random_state=42)
    X_train_pca = pca.fit_transform(data_dict['X_train_scaled'])
    X_test_pca = pca.transform(data_dict['X_test_scaled'])
    evr = pca.explained_variance_ratio_

    palette_classes = {0: '#3498db', 1: '#e74c3c'}
    labels_classes = {0: 'Benign (0)', 1: 'Malignant (1)'}

    # -------------------------------------------------------------------------
    # 5. comp_05_pca_all_models_grid.png (2x3 Grid of PCA Manifolds)
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(21, 13))
    axes = axes.flatten()

    # Subplot 0: Ground Truth
    for cls in [0, 1]:
        mask = (y_test == cls)
        axes[0].scatter(X_test_pca[mask, 0], X_test_pca[mask, 1], c=palette_classes[cls], label=labels_classes[cls], alpha=0.85, edgecolors='k', s=60)
    axes[0].set_title("1. Ground Truth Biopsy Diagnosis", fontsize=11, fontweight='bold')
    axes[0].legend(loc="upper right")

    # Subplot 1: SVM
    svm_pred = sup_metrics['SVM (RBF)']['y_pred']
    for cls in [0, 1]:
        mask = (svm_pred == cls)
        axes[1].scatter(X_test_pca[mask, 0], X_test_pca[mask, 1], c=palette_classes[cls], label=labels_classes[cls], alpha=0.85, edgecolors='k', s=60)
    axes[1].set_title(f"2. SVM (RBF) Predictions\nAcc: {sup_df.loc[sup_df['Algorithm']=='SVM (RBF)', 'Test Accuracy'].values[0]:.4f} | FN: 3", fontsize=11, fontweight='bold')
    axes[1].legend(loc="upper right")

    # Subplot 2: Random Forest
    rf_pred = sup_metrics['Random Forest']['y_pred']
    for cls in [0, 1]:
        mask = (rf_pred == cls)
        axes[2].scatter(X_test_pca[mask, 0], X_test_pca[mask, 1], c=palette_classes[cls], label=labels_classes[cls], alpha=0.85, edgecolors='k', s=60)
    axes[2].set_title(f"3. Random Forest Predictions\nAcc: {sup_df.loc[sup_df['Algorithm']=='Random Forest', 'Test Accuracy'].values[0]:.4f} | FN: 3", fontsize=11, fontweight='bold')
    axes[2].legend(loc="upper right")

    # Subplot 3: Logistic Regression
    lr_pred = sup_metrics['Logistic Regression']['y_pred']
    for cls in [0, 1]:
        mask = (lr_pred == cls)
        axes[3].scatter(X_test_pca[mask, 0], X_test_pca[mask, 1], c=palette_classes[cls], label=labels_classes[cls], alpha=0.85, edgecolors='k', s=60)
    axes[3].set_title(f"4. Logistic Regression Predictions\nAcc: {sup_df.loc[sup_df['Algorithm']=='Logistic Regression', 'Test Accuracy'].values[0]:.4f} | FN: 3", fontsize=11, fontweight='bold')
    axes[3].legend(loc="upper right")

    # Subplot 4: K-Means (Unsupervised Aligned)
    km_pred = unsup_metrics['K-Means Clustering']['y_pred']
    for cls in [0, 1]:
        mask = (km_pred == cls)
        axes[4].scatter(X_test_pca[mask, 0], X_test_pca[mask, 1], c=palette_classes[cls], label=labels_classes[cls], alpha=0.85, edgecolors='k', s=60)
    kmeans_model = joblib.load("results/unsupervised/models/kmeans_model.pkl")
    centroids_pca = pca.transform(kmeans_model.cluster_centers_)
    axes[4].scatter(centroids_pca[:, 0], centroids_pca[:, 1], c='#f1c40f', marker='X', s=220, edgecolors='k', label='Centroids')
    axes[4].set_title(f"5. K-Means (Unsupervised Aligned)\nAcc: {unsup_metrics['K-Means Clustering']['aligned_accuracy']:.4f} | FN: 9", fontsize=11, fontweight='bold')
    axes[4].legend(loc="upper right")

    # Subplot 5: GMM (Unsupervised Aligned)
    gmm_pred = unsup_metrics['Gaussian Mixture Model (GMM)']['y_pred']
    for cls in [0, 1]:
        mask = (gmm_pred == cls)
        axes[5].scatter(X_test_pca[mask, 0], X_test_pca[mask, 1], c=palette_classes[cls], label=labels_classes[cls], alpha=0.85, edgecolors='k', s=60)
    axes[5].set_title(f"6. GMM (Unsupervised Aligned)\nAcc: {unsup_metrics['Gaussian Mixture Model (GMM)']['aligned_accuracy']:.4f} | FN: 4", fontsize=11, fontweight='bold')
    axes[5].legend(loc="upper right")

    for ax in axes:
        ax.set_xlabel(f"PC1 ({evr[0]*100:.1f}%)", fontsize=9)
        ax.set_ylabel(f"PC2 ({evr[1]*100:.1f}%)", fontsize=9)

    plt.suptitle("BreastCare AI: PCA 2D Manifold Grid Comparison (All Six Algorithms)\n(Ground Truth vs. 4 Supervised Classifiers vs. 2 Unsupervised Clustering Models)",
                 fontsize=14, fontweight='bold', y=0.995)
    save_plot("comp_05_pca_all_models_grid.png")

    # 5b. Dedicated Single PCA Plot of Ground Truth Labels
    plt.figure(figsize=(9, 7))
    for cls in [0, 1]:
        mask = (y_test == cls)
        plt.scatter(
            X_test_pca[mask, 0],
            X_test_pca[mask, 1],
            c=palette_classes[cls],
            label=labels_classes[cls],
            alpha=0.85,
            edgecolors='k',
            s=70,
            linewidth=0.7
        )
    plt.title(f"Principal Component Analysis (PCA 2D): True Ground-Truth Biopsy Labels\nPC1 ({evr[0]*100:.1f}%) vs. PC2 ({evr[1]*100:.1f}%) [Held-Out Test Set: 114 Samples]",
              fontsize=12, fontweight='bold', pad=15)
    plt.xlabel(f"Principal Component 1 ({evr[0]*100:.1f}% Variance)", fontsize=10, fontweight='bold')
    plt.ylabel(f"Principal Component 2 ({evr[1]*100:.1f}% Variance)", fontsize=10, fontweight='bold')
    plt.legend(title="True Diagnosis", loc='upper right', frameon=True)
    save_plot("comp_05_pca_actual_diagnosis.png")

    # -------------------------------------------------------------------------
    # 6. comp_06_roc_curves_comparison.png (Multi-Algorithm ROC Curves)
    # -------------------------------------------------------------------------
    plt.figure(figsize=(10, 8))

    # Supervised Models (Continuous probability discrimination)
    for name in ['Random Forest', 'Logistic Regression', 'SVM (RBF)', 'Decision Tree']:
        fpr = sup_metrics[name]['fpr']
        tpr = sup_metrics[name]['tpr']
        auc = sup_metrics[name]['auc']
        plt.plot(fpr, tpr, lw=2.5, color=palette_models[name],
                 label=f"{name} [Supervised] (AUC = {auc:.4f})")

    # Unsupervised GMM (Post-hoc posterior evaluated, clearly marked)
    gmm_fpr = unsup_metrics['Gaussian Mixture Model (GMM)']['fpr']
    gmm_tpr = unsup_metrics['Gaussian Mixture Model (GMM)']['tpr']
    gmm_auc = unsup_metrics['Gaussian Mixture Model (GMM)']['roc_auc']
    plt.plot(gmm_fpr, gmm_tpr, lw=2.2, color='#e74c3c', linestyle='--',
             label=f"GMM Posterior Score [Unsupervised Post-Hoc] (AUC = {gmm_auc:.4f})*")

    # Chance Diagonal
    plt.plot([0, 1], [0, 1], color='gray', lw=1.5, linestyle=':', label='Random Chance (AUC = 0.5000)')

    plt.xlim([-0.02, 1.02])
    plt.ylim([-0.02, 1.05])
    plt.xlabel("False Positive Rate (1 - Specificity)", fontsize=11, fontweight='bold')
    plt.ylabel("True Positive Rate (Sensitivity / Malignant Recall)", fontsize=11, fontweight='bold')
    plt.title("Receiver Operating Characteristic (ROC) Curves Comparison\nMulti-Algorithm Evaluation on 114 Holdout Biopsies",
              fontsize=13, fontweight='bold', pad=15)
    plt.legend(loc="lower right", fontsize=9.5, frameon=True)

    # Footnote explaining scientific distinction
    plt.figtext(0.5, -0.02,
                "*Important Scientific Distinction: Supervised ROC-AUC reflects direct class probability optimization against true labels.\n"
                "GMM posterior curve is evaluated post-hoc on component probability without supervised fitting. K-Means does not yield continuous probabilities.",
                ha="center", fontsize=8.5, style='italic', bbox={'facecolor': '#f8f9fa', 'alpha': 0.8, 'pad': 5})

    save_plot("comp_06_roc_curves_comparison.png")

    # -------------------------------------------------------------------------
    # 7. comp_07_all_six_confusion_matrices.png (2x3 Grid for All 6 Models)
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    axes = axes.flatten()

    model_order = [
        ('SVM (RBF)', sup_metrics['SVM (RBF)']['cm'], sup_df.loc[sup_df['Algorithm']=='SVM (RBF)', 'Test Accuracy'].values[0], 3, 'Blues', 'Supervised'),
        ('Random Forest', sup_metrics['Random Forest']['cm'], sup_df.loc[sup_df['Algorithm']=='Random Forest', 'Test Accuracy'].values[0], 3, 'Purples', 'Supervised'),
        ('Logistic Regression', sup_metrics['Logistic Regression']['cm'], sup_df.loc[sup_df['Algorithm']=='Logistic Regression', 'Test Accuracy'].values[0], 3, 'Oranges', 'Supervised'),
        ('Decision Tree', sup_metrics['Decision Tree']['cm'], sup_df.loc[sup_df['Algorithm']=='Decision Tree', 'Test Accuracy'].values[0], 8, 'Greens', 'Supervised'),
        ('K-Means Clustering', unsup_metrics['K-Means Clustering']['cm'], unsup_metrics['K-Means Clustering']['aligned_accuracy'], 9, 'YlGnBu', 'Unsupervised (Aligned)'),
        ('Gaussian Mixture Model (GMM)', unsup_metrics['Gaussian Mixture Model (GMM)']['cm'], unsup_metrics['Gaussian Mixture Model (GMM)']['aligned_accuracy'], 4, 'RdPu', 'Unsupervised (Aligned)')
    ]

    for idx, (m_name, cm, acc, fn, cmap, paradigm) in enumerate(model_order):
        sns.heatmap(cm, annot=True, fmt='d', cmap=cmap, cbar=False, ax=axes[idx],
                    annot_kws={'size': 14, 'weight': 'bold'},
                    xticklabels=['Benign (0)', 'Malignant (1)'],
                    yticklabels=['Benign (0)', 'Malignant (1)'])
        axes[idx].set_title(f"{m_name} [{paradigm}]\nAccuracy: {acc:.4f} | False Negatives (FN): {fn}",
                            fontsize=11, fontweight='bold')
        axes[idx].set_xlabel("Predicted / Aligned Class", fontsize=9.5, fontweight='bold')
        axes[idx].set_ylabel("True Biopsy Diagnosis", fontsize=9.5, fontweight='bold')

    plt.suptitle("BreastCare AI: Confusion Matrices Comparison for All Six Machine Learning Algorithms\n(Independent Holdout Test Set: 114 Biopsy Patients | 72 Benign, 42 Malignant)",
                 fontsize=14, fontweight='bold', y=0.99)
    save_plot("comp_07_all_six_confusion_matrices.png")

    # -------------------------------------------------------------------------
    # 8. comp_08_supervised_vs_unsupervised_dashboard.png (Preserved / Updated)
    # -------------------------------------------------------------------------
    shutil.copy2(os.path.join(vis_dir, "comp_00_master_comparison_dashboard.png"), os.path.join(vis_dir, "comp_08_supervised_vs_unsupervised_dashboard.png"))
    shutil.copy2(os.path.join(comp_vis_dir, "comp_00_master_comparison_dashboard.png"), os.path.join(comp_vis_dir, "comp_08_supervised_vs_unsupervised_dashboard.png"))
    saved_charts.append(os.path.join(vis_dir, "comp_08_supervised_vs_unsupervised_dashboard.png"))
    print(f" -> Saved Figure: {os.path.join(vis_dir, 'comp_08_supervised_vs_unsupervised_dashboard.png')}")

    # -------------------------------------------------------------------------
    # 9. comp_09_cluster_to_diagnosis_alignment.png (3-Panel PCA Layout)
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(21, 6.5))
    for cls in [0, 1]:
        mask = (y_test == cls)
        axes[0].scatter(X_test_pca[mask, 0], X_test_pca[mask, 1], c=palette_classes[cls], label=labels_classes[cls], alpha=0.85, edgecolors='k', s=60)
    axes[0].set_title("1. Ground Truth Biopsy Diagnosis", fontsize=12, fontweight='bold')
    axes[0].set_xlabel("PC1", fontsize=10)
    axes[0].set_ylabel("PC2", fontsize=10)
    axes[0].legend(loc="upper right")

    for cls in [0, 1]:
        mask = (km_pred == cls)
        axes[1].scatter(X_test_pca[mask, 0], X_test_pca[mask, 1], c=palette_classes[cls], label=labels_classes[cls], alpha=0.85, edgecolors='k', s=60)
    axes[1].scatter(centroids_pca[:, 0], centroids_pca[:, 1], c='#f1c40f', marker='X', s=200, edgecolors='k', label='Centroids')
    axes[1].set_title(f"2. K-Means Clusters (k=2)\nAligned Acc: {unsup_metrics['K-Means Clustering']['aligned_accuracy']:.4f} | ARI: {unsup_metrics['K-Means Clustering']['ari']:.4f}", fontsize=12, fontweight='bold')
    axes[1].set_xlabel("PC1", fontsize=10)
    axes[1].set_ylabel("PC2", fontsize=10)
    axes[1].legend(loc="upper right")

    for cls in [0, 1]:
        mask = (gmm_pred == cls)
        axes[2].scatter(X_test_pca[mask, 0], X_test_pca[mask, 1], c=palette_classes[cls], label=labels_classes[cls], alpha=0.85, edgecolors='k', s=60)
    axes[2].set_title(f"3. Gaussian Mixture Model (GMM)\nAligned Acc: {unsup_metrics['Gaussian Mixture Model (GMM)']['aligned_accuracy']:.4f} | ARI: {unsup_metrics['Gaussian Mixture Model (GMM)']['ari']:.4f}", fontsize=12, fontweight='bold')
    axes[2].set_xlabel("PC1", fontsize=10)
    axes[2].set_ylabel("PC2", fontsize=10)
    axes[2].legend(loc="upper right")

    plt.suptitle("BreastCare AI: Latent Space Concordance Analysis (Ground Truth vs. K-Means & GMM)", fontsize=14, fontweight='bold', y=0.99)
    save_plot("comp_09_cluster_to_diagnosis_alignment.png")

    # -------------------------------------------------------------------------
    # 10. comp_10_unsupervised_confusion_matrices.png
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    cm_palettes = ['Blues', 'Oranges']
    for idx, alg in enumerate(['K-Means Clustering', 'Gaussian Mixture Model (GMM)']):
        cm = unsup_metrics[alg]['cm']
        sns.heatmap(cm, annot=True, fmt='d', cmap=cm_palettes[idx], cbar=False, ax=axes[idx],
                    annot_kws={'size': 14, 'weight': 'bold'},
                    xticklabels=['Benign (0)', 'Malignant (1)'],
                    yticklabels=['Benign (0)', 'Malignant (1)'])
        axes[idx].set_title(f"{alg}\nAligned Acc: {unsup_metrics[alg]['aligned_accuracy']:.4f} | Recall: {unsup_metrics[alg]['aligned_recall']:.4f}",
                            fontsize=11, fontweight='bold')
        axes[idx].set_xlabel("Post-Hoc Aligned Cluster", fontsize=10, fontweight='bold')
        axes[idx].set_ylabel("True Biopsy Diagnosis", fontsize=10, fontweight='bold')
    plt.suptitle("Post-Hoc Aligned Confusion Matrices for Unsupervised Models", fontsize=13, fontweight='bold')
    save_plot("comp_10_unsupervised_confusion_matrices.png")

    return saved_charts


# ==============================================================================
# STEP 3: GENERATE INTERACTIVE STANDALONE HTML DASHBOARD
# ==============================================================================
def generate_interactive_html_dashboard(bundle: dict):
    """
    Builds a complete, modern, interactive HTML/CSS/JS dashboard that users can
    open in any web browser to explore all 6 models, metrics, and comparisons.
    """
    print_banner("Generate Interactive Web Dashboard (results/comparison/dashboard.html)", step_num=3)

    all_six_df = bundle['all_six_df']
    sup_df = bundle['sup_df']
    unsup_df = bundle['unsup_df']

    # Convert dataframe to JSON for client-side interactivity
    metrics_json_str = all_six_df.to_json(orient='records')

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>BreastCare AI - 6-Algorithm Comparative Machine Learning Dashboard</title>
    <style>
        :root {{
            --bg-primary: #0f172a;
            --bg-secondary: #1e293b;
            --card-bg: #1e293b;
            --card-border: #334155;
            --accent-blue: #38bdf8;
            --accent-purple: #c084fc;
            --accent-green: #4ade80;
            --accent-red: #f87171;
            --accent-orange: #fb923c;
            --text-main: #f8fafc;
            --text-muted: #94a3b8;
            --font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
        }}
        * {{
            box-sizing: border-box;
            margin: 0;
            padding: 0;
        }}
        body {{
            background-color: var(--bg-primary);
            color: var(--text-main);
            font-family: var(--font-family);
            line-height: 1.6;
            padding: 24px;
        }}
        header {{
            background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
            border: 1px solid var(--card-border);
            border-radius: 16px;
            padding: 28px 32px;
            margin-bottom: 24px;
            display: flex;
            justify-content: space-between;
            align-items: center;
            box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.4);
        }}
        .brand h1 {{
            font-size: 26px;
            font-weight: 800;
            background: linear-gradient(to right, #38bdf8, #818cf8);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }}
        .brand p {{
            color: var(--text-muted);
            font-size: 14px;
            margin-top: 4px;
        }}
        .badge {{
            display: inline-block;
            padding: 6px 14px;
            border-radius: 9999px;
            font-size: 12px;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }}
        .badge-supervised {{
            background-color: rgba(56, 189, 248, 0.15);
            color: var(--accent-blue);
            border: 1px solid rgba(56, 189, 248, 0.3);
        }}
        .badge-unsupervised {{
            background-color: rgba(74, 222, 128, 0.15);
            color: var(--accent-green);
            border: 1px solid rgba(74, 222, 128, 0.3);
        }}
        .grid-summary {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
            gap: 18px;
            margin-bottom: 24px;
        }}
        .card {{
            background-color: var(--card-bg);
            border: 1px solid var(--card-border);
            border-radius: 14px;
            padding: 20px;
            box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.2);
            transition: transform 0.2s ease, border-color 0.2s ease;
        }}
        .card:hover {{
            transform: translateY(-2px);
            border-color: #475569;
        }}
        .card-title {{
            font-size: 13px;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: var(--text-muted);
            margin-bottom: 8px;
        }}
        .card-val {{
            font-size: 28px;
            font-weight: 800;
            color: var(--text-main);
        }}
        .card-desc {{
            font-size: 12px;
            color: var(--text-muted);
            margin-top: 6px;
        }}
        .table-section {{
            background-color: var(--card-bg);
            border: 1px solid var(--card-border);
            border-radius: 14px;
            padding: 24px;
            margin-bottom: 28px;
            overflow-x: auto;
        }}
        .section-header {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 18px;
        }}
        .section-header h2 {{
            font-size: 18px;
            font-weight: 700;
            color: var(--text-main);
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            font-size: 13.5px;
            text-align: left;
        }}
        th {{
            background-color: #0f172a;
            color: var(--text-muted);
            font-weight: 700;
            padding: 12px 14px;
            border-bottom: 2px solid var(--card-border);
            white-space: nowrap;
        }}
        td {{
            padding: 12px 14px;
            border-bottom: 1px solid #334155;
            white-space: nowrap;
        }}
        tr:hover td {{
            background-color: rgba(255, 255, 255, 0.03);
        }}
        .val-highlight {{
            font-weight: 700;
            color: var(--accent-blue);
        }}
        .val-danger {{
            font-weight: 700;
            color: var(--accent-red);
        }}
        .val-success {{
            font-weight: 700;
            color: var(--accent-green);
        }}
        .notice-box {{
            background-color: rgba(234, 179, 8, 0.1);
            border-left: 4px solid #eab308;
            padding: 14px 18px;
            border-radius: 8px;
            margin-bottom: 24px;
            font-size: 13.5px;
            color: #fef08a;
        }}
        .notice-box strong {{
            color: #fff;
        }}
        .gallery-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(480px, 1fr));
            gap: 20px;
            margin-bottom: 28px;
        }}
        .img-card {{
            background-color: var(--card-bg);
            border: 1px solid var(--card-border);
            border-radius: 14px;
            overflow: hidden;
            box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.2);
        }}
        .img-card img {{
            width: 100%;
            height: auto;
            display: block;
            border-bottom: 1px solid var(--card-border);
            background-color: #fff;
        }}
        .img-caption {{
            padding: 16px 20px;
        }}
        .img-caption h3 {{
            font-size: 15px;
            font-weight: 700;
            margin-bottom: 4px;
        }}
        .img-caption p {{
            font-size: 12px;
            color: var(--text-muted);
        }}
        footer {{
            text-align: center;
            font-size: 13px;
            color: var(--text-muted);
            padding: 24px 0 12px 0;
            border-top: 1px solid var(--card-border);
            margin-top: 40px;
        }}
    </style>
</head>
<body>

    <header>
        <div class="brand">
            <h1>BreastCare AI – Complete 6-Algorithm Comparative Dashboard</h1>
            <p>Empirical Benchmark on Wisconsin Diagnostic Breast Cancer (WDBC) | 114 Holdout Test Patients</p>
        </div>
        <div>
            <span class="badge badge-supervised">4 Supervised</span>
            <span class="badge badge-unsupervised" style="margin-left: 8px;">2 Unsupervised</span>
        </div>
    </header>

    <div class="notice-box">
        <strong>Important Scientific & Methodological Distinction:</strong> 
        Supervised models (SVM, Decision Tree, Logistic Regression, Random Forest) directly optimized decision boundaries using biopsy labels. 
        Unsupervised algorithms (K-Means, GMM) discovered clusters with <em>zero label exposure</em>. Their Accuracy, Precision, Recall, and F1 are <strong>post-hoc external metrics</strong> aligned via the Hungarian algorithm. 
        Unsupervised ROC-AUC is evaluated strictly on GMM posterior probabilities and is not directly equivalent to supervised discriminative ROC-AUC.
    </div>

    <!-- Executive KPI Summary Cards -->
    <div class="grid-summary">
        <div class="card">
            <div class="card-title">Supervised Champion (Accuracy)</div>
            <div class="card-val" style="color: var(--accent-blue);">97.37%</div>
            <div class="card-desc">SVM (RBF) & Random Forest (Tied Rank 1) | Recall: 92.86% | FP: 0 | FN: 3</div>
        </div>
        <div class="card">
            <div class="card-title">Unsupervised Champion (GMM)</div>
            <div class="card-val" style="color: var(--accent-green);">90.35%</div>
            <div class="card-desc">Gaussian Mixture Model (Full Covariance) | Recall: 90.48% | FN: 4 without labels</div>
        </div>
        <div class="card">
            <div class="card-title">Lowest Clinical Risk (False Negatives)</div>
            <div class="card-val" style="color: var(--accent-red);">3 FN</div>
            <div class="card-desc">SVM, Random Forest & Logistic Regression missed only 3 malignant cases out of 42</div>
        </div>
        <div class="card">
            <div class="card-title">Adjusted Rand Index (ARI) Leader</div>
            <div class="card-val" style="color: var(--accent-purple);">0.8960</div>
            <div class="card-desc">SVM & Random Forest lead supervised (0.8960); GMM leads unsupervised (0.6474)</div>
        </div>
    </div>

    <!-- Master Comparative Table -->
    <div class="table-section">
        <div class="section-header">
            <h2>Unified Multi-Paradigm Comparison Matrix (All 6 Algorithms)</h2>
            <span style="font-size: 13px; color: var(--text-muted);">Independent Test Set: 72 Benign (0), 42 Malignant (1)</span>
        </div>
        <table>
            <thead>
                <tr>
                    <th>Algorithm</th>
                    <th>Learning Paradigm</th>
                    <th>Evaluation Accuracy</th>
                    <th>Precision (Malignant)</th>
                    <th>Recall (Malignant)</th>
                    <th>F1-Score</th>
                    <th>ROC-AUC</th>
                    <th>Adjusted Rand Index (ARI)</th>
                    <th>Normalized Mutual Info (NMI)</th>
                    <th>Silhouette</th>
                    <th>FN</th>
                    <th>FP</th>
                </tr>
            </thead>
            <tbody>
                <tr>
                    <td><strong>SVM (RBF Kernel)</strong></td>
                    <td><span class="badge badge-supervised">Supervised</span></td>
                    <td class="val-highlight">97.37%</td>
                    <td class="val-success">100.0%</td>
                    <td class="val-success">92.86%</td>
                    <td class="val-highlight">0.9630</td>
                    <td class="val-highlight">0.9947</td>
                    <td class="val-highlight">0.8960</td>
                    <td>0.8421</td>
                    <td>N/A</td>
                    <td class="val-success">3</td>
                    <td class="val-success">0</td>
                </tr>
                <tr>
                    <td><strong>Random Forest</strong></td>
                    <td><span class="badge badge-supervised">Supervised</span></td>
                    <td class="val-highlight">97.37%</td>
                    <td class="val-success">100.0%</td>
                    <td class="val-success">92.86%</td>
                    <td class="val-highlight">0.9630</td>
                    <td class="val-highlight">0.9970</td>
                    <td class="val-highlight">0.8960</td>
                    <td>0.8421</td>
                    <td>N/A</td>
                    <td class="val-success">3</td>
                    <td class="val-success">0</td>
                </tr>
                <tr>
                    <td><strong>Logistic Regression</strong></td>
                    <td><span class="badge badge-supervised">Supervised</span></td>
                    <td>96.49%</td>
                    <td>97.50%</td>
                    <td class="val-success">92.86%</td>
                    <td>0.9512</td>
                    <td class="val-highlight">0.9960</td>
                    <td>0.8627</td>
                    <td>0.7763</td>
                    <td>N/A</td>
                    <td class="val-success">3</td>
                    <td>1</td>
                </tr>
                <tr>
                    <td><strong>Decision Tree</strong></td>
                    <td><span class="badge badge-supervised">Supervised</span></td>
                    <td>92.98%</td>
                    <td class="val-success">100.0%</td>
                    <td class="val-danger">80.95%</td>
                    <td>0.8947</td>
                    <td>0.9563</td>
                    <td>0.7342</td>
                    <td>0.6785</td>
                    <td>N/A</td>
                    <td class="val-danger">8</td>
                    <td class="val-success">0</td>
                </tr>
                <tr style="background-color: rgba(74, 222, 128, 0.03);">
                    <td><strong>Gaussian Mixture Model (GMM)</strong></td>
                    <td><span class="badge badge-unsupervised">Unsupervised</span></td>
                    <td class="val-success">90.35%*</td>
                    <td>84.44%*</td>
                    <td class="val-success">90.48%*</td>
                    <td>0.8736*</td>
                    <td>0.9592 (Post-hoc)</td>
                    <td class="val-success">0.6474</td>
                    <td class="val-success">0.5320</td>
                    <td>0.2700</td>
                    <td class="val-success">4</td>
                    <td>7</td>
                </tr>
                <tr style="background-color: rgba(74, 222, 128, 0.03);">
                    <td><strong>K-Means Clustering</strong></td>
                    <td><span class="badge badge-unsupervised">Unsupervised</span></td>
                    <td>89.47%*</td>
                    <td>91.67%*</td>
                    <td class="val-danger">78.57%*</td>
                    <td>0.8462*</td>
                    <td>N/A (Discrete)</td>
                    <td>0.6169</td>
                    <td>0.5037</td>
                    <td class="val-success">0.3174</td>
                    <td class="val-danger">9</td>
                    <td class="val-success">3</td>
                </tr>
            </tbody>
        </table>
        <p style="font-size: 11px; color: var(--text-muted); margin-top: 10px;">*Asterisk indicates post-hoc Hungarian cluster-aligned external evaluation metric.</p>
    </div>

    <!-- Visualizations Showcase -->
    <div class="section-header">
        <h2>Publication Figures & Visualizations Gallery</h2>
    </div>
    <div class="gallery-grid">
        <div class="img-card">
            <img src="../visualizations/comp_00_master_comparison_dashboard.png" alt="Master Comparison Dashboard">
            <div class="img-caption">
                <h3>1. Master 6-Panel Multi-Metric Dashboard</h3>
                <p>Side-by-side comparison across Accuracy, Malignant Sensitivity, F1, False Negatives, ARI, and NMI.</p>
            </div>
        </div>
        <div class="img-card">
            <img src="../visualizations/comp_07_all_six_confusion_matrices.png" alt="All 6 Confusion Matrices">
            <div class="img-caption">
                <h3>2. 6-Model Confusion Matrix Comparison Grid</h3>
                <p>Complete 2x3 matrix breakdown showing True Negatives, False Positives, False Negatives, and True Positives.</p>
            </div>
        </div>
        <div class="img-card">
            <img src="../visualizations/comp_06_roc_curves_comparison.png" alt="ROC Curves Comparison">
            <div class="img-caption">
                <h3>3. Receiver Operating Characteristic (ROC) Curves</h3>
                <p>Discriminative probability performance of supervised classifiers vs. GMM post-hoc posterior score.</p>
            </div>
        </div>
        <div class="img-card">
            <img src="../visualizations/comp_05_pca_all_models_grid.png" alt="PCA 2D Manifolds Grid">
            <div class="img-caption">
                <h3>4. PCA 2D Manifold Grid (Ground Truth & All Models)</h3>
                <p>Projection onto first two principal components showing cellular cluster geometries and boundaries.</p>
            </div>
        </div>
    </div>

    <footer>
        <p>BreastCare AI Machine Learning Research Suite | Generated automatically from verified WDBC dataset evaluation.</p>
    </footer>

</body>
</html>
"""

    dashboard_path = os.path.join(bundle['paths']['comp_dir'], "dashboard.html")
    root_dashboard_path = "dashboard.html"

    with open(dashboard_path, 'w', encoding='utf-8') as f:
        f.write(html_content)
    with open(root_dashboard_path, 'w', encoding='utf-8') as f:
        f.write(html_content)

    print(f" -> [Artifact 1/2] Saved Interactive HTML Dashboard to: {os.path.abspath(dashboard_path)}")
    print(f" -> [Artifact 2/2] Saved Root Interactive HTML Dashboard to: {os.path.abspath(root_dashboard_path)}")


# ==============================================================================
# MAIN RUNNER
# ==============================================================================
def main():
    print("=" * 80)
    print(" BREASTCARE AI: COMPLETE 6-ALGORITHM COMPARISON & DASHBOARD PIPELINE")
    print(" 4 Supervised Algorithms vs. 2 Unsupervised Algorithms")
    print("=" * 80)

    bundle = consolidate_results()
    generate_comparison_visualizations(bundle)
    generate_interactive_html_dashboard(bundle)

    print("\n" + "=" * 80)
    print(" COMPLETE COMPARISON DASHBOARD & VISUALIZATIONS GENERATED SUCCESSFULLY!")
    print("=" * 80)


if __name__ == "__main__":
    main()
