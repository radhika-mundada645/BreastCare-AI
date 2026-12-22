"""
================================================================================
BreastCare AI - Breast Cancer Detection and Prediction Using Machine Learning
================================================================================
Module: Unsupervised Learning Pipeline (K-Means & Gaussian Mixture Model)
Dataset: Wisconsin Diagnostic Breast Cancer Dataset (WDBC Cleaned)
Input: data/breast_cancer_cleaned.csv or breast_cancer_cleaned.csv
Output Directory: results/unsupervised/

Unsupervised Algorithms Evaluated (Strictly 2 Algorithms):
    1. K-Means Clustering (k=2, k-means++ initialization, n_init=25)
    2. Gaussian Mixture Model (GMM) (2 components, full covariance, EM optimization)

Methodological Protocol:
    - Identical 80:20 stratified train-test split (random_state=42, stratify=y)
    - 30 numerical features; diagnostic labels strictly excluded from training
    - Preprocessing: SimpleImputer(median) + StandardScaler fit ONLY on X_train
    - Evaluation: Silhouette Score, ARI, NMI, Homogeneity, Completeness, V-measure
    - Post-hoc label alignment via Hungarian Algorithm (scipy.optimize.linear_sum_assignment)
    - True diagnostic labels used ONLY after clustering for external validation
================================================================================
"""

import os
import sys
import json
import joblib
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

# Scikit-learn Unsupervised and Evaluation components
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (
    silhouette_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
    homogeneity_score,
    completeness_score,
    v_measure_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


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
# STEP 1: LOAD CLEANED DATASET & PREPARE SPLIT
# ==============================================================================
def load_and_split_data(csv_filepath: str = "breast_cancer_cleaned.csv"):
    """
    Loads cleaned WDBC dataset and applies the identical 80:20 stratified split
    used in the supervised pipeline. Separates features and isolates labels.
    """
    print_banner("Load Cleaned Dataset & Apply Identical 80:20 Split", step_num=1)

    candidate_paths = [
        csv_filepath,
        os.path.join("data", "breast_cancer_cleaned.csv"),
        "breast_cancer_cleaned.csv",
        os.path.join(os.path.dirname(__file__), "breast_cancer_cleaned.csv") if "__file__" in globals() else "breast_cancer_cleaned.csv"
    ]

    resolved_path = None
    for p in candidate_paths:
        if os.path.exists(p):
            resolved_path = p
            break

    if resolved_path is None:
        raise FileNotFoundError(f"Could not locate cleaned dataset at {candidate_paths}")

    print(f"Loading cleaned dataset from: {os.path.abspath(resolved_path)}")
    df = pd.read_csv(resolved_path)

    if 'diagnosis' not in df.columns:
        raise KeyError("Target column 'diagnosis' missing from cleaned dataset.")

    X = df.drop(columns=['diagnosis'])
    y = df['diagnosis'].astype(int)
    feature_names = list(X.columns)

    print(f"Dataset Dimensions: {X.shape[0]} records, {X.shape[1]} features.")
    print(f"Target Distribution: Benign (0) = {(y == 0).sum()}, Malignant (1) = {(y == 1).sum()}")

    # 80:20 Stratified Train-Test Split (matching supervised pipeline exactly)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print(f"Training partition : {len(X_train)} samples (80.0%)")
    print(f"Testing partition  : {len(X_test)} samples (20.0%) [Isolated holdout]")

    # Preprocessing: Fit scaler and imputer STRICTLY on X_train
    imputer = SimpleImputer(strategy='median')
    scaler = StandardScaler()

    X_train_imp = imputer.fit_transform(X_train)
    X_train_scaled = scaler.fit_transform(X_train_imp)

    X_test_imp = imputer.transform(X_test)
    X_test_scaled = scaler.transform(X_test_imp)

    # Full dataset scaled using training parameters (for global visualization/transductive analysis)
    X_full_scaled = scaler.transform(imputer.transform(X))

    print("\n[Leakage-Free Preprocessing Confirmed]:")
    print(" - Median imputer and StandardScaler fitted strictly on training partition.")
    print(" - Target labels y_train and y_test are COMPLETELY ISOLATED from unsupervised models.")

    return {
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train,
        'y_test': y_test,
        'X_train_scaled': X_train_scaled,
        'X_test_scaled': X_test_scaled,
        'X_full_scaled': X_full_scaled,
        'feature_names': feature_names,
        'imputer': imputer,
        'scaler': scaler,
        'y_full': y
    }


# ==============================================================================
# HUNGARIAN ALGORITHM FOR POST-HOC CLUSTER LABEL ALIGNMENT
# ==============================================================================
def align_clusters_hungarian(y_true: np.ndarray, cluster_labels: np.ndarray) -> tuple[np.ndarray, dict]:
    """
    Aligns arbitrary unsupervised cluster labels to true clinical class labels
    (0 = Benign, 1 = Malignant) using the Hungarian algorithm (Kuhn-Munkres).

    Mathematical Formulation:
        Let C be the contingency matrix where C[i, j] is the count of samples
        in true class i assigned to cluster j.
        Cost matrix: cost = max(C) - C (or -C).
        linear_sum_assignment finds a bijective mapping sigma minimizing total cost,
        which maximizes the total overlapping samples.

    IMPORTANT SCIENTIFIC NOTE:
        This alignment is performed strictly post-hoc for external evaluation.
        The clustering algorithm discovered clusters without supervision.
    """
    unique_clusters = np.unique(cluster_labels)
    unique_classes = np.unique(y_true)

    # Filter out noise (-1) if any
    valid_clusters = [c for c in unique_clusters if c >= 0]
    n_clusters = len(valid_clusters)
    n_classes = len(unique_classes)

    max_dim = max(n_clusters, n_classes)
    contingency = np.zeros((max_dim, max_dim), dtype=int)

    for i, cls in enumerate(unique_classes):
        for j, clst in enumerate(valid_clusters):
            contingency[i, j] = np.sum((y_true == cls) & (cluster_labels == clst))

    # Hungarian algorithm maximizes overlap (minimize negative contingency)
    row_ind, col_ind = linear_sum_assignment(-contingency)

    cluster_to_class_map = {}
    for r, c in zip(row_ind, col_ind):
        if c < n_clusters and r < n_classes:
            cluster_to_class_map[valid_clusters[c]] = unique_classes[r]

    # Map cluster assignments to aligned binary labels
    aligned_labels = np.zeros_like(cluster_labels)
    for clst, cls in cluster_to_class_map.items():
        aligned_labels[cluster_labels == clst] = cls

    return aligned_labels, cluster_to_class_map


# ==============================================================================
# STEP 2: IMPLEMENT K-MEANS CLUSTERING
# ==============================================================================
def train_kmeans(X_train_scaled: np.ndarray,
                 X_test_scaled: np.ndarray,
                 y_train: np.ndarray,
                 y_test: np.ndarray,
                 feature_names: list,
                 random_state: int = 42):
    """
    Fits K-Means clustering with k=2, k-means++ initialization, and evaluates
    performance on both training and held-out test data.
    """
    print_banner("Algorithm 1: K-Means Clustering (k=2, k-means++, n_init=25)", step_num=2)

    kmeans = KMeans(
        n_clusters=2,
        init='k-means++',
        n_init=25,
        max_iter=500,
        random_state=random_state
    )

    # Fit using training features ONLY (never pass y_train)
    kmeans.fit(X_train_scaled)

    train_clusters = kmeans.labels_
    test_clusters = kmeans.predict(X_test_scaled)
    centroids = kmeans.cluster_centers_

    # Internal Clustering Quality
    inertia = kmeans.inertia_
    train_sil = silhouette_score(X_train_scaled, train_clusters)
    test_sil = silhouette_score(X_test_scaled, test_clusters)

    print(f" -> K-Means Training Inertia (SSE) : {inertia:.2f}")
    print(f" -> Training Silhouette Score      : {train_sil:.4f}")
    print(f" -> Test Set Silhouette Score      : {test_sil:.4f}")

    # Centroid Analysis: Top distinguishing features
    diff = np.abs(centroids[0] - centroids[1])
    top_diff_indices = np.argsort(diff)[::-1][:5]
    print("\n[K-Means Cluster Centroids Analysis - Top 5 Separating Features (Z-Score)]: ")
    for idx in top_diff_indices:
        feat = feature_names[idx]
        print(f"    * {feat:<24} | Cluster 0: {centroids[0, idx]:+6.3f} | Cluster 1: {centroids[1, idx]:+6.3f} | Delta: {diff[idx]:.3f}")

    # Post-hoc Hungarian Alignment on Test Set
    aligned_test_labels, mapping = align_clusters_hungarian(y_test, test_clusters)
    print(f"\n[Post-Hoc Hungarian Alignment (Test Set)]:")
    print(f" -> Cluster Mapping: {mapping} (e.g. Cluster {list(mapping.keys())[0]} -> Class {list(mapping.values())[0]})")

    # External Clustering Metrics on Test Set
    ari = adjusted_rand_score(y_test, test_clusters)
    nmi = normalized_mutual_info_score(y_test, test_clusters)
    homo = homogeneity_score(y_test, test_clusters)
    comp = completeness_score(y_test, test_clusters)
    v_meas = v_measure_score(y_test, test_clusters)

    # Post-hoc Classification-style Metrics
    acc = accuracy_score(y_test, aligned_test_labels)
    prec = precision_score(y_test, aligned_test_labels, pos_label=1, zero_division=0)
    rec = recall_score(y_test, aligned_test_labels, pos_label=1, zero_division=0)
    f1 = f1_score(y_test, aligned_test_labels, pos_label=1, zero_division=0)
    cm = confusion_matrix(y_test, aligned_test_labels)
    tn, fp, fn, tp = cm.ravel()

    print(f"\n[K-Means Test Evaluation Metrics]:")
    print(f"  * Silhouette Score      : {test_sil:.4f}")
    print(f"  * Adjusted Rand Index   : {ari:.4f}")
    print(f"  * Normalized Mut. Info  : {nmi:.4f}")
    print(f"  * Homogeneity Score     : {homo:.4f}")
    print(f"  * Completeness Score    : {comp:.4f}")
    print(f"  * V-Measure Score       : {v_meas:.4f}")
    print(f"  * Cluster-Aligned Acc   : {acc:.4f} ({acc*100:.2f}%)")
    print(f"  * Cluster-Aligned Prec  : {prec:.4f}")
    print(f"  * Cluster-Aligned Recall: {rec:.4f} (Malignant Recall)")
    print(f"  * Cluster-Aligned F1    : {f1:.4f}")
    print(f"  * Confusion Matrix      : TN={tn}, FP={fp}, FN={fn}, TP={tp}")

    results = {
        'algorithm': 'K-Means Clustering',
        'n_clusters': 2,
        'inertia': float(inertia),
        'train_silhouette': float(train_sil),
        'test_silhouette': float(test_sil),
        'ari': float(ari),
        'nmi': float(nmi),
        'homogeneity': float(homo),
        'completeness': float(comp),
        'v_measure': float(v_meas),
        'aligned_accuracy': float(acc),
        'aligned_precision': float(prec),
        'aligned_recall': float(rec),
        'aligned_f1': float(f1),
        'confusion_matrix': {'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp)},
        'mapping': {str(k): int(v) for k, v in mapping.items()},
        'train_clusters': train_clusters.tolist(),
        'test_clusters': test_clusters.tolist(),
        'aligned_test_labels': aligned_test_labels.tolist()
    }

    return kmeans, results


# ==============================================================================
# STEP 3: IMPLEMENT GAUSSIAN MIXTURE MODEL (GMM)
# ==============================================================================
def train_gmm(X_train_scaled: np.ndarray,
              X_test_scaled: np.ndarray,
              y_train: np.ndarray,
              y_test: np.ndarray,
              feature_names: list,
              random_state: int = 42):
    """
    Fits Gaussian Mixture Model with 2 components and evaluates covariance types.
    Calculates AIC, BIC, silhouette score, and probabilistic confidence.
    """
    print_banner("Algorithm 2: Gaussian Mixture Model (GMM) (2 Components, EM)", step_num=3)

    # Systematic evaluation of covariance types on training features
    covariance_types = ['full', 'tied', 'diag', 'spherical']
    cov_comparison = []

    for cov in covariance_types:
        model_temp = GaussianMixture(
            n_components=2,
            covariance_type=cov,
            n_init=10,
            random_state=random_state
        )
        model_temp.fit(X_train_scaled)
        aic = model_temp.aic(X_train_scaled)
        bic = model_temp.bic(X_train_scaled)
        cov_comparison.append({'covariance_type': cov, 'AIC': aic, 'BIC': bic})

    cov_df = pd.DataFrame(cov_comparison).sort_values(by='BIC')
    print("[GMM Covariance Structure Evaluation on Training Features]:")
    print(cov_df.to_string(index=False))

    best_cov = cov_df.iloc[0]['covariance_type']
    print(f" -> Selected Covariance Type: '{best_cov}' (Optimal BIC: {cov_df.iloc[0]['BIC']:.2f})")

    # Fit final GMM model
    gmm = GaussianMixture(
        n_components=2,
        covariance_type=best_cov,
        n_init=15,
        random_state=random_state
    )
    gmm.fit(X_train_scaled)

    train_clusters = gmm.predict(X_train_scaled)
    test_clusters = gmm.predict(X_test_scaled)
    test_probs = gmm.predict_proba(X_test_scaled)

    train_bic = gmm.bic(X_train_scaled)
    train_aic = gmm.aic(X_train_scaled)
    test_bic = gmm.bic(X_test_scaled)
    test_aic = gmm.aic(X_test_scaled)

    train_sil = silhouette_score(X_train_scaled, train_clusters)
    test_sil = silhouette_score(X_test_scaled, test_clusters)

    # Probabilistic Confidence: Average maximum posterior probability
    test_confidence = np.mean(np.max(test_probs, axis=1))

    print(f" -> Training AIC: {train_aic:.2f} | Training BIC: {train_bic:.2f}")
    print(f" -> Testing AIC : {test_aic:.2f} | Testing BIC : {test_bic:.2f}")
    print(f" -> Training Silhouette Score      : {train_sil:.4f}")
    print(f" -> Test Set Silhouette Score      : {test_sil:.4f}")
    print(f" -> Average Posterior Probability  : {test_confidence:.4f} (Soft assignment certainty)")

    # Post-hoc Hungarian Alignment on Test Set
    aligned_test_labels, mapping = align_clusters_hungarian(y_test, test_clusters)
    print(f"\n[Post-Hoc Hungarian Alignment (Test Set)]:")
    print(f" -> Cluster Mapping: {mapping}")

    # External Clustering Metrics on Test Set
    ari = adjusted_rand_score(y_test, test_clusters)
    nmi = normalized_mutual_info_score(y_test, test_clusters)
    homo = homogeneity_score(y_test, test_clusters)
    comp = completeness_score(y_test, test_clusters)
    v_meas = v_measure_score(y_test, test_clusters)

    # Post-hoc Classification-style Metrics
    acc = accuracy_score(y_test, aligned_test_labels)
    prec = precision_score(y_test, aligned_test_labels, pos_label=1, zero_division=0)
    rec = recall_score(y_test, aligned_test_labels, pos_label=1, zero_division=0)
    f1 = f1_score(y_test, aligned_test_labels, pos_label=1, zero_division=0)
    cm = confusion_matrix(y_test, aligned_test_labels)
    tn, fp, fn, tp = cm.ravel()

    print(f"\n[GMM Test Evaluation Metrics]:")
    print(f"  * Silhouette Score      : {test_sil:.4f}")
    print(f"  * Adjusted Rand Index   : {ari:.4f}")
    print(f"  * Normalized Mut. Info  : {nmi:.4f}")
    print(f"  * Homogeneity Score     : {homo:.4f}")
    print(f"  * Completeness Score    : {comp:.4f}")
    print(f"  * V-Measure Score       : {v_meas:.4f}")
    print(f"  * Cluster-Aligned Acc   : {acc:.4f} ({acc*100:.2f}%)")
    print(f"  * Cluster-Aligned Prec  : {prec:.4f}")
    print(f"  * Cluster-Aligned Recall: {rec:.4f} (Malignant Recall)")
    print(f"  * Cluster-Aligned F1    : {f1:.4f}")
    print(f"  * Confusion Matrix      : TN={tn}, FP={fp}, FN={fn}, TP={tp}")

    results = {
        'algorithm': 'Gaussian Mixture Model (GMM)',
        'n_components': 2,
        'covariance_type': best_cov,
        'train_aic': float(train_aic),
        'train_bic': float(train_bic),
        'test_aic': float(test_aic),
        'test_bic': float(test_bic),
        'avg_posterior_confidence': float(test_confidence),
        'train_silhouette': float(train_sil),
        'test_silhouette': float(test_sil),
        'ari': float(ari),
        'nmi': float(nmi),
        'homogeneity': float(homo),
        'completeness': float(comp),
        'v_measure': float(v_meas),
        'aligned_accuracy': float(acc),
        'aligned_precision': float(prec),
        'aligned_recall': float(rec),
        'aligned_f1': float(f1),
        'confusion_matrix': {'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp)},
        'mapping': {str(k): int(v) for k, v in mapping.items()},
        'train_clusters': train_clusters.tolist(),
        'test_clusters': test_clusters.tolist(),
        'test_probabilities': test_probs.tolist(),
        'aligned_test_labels': aligned_test_labels.tolist()
    }

    return gmm, results, cov_df


# ==============================================================================
# STEP 4: SAVE ARTIFACTS AND RESULTS
# ==============================================================================
def save_unsupervised_results(kmeans_model,
                             gmm_model,
                             kmeans_results: dict,
                             gmm_results: dict,
                             cov_df: pd.DataFrame,
                             data_dict: dict,
                             output_dir: str = "results/unsupervised"):
    """
    Persists all unsupervised models, evaluation metrics, and cluster assignments.
    """
    print_banner("Persist Unsupervised Artifacts to results/unsupervised/", step_num=4)

    os.makedirs(output_dir, exist_ok=True)
    models_dir = os.path.join(output_dir, "models")
    os.makedirs(models_dir, exist_ok=True)

    # 1. Save Trained Models
    kmeans_pkl = os.path.join(models_dir, "kmeans_model.pkl")
    gmm_pkl = os.path.join(models_dir, "gmm_model.pkl")
    joblib.dump(kmeans_model, kmeans_pkl)
    joblib.dump(gmm_model, gmm_pkl)
    print(f" -> [Model 1/2] Saved K-Means Pipeline to: {kmeans_pkl}")
    print(f" -> [Model 2/2] Saved GMM Pipeline to: {gmm_pkl}")

    # 2. Comparison Summary DataFrame
    rows = [
        {
            'Algorithm': 'K-Means Clustering',
            'Parameters': 'k=2, k-means++, n_init=25',
            'Silhouette Score': round(kmeans_results['test_silhouette'], 4),
            'Adjusted Rand Index (ARI)': round(kmeans_results['ari'], 4),
            'Normalized Mutual Info (NMI)': round(kmeans_results['nmi'], 4),
            'Homogeneity Score': round(kmeans_results['homogeneity'], 4),
            'Completeness Score': round(kmeans_results['completeness'], 4),
            'V-Measure Score': round(kmeans_results['v_measure'], 4),
            'Post-Hoc Aligned Accuracy': round(kmeans_results['aligned_accuracy'], 4),
            'Post-Hoc Aligned Precision': round(kmeans_results['aligned_precision'], 4),
            'Post-Hoc Aligned Recall': round(kmeans_results['aligned_recall'], 4),
            'Post-Hoc Aligned F1-Score': round(kmeans_results['aligned_f1'], 4),
            'True Negatives (TN)': kmeans_results['confusion_matrix']['tn'],
            'False Positives (FP)': kmeans_results['confusion_matrix']['fp'],
            'False Negatives (FN)': kmeans_results['confusion_matrix']['fn'],
            'True Positives (TP)': kmeans_results['confusion_matrix']['tp']
        },
        {
            'Algorithm': 'Gaussian Mixture Model (GMM)',
            'Parameters': f"2 components, cov='{gmm_results['covariance_type']}', n_init=15",
            'Silhouette Score': round(gmm_results['test_silhouette'], 4),
            'Adjusted Rand Index (ARI)': round(gmm_results['ari'], 4),
            'Normalized Mutual Info (NMI)': round(gmm_results['nmi'], 4),
            'Homogeneity Score': round(gmm_results['homogeneity'], 4),
            'Completeness Score': round(gmm_results['completeness'], 4),
            'V-Measure Score': round(gmm_results['v_measure'], 4),
            'Post-Hoc Aligned Accuracy': round(gmm_results['aligned_accuracy'], 4),
            'Post-Hoc Aligned Precision': round(gmm_results['aligned_precision'], 4),
            'Post-Hoc Aligned Recall': round(gmm_results['aligned_recall'], 4),
            'Post-Hoc Aligned F1-Score': round(gmm_results['aligned_f1'], 4),
            'True Negatives (TN)': gmm_results['confusion_matrix']['tn'],
            'False Positives (FP)': gmm_results['confusion_matrix']['fp'],
            'False Negatives (FN)': gmm_results['confusion_matrix']['fn'],
            'True Positives (TP)': gmm_results['confusion_matrix']['tp']
        }
    ]

    unsupervised_df = pd.DataFrame(rows)
    csv_path = os.path.join(output_dir, "unsupervised_model_comparison.csv")
    unsupervised_df.to_csv(csv_path, index=False)
    print(f" -> [Artifact 1/4] Saved Unsupervised Comparison CSV to: {csv_path}")

    # 3. JSON Detailed Results
    json_path = os.path.join(output_dir, "unsupervised_evaluation.json")
    full_json = {
        'algorithms_evaluated': ['K-Means Clustering', 'Gaussian Mixture Model (GMM)'],
        'sample_split': {
            'train_records': len(data_dict['X_train']),
            'test_records': len(data_dict['X_test']),
            'feature_count': len(data_dict['feature_names'])
        },
        'kmeans': kmeans_results,
        'gmm': gmm_results,
        'gmm_covariance_evaluation': cov_df.to_dict(orient='records')
    }
    with open(json_path, 'w') as f:
        json.dump(full_json, f, indent=4)
    print(f" -> [Artifact 2/4] Saved Evaluation Results JSON to: {json_path}")

    # 4. Save Sample-Level Cluster Assignments (Test Set)
    test_assignments_df = pd.DataFrame({
        'Sample_Index': data_dict['X_test'].index,
        'True_Diagnosis': data_dict['y_test'].values,
        'True_Class_Label': ['Benign' if y == 0 else 'Malignant' for y in data_dict['y_test']],
        'KMeans_Raw_Cluster': kmeans_results['test_clusters'],
        'KMeans_Aligned_Prediction': kmeans_results['aligned_test_labels'],
        'GMM_Raw_Cluster': gmm_results['test_clusters'],
        'GMM_Aligned_Prediction': gmm_results['aligned_test_labels'],
        'GMM_Prob_Cluster_0': [p[0] for p in gmm_results['test_probabilities']],
        'GMM_Prob_Cluster_1': [p[1] for p in gmm_results['test_probabilities']]
    })
    assignments_path = os.path.join(output_dir, "cluster_assignments.csv")
    test_assignments_df.to_csv(assignments_path, index=False)
    print(f" -> [Artifact 3/4] Saved Cluster Assignments CSV to: {assignments_path}")

    # 5. Text Audit Report
    report_path = os.path.join(output_dir, "unsupervised_report.txt")
    report_lines = [
        "=" * 80,
        "BREASTCARE AI: UNSUPERVISED LEARNING EVALUATION REPORT",
        "Algorithms: K-Means Clustering & Gaussian Mixture Model (GMM)",
        "=" * 80,
        "",
        "1. EXPERIMENTAL METHODOLOGY",
        "-" * 50,
        f"Cleaned Dataset Records       : 569 observations",
        f"Input Features               : 30 numerical cell morphology features",
        f"Train-Test Partition         : 80% Train ({len(data_dict['X_train'])} samples) / 20% Test ({len(data_dict['X_test'])} samples)",
        f"Target Class Isolation       : 'diagnosis' strictly withheld during training",
        f"Feature Scaling              : SimpleImputer(median) -> StandardScaler fit ONLY on X_train",
        "",
        "2. UNSUPERVISED EVALUATION METRICS TABLE (INDEPENDENT TEST SET: 114 SAMPLES)",
        "-" * 80,
        unsupervised_df.to_string(index=False),
        "-" * 80,
        "",
        "3. ALGORITHM-SPECIFIC PARAMETERS & CLINICAL FINDINGS",
        "-" * 50,
        "A. K-MEANS CLUSTERING:",
        f"   - Clusters (k)            : 2",
        f"   - Initialization          : k-means++ (n_init=25, random_state=42)",
        f"   - Training Inertia (SSE)  : {kmeans_results['inertia']:.2f}",
        f"   - Test Silhouette Score   : {kmeans_results['test_silhouette']:.4f}",
        f"   - Adjusted Rand Index     : {kmeans_results['ari']:.4f}",
        f"   - Normalized Mut. Info    : {kmeans_results['nmi']:.4f}",
        f"   - Post-Hoc Aligned Acc    : {kmeans_results['aligned_accuracy']*100:.2f}% (FN={kmeans_results['confusion_matrix']['fn']})",
        "",
        "B. GAUSSIAN MIXTURE MODEL (GMM):",
        f"   - Components              : 2",
        f"   - Covariance Type         : {gmm_results['covariance_type']}",
        f"   - Training BIC / AIC      : {gmm_results['train_bic']:.2f} / {gmm_results['train_aic']:.2f}",
        f"   - Test Silhouette Score   : {gmm_results['test_silhouette']:.4f}",
        f"   - Adjusted Rand Index     : {gmm_results['ari']:.4f}",
        f"   - Normalized Mut. Info    : {gmm_results['nmi']:.4f}",
        f"   - Post-Hoc Aligned Acc    : {gmm_results['aligned_accuracy']*100:.2f}% (FN={gmm_results['confusion_matrix']['fn']})",
        f"   - Average Posterior Conf  : {gmm_results['avg_posterior_confidence']*100:.2f}%",
        "",
        "4. METHODOLOGICAL LIMITATIONS & SCIENTIFIC RIGOR",
        "-" * 50,
        "- Cluster labels (0, 1) are arbitrary geometric identifiers without innate clinical meaning.",
        "- Hungarian alignment is performed post-hoc exclusively to gauge external concordances.",
        "- Unsupervised models must never replace supervised classifiers when ground truth is known.",
        "=" * 80
    ]
    with open(report_path, 'w') as f:
        f.write("\n".join(report_lines))
    print(f" -> [Artifact 4/4] Saved Unsupervised Report TXT to: {report_path}")

    return {
        'comparison_df': unsupervised_df,
        'csv_path': csv_path,
        'json_path': json_path,
        'assignments_path': assignments_path,
        'report_path': report_path
    }


# ==============================================================================
# MAIN RUNNER
# ==============================================================================
def main():
    print("=" * 80)
    print(" BREASTCARE AI: UNSUPERVISED LEARNING PIPELINE")
    print(" Algorithms: K-Means Clustering & Gaussian Mixture Model (GMM)")
    print("=" * 80)

    # Step 1: Load data and apply leakage-free preprocessing
    data_dict = load_and_split_data()

    # Step 2: K-Means Clustering
    kmeans_model, kmeans_results = train_kmeans(
        data_dict['X_train_scaled'],
        data_dict['X_test_scaled'],
        data_dict['y_train'].values,
        data_dict['y_test'].values,
        data_dict['feature_names'],
        random_state=42
    )

    # Step 3: Gaussian Mixture Model (GMM)
    gmm_model, gmm_results, cov_df = train_gmm(
        data_dict['X_train_scaled'],
        data_dict['X_test_scaled'],
        data_dict['y_train'].values,
        data_dict['y_test'].values,
        data_dict['feature_names'],
        random_state=42
    )

    # Step 4: Persist all artifacts
    save_unsupervised_results(
        kmeans_model,
        gmm_model,
        kmeans_results,
        gmm_results,
        cov_df,
        data_dict,
        output_dir="results/unsupervised"
    )

    print("\n" + "=" * 80)
    print(" UNSUPERVISED LEARNING PIPELINE COMPLETED SUCCESSFULLY!")
    print("=" * 80)


if __name__ == "__main__":
    main()
