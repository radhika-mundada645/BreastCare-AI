# BreastCare AI – Breast Cancer Detection and Prediction Using Machine Learning

**End-to-End System:** Data Cleaning, Automated Preprocessing, Multi-Model Training, Rigorous Cross-Validation, and Clinical Model Selection  
**Dataset:** Wisconsin Breast Cancer Diagnostic Dataset (WDBC)  
**Author:** AI/ML Project Team  
**Primary Source File:** `breast-cancer (1).csv`  
**Cleaned Dataset:** `data/breast_cancer_cleaned.csv` / `breast_cancer_cleaned.csv`  
**Data Cleaning Script:** `data_cleaning.py`  
**Training & Evaluation Script:** `train_model.py`  
**Consolidated Output Directory:** `results/`  
**Persisted Production Pipeline:** `results/models/best_model.pkl`  

---

## 1. Project Overview & Clinical Objective

**BreastCare AI** is an advanced clinical machine learning system developed to classify breast tumors as either **Benign (0, non-cancerous)** or **Malignant (1, cancerous)** using 30 morphological measurements computed from digitized Fine Needle Aspirate (FNA) biopsy images of breast masses.

### The Clinical Imperative: False Negatives vs. False Positives
In clinical oncology:
* **False Negative (Type II Error):** A patient with a **Malignant tumor** is erroneously classified as **Benign**. This is a life-threatening failure mode because treatment is delayed, allowing tumor cells to invade surrounding tissue and metastasize.
* **False Positive (Type I Error):** A patient with a **Benign tumor** is flagged as **Malignant**. This causes temporary psychological distress and triggers confirmatory biopsies, but does not threaten patient survival.

**Engineering Design Principle:** Model evaluation cannot rely on Accuracy alone. **Malignant Recall (Sensitivity)**, **F1-Score**, and **ROC-AUC** must be prioritized during algorithm selection.

---

## 2. End-to-End System Architecture

```mermaid
flowchart TD
    subgraph Data_Cleaning ["Phase 1: Data Cleaning & Sanitization (data_cleaning.py)"]
        A["Raw CSV ('breast-cancer (1).csv')<br>569 rows x 32 columns"] --> B["Audit Missing Values & Duplicates<br>(100% complete, 0 dupes)"]
        B --> C["Drop Administrative 'id' Column<br>(Prevent memorization / overfitting)"]
        C --> D["Binary Target Encoding<br>B -> 0 (Benign), M -> 1 (Malignant)"]
        D --> E["Outlier & Collinearity Analysis<br>(Outliers clinically preserved)"]
        E --> F["Quality Gate & Export<br>'breast_cancer_cleaned.csv' (569 x 31)"]
    end

    subgraph Model_Pipeline ["Phase 2: Training & Evaluation (train_model.py)"]
        F --> G["Stratified Train-Test Split<br>Train: 455 (80%), Test: 114 (20%), random_state=42"]
        G --> H["5-Fold Stratified Cross-Validation on Train Set"]
        H --> H1["Model 1: SVM (RBF)<br>(StandardScaler + SVC)"]
        H --> H2["Model 2: Decision Tree<br>(Tuned: max_depth=4, entropy)"]
        H --> H3["Model 3: Logistic Regression<br>(StandardScaler + LogReg)"]
        H --> H4["Model 4: Random Forest<br>(Tuned: 50 trees, balanced)"]
        H1 & H2 & H3 & H4 --> I["Model Training on Full 80% Train Set"]
        I --> J["Independent Test Set Evaluation (114 samples)"]
        J --> K["Generate 11 Visualizations & Artifacts"]
        K --> L{"Multi-Criteria Clinical Selection<br>(Recall + F1 + ROC-AUC + Accuracy)"}
        L --> M["Winning Model: SVM (RBF)<br>Accuracy: 97.37% | Recall: 92.86% | Precision: 100%"]
        M --> N["Persist Production Artifacts strictly inside results/<br>results/models/best_model.pkl, results/training_report.txt"]
    end
```

---

## 3. Training and Testing Data Distribution (80:20 Split)

The cleaned Wisconsin Breast Cancer dataset consists of **569 total patient records**. To prepare the data for training, validation, and unbiased final evaluation, we applied a **Stratified 80:20 Train-Test Split**:

```python
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)
```

### Actual Data Partitioning & Class Distribution Table

| Partition | Record Count | Percentage | Benign (Class 0) | Malignant (Class 1) | Stratification Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Total Cleaned Dataset** | **569** | **100.0%** | **357 (62.74%)** | **212 (37.26%)** | Full curated clinical biopsy dataset |
| **Training Set (`X_train`, `y_train`)** | **455** | **80.0%** | **285 (62.64%)** | **170 (37.36%)** | Used strictly for 5-fold CV & model fitting |
| **Testing Set (`X_test`, `y_test`)** | **114** | **20.0%** | **72 (63.16%)** | **42 (36.84%)** | Locked holdout set; untouched until final testing |

*Deviation:* The difference in class proportions between the training and testing partitions is under **0.52%**, confirming near-perfect stratification.

### Why Choose an 80:20 Split? (Scientific & Statistical Rationale)

1. **Statistical Power & Sample Sufficiency (Pareto Principle):**  
   In medical datasets with hundreds rather than millions of records, algorithms like Support Vector Machines (SVM with RBF kernel) require adequate sample diversity to construct the optimal separating hyperplane. Allocating 80% (455 records) ensures the algorithms have sufficient observations across all 30 morphological features to capture subtle cellular atypia without underfitting.
2. **Reliable Malignant Recall Estimation:**  
   Because malignant tumors represent the clinical minority class (~37%), a smaller test split (e.g. 90:10 with only ~21 malignant cases) would create high variance in metric calculation, where a single false negative would swing recall by nearly 5%. With an 80:20 split, the test set retains **42 malignant patients**, allowing us to measure Malignant Recall (Sensitivity) with strong statistical confidence intervals ($\approx 2.38\%$ per sample).
3. **Symmetry with 5-Fold Cross-Validation:**  
   Within the 455 training records, 5-Fold Stratified Cross-Validation yields **91 samples per validation fold** ($455 / 5 = 91$). This creates structural harmony where internal validation fold sizes closely approximate the independent holdout test set (114 samples), minimizing discrepancy between CV performance and real test generalization.
4. **Leakage-Free Holdout Protocol:**  
   Reserving 20% of the dataset as a strictly quarantined holdout set ensures that hyperparameter tuning (e.g., Decision Tree and Random Forest Grid Searches) and feature scaling parameters ($\mu, \sigma$) never observe test records, completely eliminating optimistic bias and data leakage.

---

## 4. The Four Finalized Classification Algorithms

Per project requirements, exactly four algorithms were implemented, trained, and compared:

| Algorithm | Preprocessing Pipeline | Hyperparameters & Configuration | Theoretical Working & Strengths |
| :--- | :--- | :--- | :--- |
| **1. Support Vector Machine (SVM)** | `SimpleImputer` $\rightarrow$ `StandardScaler` | `kernel='rbf'`, `probability=True`, `C=1.0`, `gamma='scale'`, `random_state=42` | Finds an optimal non-linear maximum-margin separating hyperplane in infinite-dimensional Hilbert space using the Gaussian Radial Basis Function (RBF) kernel. Highly effective for high-dimensional biological data where decision boundaries are non-linear. |
| **2. Decision Tree Classifier** | `SimpleImputer` (No scaling required) | Tuned via 5-Fold CV: `criterion='entropy'`, `max_depth=4`, `min_samples_split=2`, `min_samples_leaf=2`, `random_state=42` | Non-parametric model learning recursive orthogonal decision boundaries based on Information Gain (Shannon Entropy). Provides an interpretable tree structure resembling clinical diagnostic protocols. |
| **3. Logistic Regression** | `SimpleImputer` $\rightarrow$ `StandardScaler` | `max_iter=5000`, `penalty='l2'`, `C=1.0`, `solver='lbfgs'`, `random_state=42` | Parametric linear probabilistic classifier estimating the log-odds of malignancy via the sigmoid function. Highly interpretable standardized coefficients indicating protective vs. risk factors. |
| **4. Random Forest Classifier** | `SimpleImputer` (No scaling required) | Tuned via 5-Fold CV: `n_estimators=50`, `max_depth=None`, `min_samples_split=2`, `min_samples_leaf=1`, `class_weight='balanced'`, `random_state=42` | Ensemble learning method combining multiple de-correlated decision trees built via bootstrap aggregating (bagging) and random feature subspace sampling ($\approx \sqrt{p}$). Significantly reduces variance and eliminates the overfitting tendencies of single decision trees. |

> **Note on Feature Scaling:** Tree-based models (Decision Tree and Random Forest) partition feature space by threshold comparisons ($X_j \le \theta$) and are invariant to monotonic transformations. Thus, they require no feature scaling. In contrast, SVM (calculates Euclidean distances in dual space) and Logistic Regression (optimizes via gradient-based L-BFGS with L2 regularization) are scale-dependent and require `StandardScaler` to prevent high-magnitude features like `area_mean` (~1000) from dominating low-magnitude features like `smoothness_mean` (~0.1).

---

## 5. 5-Fold Stratified Cross-Validation Results (Training Data Only)

To guarantee no data leakage, all preprocessing transformations were fitted strictly inside the training folds. The test set remained completely untouched during cross-validation.

| Algorithm | CV Accuracy (Mean $\pm$ Std) | CV Malignant Recall | CV Precision | CV F1-Score | CV ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **SVM (RBF Kernel)** | **0.9714 $\pm$ 0.0054** | **0.9471 $\pm$ 0.0343** | **0.9769 $\pm$ 0.0210** | **0.9610 $\pm$ 0.0082** | **0.9949 $\pm$ 0.0050** |
| **Logistic Regression** | 0.9736 $\pm$ 0.0149 | 0.9529 $\pm$ 0.0399 | 0.9771 $\pm$ 0.0280 | 0.9640 $\pm$ 0.0207 | 0.9958 $\pm$ 0.0047 |
| **Random Forest (Tuned)** | 0.9692 $\pm$ 0.0128 | 0.9529 $\pm$ 0.0300 | 0.9643 $\pm$ 0.0116 | 0.9584 $\pm$ 0.0176 | 0.9873 $\pm$ 0.0096 |
| **Decision Tree (Tuned)** | 0.9407 $\pm$ 0.0215 | 0.8824 $\pm$ 0.0617 | 0.9558 $\pm$ 0.0137 | 0.9163 $\pm$ 0.0341 | 0.9472 $\pm$ 0.0265 |

*Key Takeaway:* SVM demonstrated exceptional cross-validation stability, exhibiting the lowest standard deviation across folds ($\sigma = 0.0054$ in accuracy, $\sigma = 0.0082$ in F1), indicating strong consistency across arbitrary sample splits.

---

## 6. Independent Holdout Test Set Evaluation (114 Patients)

The 20% holdout test set contained **72 Benign (0)** and **42 Malignant (1)** patients.

### Comprehensive Comparison Table

| Algorithm | Test Accuracy | Test Precision (Malignant) | Test Recall (Malignant) | Test F1-Score | Test ROC-AUC | True Negatives (TN) | False Positives (FP) | False Negatives (FN) | True Positives (TP) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SVM (RBF)** *(Selected Best)* | **0.9737 (97.37%)** | **1.0000 (100.0%)** | **0.9286 (92.86%)** | **0.9630** | **0.9947** | **72** | **0** | **3** | **39** |
| **Logistic Regression** | 0.9649 (96.49%) | 0.9750 (97.50%) | 0.9286 (92.86%) | 0.9512 | 0.9960 | 71 | 1 | 3 | 39 |
| **Random Forest** | 0.9649 (96.49%) | 1.0000 (100.0%) | 0.9048 (90.48%) | 0.9500 | 0.9947 | 72 | 0 | 4 | 38 |
| **Decision Tree** | 0.9298 (92.98%) | 1.0000 (100.0%) | 0.8095 (80.95%) | 0.8947 | 0.9563 | 72 | 0 | 8 | 34 |

---

## 7. Model Selection Justification

A clinical composite scoring formula was established:
$$\text{Clinical Composite Score} = 0.35 \times \text{Recall} + 0.25 \times \text{F1} + 0.20 \times \text{ROC-AUC} + 0.20 \times \text{Accuracy}$$

| Algorithm | Test Recall | Test F1 | Test ROC-AUC | Test Accuracy | Composite Clinical Score | Final Rank |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **SVM (RBF Kernel)** | **0.9286** | **0.9630** | **0.9947** | **0.9737** | **0.9594** | **Rank 1 (WINNER)** |
| **Logistic Regression** | 0.9286 | 0.9512 | 0.9960 | 0.9649 | 0.9550 | Rank 2 |
| **Random Forest** | 0.9048 | 0.9500 | 0.9947 | 0.9649 | 0.9461 | Rank 3 |
| **Decision Tree** | 0.8095 | 0.8947 | 0.9563 | 0.9298 | 0.8842 | Rank 4 |

### Why SVM (RBF) Was Selected as the Winning Model
1. **Highest Overall Accuracy:** Achieved **97.37%** on the independent test set, surpassing the project goal of >90%.
2. **Superior F1-Score:** Reached **0.9630**, providing the best harmonic balance between precision and sensitivity.
3. **Zero False Positives ($\text{FP}=0$):** Achieved **100% Precision** on malignant classifications—every patient predicted as malignant was truly malignant.
4. **Lowest Clinical Risk:** Tied with Logistic Regression for lowest False Negatives ($\text{FN}=3$), whereas Decision Tree missed 8 malignant cases ($\text{FN}=8$) and Random Forest missed 4 cases ($\text{FN}=4$).
5. **Robust Non-Linear Margin:** The RBF kernel effectively separates complex morphological boundary overlaps that a single linear plane cannot fully resolve.

---

## 8. Directory Structure of Generated Results

All outputs are strictly organized inside the `results/` folder:

```
results/
│
├── models/
│   └── best_model.pkl                          <- Serialized production pipeline (SimpleImputer + StandardScaler + SVC)
│
├── visualizations/
│   ├── 01_model_comparison.png                 <- Multi-metric grouped comparison of all 4 models
│   ├── 02_accuracy_comparison.png              <- Test accuracy bar chart
│   ├── 03_precision_comparison.png             <- Precision bar chart (Malignant class)
│   ├── 04_recall_comparison.png                <- Malignant recall (Sensitivity) bar chart
│   ├── 05_f1_score_comparison.png              <- Test F1-Score bar chart
│   ├── 06_roc_curves.png                       <- Multi-algorithm combined ROC curves with AUCs
│   ├── 07_confusion_matrices.png               <- 2x2 grid of confusion matrices for all 4 models
│   ├── 08_decision_tree_visualization.png      <- Decision Tree structure diagram (plot_tree)
│   ├── 09_random_forest_feature_importance.png <- Top 15 Random Forest feature importances
│   ├── 10_logistic_regression_coefficients.png <- Top 15 Logistic Regression standardized coefficients
│   └── 11_model_comparison_dashboard.png       <- 4-panel executive performance dashboard
│
├── model_comparison.csv                        <- CSV table of test and CV metrics for all 4 algorithms
├── evaluation_results.json                     <- Complete JSON dictionary of all metrics & hyperparams
├── feature_names.json                          <- Ordered list of 30 medical features for inference
└── training_report.txt                         <- Comprehensive executive training & audit text report
```

---

## 9. Visualizations Gallery

All 11 generated figures are saved in high resolution (300 DPI) inside `results/visualizations/`:

1. `01_model_comparison.png`: Grouped bar chart comparing Test Accuracy, Test Precision, Test Recall, and Test F1-Score across all 4 algorithms side by side.
2. `02_accuracy_comparison.png`: Test accuracy comparison bar chart for all 4 models with score labels.
3. `03_precision_comparison.png`: Malignant-class precision comparison showing SVM, Decision Tree, and Random Forest achieving 100% precision.
4. `04_recall_comparison.png`: Malignant-class recall highlighting high detection rates of SVM and Logistic Regression (92.86%).
5. `05_f1_score_comparison.png`: F1-Score comparison demonstrating SVM's overall lead (0.9630).
6. `06_roc_curves.png`: Multi-model ROC plot showing all four algorithms on the same graph with AUC scores (Logistic Regression = 0.9960, SVM = 0.9947, Random Forest = 0.9947, Decision Tree = 0.9563).
7. `07_confusion_matrices.png`: 2x2 grid of confusion matrix heatmaps showing TN, FP, FN, and TP counts for all 4 algorithms.
8. `08_decision_tree_visualization.png`: Structural diagram of the trained Decision Tree showing root split on `concave points_worst` $\le 0.158$, Gini/Entropy values, and class distribution at each node.
9. `09_random_forest_feature_importance.png`: Feature importance chart confirming `concave points_worst`, `perimeter_worst`, and `radius_worst` as primary decision drivers.
10. `10_logistic_regression_coefficients.png`: Standardized coefficient bar chart showing top positive log-odds risk factors (e.g., `radius_worst`, `concave points_worst`) and protective negative factors.
11. `11_model_comparison_dashboard.png`: Unified 4-panel executive dashboard for slides and presentations.

---

## 10. How to Execute the Project

### Step A: Run Data Cleaning
```bash
python data_cleaning.py
```
*Validates the raw CSV, removes `id`, encodes the target, verifies data types, checks outliers, generates correlation heatmaps, and saves `breast_cancer_cleaned.csv`.*

### Step B: Run Model Training & Evaluation
```bash
python train_model.py
```
*Executes the stratified 80:20 split, 5-fold cross-validation on train data, Decision Tree and Random Forest hyperparameter tuning, model evaluation on test set, generates all 11 charts into `results/visualizations/`, selects the best model, and saves all outputs inside `results/`.*

---

## 11. Teacher Demonstration & Viva Examination Guide

| Viva Question | High-Scoring Technical & Clinical Answer |
| :--- | :--- |
| **Q1: Why did you compare SVM, Decision Tree, Logistic Regression, and Random Forest?** | *"They represent four foundational families of machine learning: (1) Logistic Regression is a parametric linear model; (2) Decision Tree is a non-parametric rule-based model; (3) Random Forest is an ensemble bagging model reducing tree variance; and (4) SVM with an RBF kernel is a maximum-margin kernelized non-linear model. Comparing them allows us to assess linear vs non-linear separability and single-tree vs ensemble performance."* |
| **Q2: Why is Malignant Recall more important than Accuracy?** | *"In breast cancer screening, a False Negative means a patient with malignant cancer is told they are healthy. This delays surgery or chemotherapy, allowing the cancer to metastasize, which is potentially fatal. Accuracy treats False Positives and False Negatives equally, but clinically, a False Negative is vastly more dangerous. Thus, Malignant Recall (Sensitivity) is our primary clinical safety metric."* |
| **Q3: How does Random Forest improve upon a single Decision Tree?** | *"A single decision tree has high variance and easily overfits training noise. Random Forest constructs an ensemble of de-correlated trees using bootstrap aggregating (bagging) and random feature subspace sampling at each split ($\approx \sqrt{p}$). By averaging the probabilistic predictions of 50 trees, Random Forest significantly reduces variance, raising test accuracy from 92.98% (Decision Tree) to 96.49% (Random Forest)."* |
| **Q4: Why do Decision Tree and Random Forest not need feature scaling?** | *"Tree-based models evaluate splits using monotonic order relations ($X_j \le \text{threshold}$) based on information gain or Gini impurity reduction. Because scaling preserves the relative ordering of data points, it does not alter tree partition locations or predictions. Conversely, SVM uses Euclidean distance and Logistic Regression uses gradient descent with L2 penalty, making both highly sensitive to feature scale."* |
| **Q5: What are the root features in the Decision Tree and Random Forest?** | *"Both models independently identified `concave points_worst`, `radius_worst`, and `perimeter_worst` as the most influential features. In the Decision Tree, `concave points_worst` forms the root split. In Random Forest, worst-cell geometric dimensions carry the highest Gini importance scores, aligning with medical pathology where severe cellular boundary irregularities signal malignancy."* |
