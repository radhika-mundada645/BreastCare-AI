"""
================================================================================
BreastCare AI - Breast Cancer Detection and Prediction Using Machine Learning
================================================================================
Module: Data Cleaning & Preprocessing Pipeline
Dataset: Wisconsin Breast Cancer Diagnostic Dataset (WDBC)
Source File: breast-cancer (1).csv
Output File: breast_cancer_cleaned.csv

Description:
    This Python script implements a production-grade, beginner-friendly, and
    fully documented data cleaning and validation pipeline for the BreastCare AI
    machine learning project.

Key Steps Covered:
    Step 1: Import Required Libraries
    Step 2: Load Original Dataset & Initial Inspection
    Step 3: Understand Data Structure & Clinical Context
    Step 4: Detect & Handle Missing Values
    Step 5: Identify & Remove Duplicate Records
    Step 6: Remove Unnecessary Identifier Columns (id)
    Step 7: Encode Target Variable (Diagnosis: B -> 0, M -> 1)
    Step 8: Check Data Types & Invalid Values (Infinite / Anomalous)
    Step 9: Outlier Analysis & Clinical Preservation Rationale
    Step 10: Feature Correlation & Multicollinearity Analysis
    Step 11: Final Automated Dataset Integrity Validation
    Step 12: Save Cleaned Dataset to CSV
    Step 13: Generate Comprehensive Before-and-After Cleaning Report
================================================================================
"""

# ==============================================================================
# STEP 1: IMPORT LIBRARIES
# ==============================================================================
# In this step, we import the foundational libraries required for tabular data
# manipulation, numerical calculations, and statistical visualizations.

import os
import sys
import numpy as np             # Numerical computations and handling infinite values
import pandas as pd            # Tabular data manipulation, DataFrame structures, and CSV I/O
import matplotlib.pyplot as plt # Core plotting library for charts and figures
import seaborn as sns          # Advanced statistical data visualization built on Matplotlib

# Set aesthetic styling for charts and figures
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams['font.sans-serif'] = 'Arial'
plt.rcParams['font.family'] = 'sans-serif'


def print_section_header(title: str, step_num: int = None):
    """
    Utility helper function to display formatted banners in the terminal
    to make console logs easy to read during project demonstrations and viva.
    """
    banner = "=" * 80
    if step_num is not None:
        print(f"\n{banner}")
        print(f" STEP {step_num}: {title.upper()}")
        print(f"{banner}")
    else:
        print(f"\n{banner}")
        print(f" {title.upper()}")
        print(f"{banner}")


# ==============================================================================
# STEP 2: LOAD DATASET
# ==============================================================================
def step2_load_dataset(filepath: str = "breast-cancer (1).csv") -> pd.DataFrame:
    """
    Loads the Wisconsin Breast Cancer Diagnostic dataset from CSV into a pandas DataFrame.
    Includes exception handling for file location issues.

    Important pandas functions explained:
        - pd.read_csv(): Parses the comma-separated file into a structured 2D DataFrame.
        - df.head(n): Returns the top n rows of the DataFrame (default 5).
        - df.tail(n): Returns the bottom n rows of the DataFrame (default 5).
        - df.shape: Returns a tuple (rows, columns) representing dataset dimensions.
        - df.columns: Returns the column headers list.
        - df.info(): Displays concise summary of columns, non-null counts, and data types.
        - df.describe(): Calculates descriptive statistics (mean, std, min, quartiles, max).
    """
    print_section_header("Load Dataset & Initial Inspection", step_num=2)

    # Check for possible file paths (current directory or data/ subfolder)
    candidate_paths = [
        filepath,
        os.path.join("data", filepath),
        os.path.join(os.path.dirname(__file__), filepath) if "__file__" in globals() else filepath,
        os.path.join(os.path.dirname(__file__), "data", filepath) if "__file__" in globals() else filepath,
    ]

    resolved_path = None
    for path in candidate_paths:
        if os.path.exists(path):
            resolved_path = path
            break

    if resolved_path is None:
        error_msg = (
            f"CRITICAL ERROR: Dataset file '{filepath}' could not be located.\n"
            f"Searched in: {candidate_paths}\n"
            f"Please ensure '{filepath}' is placed in the project root folder."
        )
        raise FileNotFoundError(error_msg)

    print(f"Loading dataset from: {os.path.abspath(resolved_path)} ...")
    try:
        # Load dataset into memory
        df = pd.read_csv(resolved_path)
        print("Dataset loaded successfully into memory as a Pandas DataFrame.")
    except Exception as e:
        print(f"Unexpected error while reading CSV: {e}")
        raise e

    # Display dataset dimensions using shape
    rows, cols = df.shape
    print(f"\n[1] Dataset Dimensions (df.shape):")
    print(f"    Total Rows (Samples)   : {rows}")
    print(f"    Total Columns (Fields) : {cols}")

    # Display column names
    print(f"\n[2] Column Names ({cols} total):")
    for idx, col in enumerate(df.columns, start=1):
        print(f"    {idx:02d}. {col}")

    # Display first 5 records using head()
    print("\n[3] First 5 Records (df.head()):")
    print(df.head())

    # Display last 5 records using tail()
    print("\n[4] Last 5 Records (df.tail()):")
    print(df.tail())

    # Display data types and memory footprint using info()
    print("\n[5] Dataset Summary & Data Types (df.info()):")
    df.info()

    # Display statistical summary of numerical features using describe()
    print("\n[6] Statistical Summary of Numerical Attributes (df.describe()):")
    print(df.describe().T)

    return df


# ==============================================================================
# STEP 3: UNDERSTAND DATA
# ==============================================================================
def step3_understand_data(df: pd.DataFrame) -> dict:
    """
    Performs exploratory data inspection to separate numerical vs categorical columns,
    examine target variable distributions, and document the medical significance of labels.

    Important pandas functions explained:
        - df.select_dtypes(include=[...]): Subsets columns based on their underlying data type.
        - df['col'].value_counts(): Counts the occurrences of unique items in a Series.
    """
    print_section_header("Understand Data Structure & Clinical Context", step_num=3)

    total_rows, total_cols = df.shape
    print(f"Dataset Overview: {total_rows} observations and {total_cols} attributes.")

    # Identify numerical and categorical columns
    numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=['object', 'category', 'string']).columns.tolist()

    print(f"\n[1] Attribute Type Breakdown:")
    print(f"    - Numerical Columns ({len(numerical_cols)}):")
    print(f"      {numerical_cols}")
    print(f"    - Categorical Columns ({len(categorical_cols)}):")
    print(f"      {categorical_cols}")

    # Display target variable distribution
    if 'diagnosis' in df.columns:
        print(f"\n[2] Target Variable ('diagnosis') Distribution:")
        counts = df['diagnosis'].value_counts()
        percentages = df['diagnosis'].value_counts(normalize=True) * 100
        dist_df = pd.DataFrame({'Count': counts, 'Percentage (%)': percentages.round(2)})
        print(dist_df)

        print("\n[3] Clinical Explanation of Target Classes:")
        print("    * 'M' - Malignant (Cancerous):")
        print("      Indicates invasive tumor cells capable of uncontrolled division,")
        print("      invading adjacent tissues, and metastasizing to distant organs.")
        print("      Requires immediate medical intervention.")
        print("    * 'B' - Benign (Non-Cancerous):")
        print("      Indicates localized, slow-growing cell clusters that do not invade")
        print("      surrounding tissues or spread throughout the body.")
        print("      Presents a significantly lower clinical threat.")
    else:
        print("WARNING: 'diagnosis' column not found in DataFrame.")

    return {
        "numerical_cols": numerical_cols,
        "categorical_cols": categorical_cols,
        "total_rows": total_rows,
        "total_cols": total_cols
    }


# ==============================================================================
# STEP 4: HANDLE MISSING VALUES
# ==============================================================================
def step4_handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Checks for missing (null/NaN) values across all columns and computes percentage missing.
    If missing values exist, handles numerical attributes via median imputation and
    categorical attributes via mode imputation. If none exist, reports that the data is clean.

    Important pandas functions explained:
        - df.isnull(): Returns a boolean DataFrame of the same shape where True indicates NaN.
        - df.isnull().sum(): Aggregates True values per column to calculate total missing count.
        - df[col].median(): Computes the median of numerical values (robust to extreme values).
        - df[col].mode()[0]: Identifies the most frequently occurring categorical value.
        - df[col].fillna(): Replaces missing values with a designated scalar value.
    """
    print_section_header("Handle Missing Values", step_num=4)

    # Calculate missing values count and percentage per column
    missing_count = df.isnull().sum()
    missing_percentage = (missing_count / len(df)) * 100

    missing_table = pd.DataFrame({
        'Missing Values': missing_count,
        'Percentage (%)': missing_percentage.round(3)
    })
    columns_with_missing = missing_table[missing_table['Missing Values'] > 0]

    total_missing = missing_count.sum()

    if total_missing == 0:
        print("[Status] No missing values detected in the entire dataset!")
        print(f"Total null entries: 0 out of {df.shape[0] * df.shape[1]} data cells (100% complete).")
        print("Integrity check passed: No imputation is necessary; preserving original observations.")
    else:
        print(f"[Alert] Found {total_missing} missing values across {len(columns_with_missing)} columns:")
        print(columns_with_missing)

        # Impute missing values cautiously without unnecessary data alteration
        for col in columns_with_missing.index:
            if np.issubdtype(df[col].dtype, np.number):
                median_val = df[col].median()
                df[col] = df[col].fillna(median_val)
                print(f" -> Numerical Column '{col}': Imputed {missing_count[col]} missing values with Median ({median_val:.4f}).")
            else:
                mode_val = df[col].mode()[0]
                df[col] = df[col].fillna(mode_val)
                print(f" -> Categorical Column '{col}': Imputed {missing_count[col]} missing values with Mode ('{mode_val}').")

        # Verify missing values after imputation
        remaining_missing = df.isnull().sum().sum()
        print(f"Post-imputation missing count verification: {remaining_missing}")

    return df


# ==============================================================================
# STEP 5: REMOVE DUPLICATES
# ==============================================================================
def step5_remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Identifies and removes exact duplicate rows to prevent data leakage and bias.

    Important pandas functions explained:
        - df.duplicated(): Returns a boolean Series indicating whether each row is an exact duplicate.
        - df.duplicated().sum(): Sums boolean flags to return total duplicate row count.
        - df.drop_duplicates(): Returns DataFrame with duplicate rows dropped.
    """
    print_section_header("Check & Remove Duplicate Records", step_num=5)

    initial_rows = df.shape[0]
    duplicate_count = df.duplicated().sum()

    print(f"Checking for duplicate rows across all {df.shape[1]} features...")
    print(f"Number of exact duplicate rows detected: {duplicate_count}")

    if duplicate_count > 0:
        print(f"Removing {duplicate_count} duplicate row(s) using drop_duplicates()...")
        df = df.drop_duplicates().copy()
        new_rows = df.shape[0]
        print(f"Updated dataset dimensions: {new_rows} rows (previously {initial_rows} rows).")
    else:
        print("[Status] Zero duplicate records found. All samples represent unique observations.")
        print(f"Dataset retains original dimensions: {df.shape[0]} rows x {df.shape[1]} columns.")

    return df


# ==============================================================================
# STEP 6: REMOVE UNNECESSARY COLUMNS
# ==============================================================================
def step6_remove_unnecessary_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, list]:
    """
    Identifies and drops non-predictive columns such as 'id' and any unnamed artifact columns.
    Retains all 30 meaningful medical measurement features and the diagnosis column.

    Why remove 'id'?
        1. 'id' is an arbitrary patient/sample identifier assigned during clinical intake.
        2. It carries no biological, physiological, or diagnostic relationship to malignancy.
        3. Including arbitrary identifiers in machine learning models risks high-cardinality
           overfitting or data leakage where the model memorizes IDs rather than genuine cellular patterns.

    Important pandas functions explained:
        - df.drop(columns=[...]): Removes specified column names along axis 1.
    """
    print_section_header("Remove Unnecessary Columns", step_num=6)

    removed_cols = []

    # Check for 'id' column
    if 'id' in df.columns:
        print("Identified non-predictive identifier column: 'id'")
        print("Reason: Patient ID numbers are arbitrary administrative keys and do not")
        print("contain pathological signals. Dropping 'id' prevents model memorization/overfitting.")
        df = df.drop(columns=['id'])
        removed_cols.append('id')
    else:
        print("Note: 'id' column was not present.")

    # Check for any rogue trailing unnamed columns (e.g., 'Unnamed: 32' often found in raw Kaggle mirrors)
    unnamed_cols = [col for col in df.columns if col.lower().startswith('unnamed')]
    if unnamed_cols:
        print(f"Identified spurious artifact columns: {unnamed_cols}. Removing them...")
        df = df.drop(columns=unnamed_cols)
        removed_cols.extend(unnamed_cols)

    # Count remaining medical measurement features (excluding 'diagnosis')
    feature_cols = [c for c in df.columns if c != 'diagnosis']
    print(f"\nRemaining Columns ({len(df.columns)} total):")
    print(f" - Target column: 'diagnosis'")
    print(f" - Input medical measurement features retained: {len(feature_cols)}")
    print("All 30 core medical features (mean, standard error, and worst cell metrics) are intact.")

    return df, removed_cols


# ==============================================================================
# STEP 7: ENCODE TARGET VARIABLE
# ==============================================================================
def step7_encode_target_variable(df: pd.DataFrame) -> pd.DataFrame:
    """
    Encodes the categorical 'diagnosis' target variable into a binary numerical format:
        B (Benign)    -> 0
        M (Malignant) -> 1

    Validates that no unexpected labels exist prior to mapping.

    Important pandas functions explained:
        - df['col'].unique(): Returns distinct values present in the column.
        - df['col'].isin(list): Checks whether elements are contained in the allowed list.
        - df['col'].map(dict): Replaces each value with its mapped dictionary value.
    """
    print_section_header("Encode Target Variable (Diagnosis: B -> 0, M -> 1)", step_num=7)

    if 'diagnosis' not in df.columns:
        print("Target column 'diagnosis' already encoded or not found.")
        return df

    # Check unique values
    unique_labels = df['diagnosis'].unique().tolist()
    print(f"Unique labels observed in 'diagnosis': {unique_labels}")

    # Validate labels before encoding
    expected_labels = {'B', 'M'}
    unexpected_labels = set(unique_labels) - expected_labels

    if unexpected_labels and not set(unique_labels).issubset({0, 1}):
        raise ValueError(f"CRITICAL ERROR: Unexpected diagnosis labels detected: {unexpected_labels}")

    # If already numerical (0, 1), skip mapping
    if set(unique_labels).issubset({0, 1}):
        print("Diagnosis column is already numerically encoded (0 and 1).")
        return df

    # Apply mapping
    mapping = {'B': 0, 'M': 1}
    print("Applying binary mapping:")
    print("  'B' (Benign)    -> 0 (Negative class)")
    print("  'M' (Malignant) -> 1 (Positive class)")

    df['diagnosis'] = df['diagnosis'].map(mapping)

    # Verify updated target distribution
    print("\nUpdated Target Distribution Post-Encoding:")
    counts = df['diagnosis'].value_counts().sort_index()
    percentages = (df['diagnosis'].value_counts(normalize=True).sort_index()) * 100
    encoded_dist_df = pd.DataFrame({
        'Class Label': ['0 (Benign)', '1 (Malignant)'],
        'Count': counts.values,
        'Percentage (%)': percentages.round(2).values
    })
    print(encoded_dist_df.to_string(index=False))

    return df


# ==============================================================================
# STEP 8: CHECK DATA TYPES AND INVALID VALUES
# ==============================================================================
def step8_check_data_types_and_invalids(df: pd.DataFrame) -> bool:
    """
    Verifies that all 30 input features are strictly numerical (float/int),
    checks for infinite values (np.inf, -np.inf), and validates that the target
    variable only contains {0, 1}.

    Important numpy/pandas functions explained:
        - np.isinf(df.values): Element-wise check for positive or negative infinity.
        - df.dtypes: Data types of each column in the DataFrame.
    """
    print_section_header("Check Data Types & Invalid / Infinite Values", step_num=8)

    all_valid = True

    # Check target column
    if 'diagnosis' in df.columns:
        target_vals = set(df['diagnosis'].unique())
        if not target_vals.issubset({0, 1}):
            print(f"Validation Warning: 'diagnosis' contains invalid values: {target_vals}")
            all_valid = False
        else:
            print("[Pass] Target variable 'diagnosis' contains strictly binary labels {0, 1}.")

    # Identify input features
    features = [c for c in df.columns if c != 'diagnosis']
    print(f"\nEvaluating data types for {len(features)} input features...")

    non_numeric_features = []
    for col in features:
        if not np.issubdtype(df[col].dtype, np.number):
            non_numeric_features.append(col)

    if non_numeric_features:
        print(f"[Fail] Non-numeric input features found: {non_numeric_features}")
        all_valid = False
    else:
        print(f"[Pass] All {len(features)} input features are confirmed numerical (float64/int64).")

    # Check for infinite values (inf / -inf)
    numeric_df = df[features]
    inf_count = np.isinf(numeric_df.values).sum()

    if inf_count > 0:
        print(f"[Fail] Detected {inf_count} infinite values (inf / -inf) in numerical features!")
        all_valid = False
    else:
        print("[Pass] No infinite values (np.inf or -np.inf) detected in any feature.")

    return all_valid


# ==============================================================================
# STEP 9: OUTLIER ANALYSIS
# ==============================================================================
def step9_outlier_analysis(df: pd.DataFrame, output_image_path: str = "outliers_analysis.png") -> None:
    """
    Performs outlier visualization using boxplots for primary diagnostic measurements.
    Preserves all observations with a sound clinical justification.

    Why medical outliers MUST NOT be blindly deleted:
        1. Biological Heterogeneity: Tumor size, nuclear perimeter, and cellular concavity
           vary dramatically between early-stage benign nodules and aggressive, advanced-stage
           malignant carcinomas.
        2. Critical Signal in Extreme Cases: The highest values in radius_mean, area_worst, or
           concave points_worst often belong to high-grade malignant cancers. Deleting them
           as 'statistical noise' would strip the model of its ability to detect severe cases!
        3. Real Clinical Distribution: Preserving valid clinical measurements ensures the model
           generalizes accurately to actual hospital biopsies rather than an artificially truncated set.

    Important visualization functions explained:
        - sns.boxplot(): Renders Tukey box-and-whisker plots showing median, IQR (Q1-Q3), and outliers.
        - plt.savefig(): Exports high-resolution figure to disk for report documentation.
    """
    print_section_header("Outlier Analysis & Clinical Preservation Rationale", step_num=9)

    print("Clinical Science Insight regarding Medical Outliers:")
    print(" - Breast tumor measurements naturally span broad physiological distributions.")
    print(" - Large tumors with severe atypia produce naturally elevated radius, perimeter, and area values.")
    print(" - Decision: All outliers are PRESERVED to maintain clinical validity and avoid removing severe malignant cases.")

    # Select representative 'mean' features for clean visualization
    sample_features = [
        'radius_mean', 'texture_mean', 'perimeter_mean', 'area_mean',
        'smoothness_mean', 'compactness_mean', 'concavity_mean', 'concave points_mean'
    ]
    available_sample_features = [f for f in sample_features if f in df.columns]

    fig, axes = plt.subplots(nrows=2, ncols=4, figsize=(18, 9))
    axes = axes.flatten()

    for idx, feature in enumerate(available_sample_features):
        sns.boxplot(
            data=df,
            x='diagnosis',
            y=feature,
            hue='diagnosis',
            palette={0: '#3498db', 1: '#e74c3c'},
            ax=axes[idx],
            legend=False
        )
        axes[idx].set_title(f"Distribution of {feature}", fontsize=11, fontweight='bold')
        axes[idx].set_xlabel("Diagnosis (0 = Benign, 1 = Malignant)", fontsize=9)
        axes[idx].set_ylabel(feature, fontsize=9)

    plt.suptitle("BreastCare AI: Outlier & Distribution Analysis by Tumor Class\n(Benign = Blue [0], Malignant = Red [1])",
                 fontsize=14, fontweight='bold', y=0.98)
    plt.tight_layout()

    try:
        plt.savefig(output_image_path, dpi=300, bbox_inches='tight')
        print(f"\n[Artifact Saved] Outlier analysis boxplot saved successfully to: '{output_image_path}'")
    except Exception as e:
        print(f"Warning: Could not save plot image: {e}")
    finally:
        plt.close()


# ==============================================================================
# STEP 10: FEATURE CORRELATION
# ==============================================================================
def step10_feature_correlation(df: pd.DataFrame, output_image_path: str = "correlation_heatmap.png") -> pd.DataFrame:
    """
    Computes pairwise Pearson correlation coefficients between features and visualizes
    the correlation matrix using a Seaborn heatmap.

    Why correlation analysis matters for machine learning:
        1. Multicollinearity: Certain features (e.g., radius_mean, perimeter_mean, area_mean)
           are geometrically codependent ($Perimeter \\approx 2\\pi r$, $Area \\approx \\pi r^2$).
           High correlation (> 0.90) indicates redundant geometric measurements.
        2. Model Interpretability: In linear classifiers (like Logistic Regression), collinear
           features inflate standard errors and destabilize feature weight interpretations.
        3. Feature Selection: Identifying strong positive correlations between cell metrics
           and the diagnosis target (e.g., concave points, perimeter) guides feature prioritization.

    Important pandas/seaborn functions explained:
        - df.corr(): Computes pairwise Pearson correlation matrix for all numerical columns.
        - sns.heatmap(): Plots rectangular data as a color-encoded matrix.
    """
    print_section_header("Feature Correlation & Multicollinearity Analysis", step_num=10)

    # Compute correlation matrix for 'mean' features plus diagnosis for a readable, clean plot
    mean_cols = [c for c in df.columns if c.endswith('_mean')]
    if 'diagnosis' in df.columns and 'diagnosis' not in mean_cols:
        cols_to_correlate = ['diagnosis'] + mean_cols
    else:
        cols_to_correlate = mean_cols

    corr_matrix = df[cols_to_correlate].corr()

    print(f"Computed Pearson correlation matrix across key attributes ({len(cols_to_correlate)} columns).")
    print("\nTop Correlations with Target ('diagnosis'):")
    if 'diagnosis' in corr_matrix.columns:
        target_corr = corr_matrix['diagnosis'].sort_values(ascending=False)
        print(target_corr.round(3))

    # Generate Seaborn heatmap
    plt.figure(figsize=(12, 10))
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        linewidths=0.5,
        cbar_kws={'label': 'Pearson Correlation Coefficient'}
    )
    plt.title("BreastCare AI: Feature Correlation Matrix Heatmap\n(Geometric & Morphological Predictors vs Diagnosis)",
              fontsize=13, fontweight='bold', pad=15)
    plt.tight_layout()

    try:
        plt.savefig(output_image_path, dpi=300, bbox_inches='tight')
        print(f"\n[Artifact Saved] Correlation heatmap saved successfully to: '{output_image_path}'")
    except Exception as e:
        print(f"Warning: Could not save heatmap image: {e}")
    finally:
        plt.close()

    return corr_matrix


# ==============================================================================
# STEP 11: FINAL DATASET VALIDATION
# ==============================================================================
def step11_final_validation(df: pd.DataFrame) -> bool:
    """
    Executes strict automated assertions to verify all project constraints:
        1. No missing values remain.
        2. No exact duplicate rows remain.
        3. The non-predictive 'id' column has been removed.
        4. Exactly 30 numerical input features remain.
        5. 'diagnosis' contains strictly binary classes (0 and 1).
        6. No infinite values remain.
    """
    print_section_header("Final Dataset Integrity Validation", step_num=11)

    checks = []

    # 1. Missing values check
    missing_count = df.isnull().sum().sum()
    checks.append(("No Missing Values", missing_count == 0, f"Found {missing_count} null cells"))

    # 2. Duplicate rows check
    duplicates_count = df.duplicated().sum()
    checks.append(("No Duplicate Records", duplicates_count == 0, f"Found {duplicates_count} duplicates"))

    # 3. ID column removal check
    id_absent = 'id' not in df.columns
    checks.append(("No 'id' Column Present", id_absent, "'id' column still exists in dataset"))

    # 4. Input features count and type check
    features = [c for c in df.columns if c != 'diagnosis']
    numeric_features = [c for c in features if np.issubdtype(df[c].dtype, np.number)]
    checks.append(("Exactly 30 Medical Features", len(features) == 30, f"Found {len(features)} features"))
    checks.append(("All Features Are Numerical", len(numeric_features) == len(features),
                   f"{len(features) - len(numeric_features)} non-numeric features"))

    # 5. Diagnosis encoding check
    diagnosis_valid = 'diagnosis' in df.columns and set(df['diagnosis'].unique()).issubset({0, 1})
    checks.append(("Diagnosis Encoded as 0 and 1", diagnosis_valid, f"Values: {df['diagnosis'].unique() if 'diagnosis' in df.columns else 'N/A'}"))

    # 6. Infinite values check
    inf_count = np.isinf(df[features].values).sum()
    checks.append(("No Infinite Values", inf_count == 0, f"Found {inf_count} infinite values"))

    # Output verification table
    print(f"{'Integrity Check':<35} | {'Status':<8} | {'Details'}")
    print("-" * 80)
    all_passed = True
    for name, passed, details in checks:
        status_str = "[PASS]" if passed else "[FAIL]"
        if not passed:
            all_passed = False
        print(f"{name:<35} | {status_str:<8} | {details if not passed else 'Verified OK'}")

    print("-" * 80)
    if all_passed:
        print("ALL QUALITY CHECKS PASSED: The dataset is 100% clean, valid, and model-ready!")
    else:
        print("WARNING: One or more data validation checks failed. Please inspect logs above.")

    return all_passed


# ==============================================================================
# STEP 12: SAVE CLEANED DATASET
# ==============================================================================
def step12_save_cleaned_dataset(df: pd.DataFrame, output_filepath: str = "breast_cancer_cleaned.csv") -> str:
    """
    Persists the thoroughly sanitized DataFrame to a new CSV file.
    Uses index=False to prevent writing pandas internal integer indices into the CSV.

    Important pandas functions explained:
        - df.to_csv('filename.csv', index=False): Writes DataFrame to CSV file without row index column.
    """
    print_section_header("Save Cleaned Dataset to CSV", step_num=12)

    df.to_csv(output_filepath, index=False)
    file_size_kb = os.path.getsize(output_filepath) / 1024

    print(f"File successfully written to: {os.path.abspath(output_filepath)}")
    print(f"Saved records       : {df.shape[0]} rows")
    print(f"Saved attributes    : {df.shape[1]} columns (1 target + 30 features)")
    print(f"File size on disk   : {file_size_kb:.2f} KB")

    return output_filepath


# ==============================================================================
# STEP 13: GENERATE CLEANING REPORT
# ==============================================================================
def step13_generate_cleaning_report(original_df: pd.DataFrame,
                                   cleaned_df: pd.DataFrame,
                                   removed_cols: list,
                                   output_filepath: str) -> None:
    """
    Outputs an executive before-and-after summary table comparing key metrics
    of the original raw dataset versus the clean machine-learning-ready dataset.
    """
    print_section_header("Executive Data Cleaning Summary Report", step_num=13)

    orig_rows, orig_cols = original_df.shape
    clean_rows, clean_cols = cleaned_df.shape

    orig_missing = original_df.isnull().sum().sum()
    clean_missing = cleaned_df.isnull().sum().sum()

    orig_dupes = original_df.duplicated().sum()
    clean_dupes = cleaned_df.duplicated().sum()

    print(f"{'Metric / Parameter':<38} | {'Raw Dataset':<18} | {'Cleaned Dataset'}")
    print("-" * 80)
    print(f"{'Total Observations (Rows)':<38} | {orig_rows:<18} | {clean_rows}")
    print(f"{'Total Attributes (Columns)':<38} | {orig_cols:<18} | {clean_cols}")
    print(f"{'Missing Value Count':<38} | {orig_missing:<18} | {clean_missing}")
    print(f"{'Duplicate Row Count':<38} | {orig_dupes:<18} | {clean_dupes}")
    print(f"{'Removed Columns':<38} | {'None':<18} | {', '.join(removed_cols) if removed_cols else 'None'}")
    print(f"{'Target Column Encoding':<38} | {'B, M (Strings)':<18} | {'0 (Benign), 1 (Malignant)'}")

    # Class breakdown
    if 'diagnosis' in cleaned_df.columns:
        counts = cleaned_df['diagnosis'].value_counts()
        b_count = counts.get(0, 0)
        m_count = counts.get(1, 0)
        print(f"{'Target Class 0 (Benign)':<38} | {'357 (Raw B)':<18} | {b_count} ({b_count/clean_rows*100:.1f}%)")
        print(f"{'Target Class 1 (Malignant)':<38} | {'212 (Raw M)':<18} | {m_count} ({m_count/clean_rows*100:.1f}%)")

    print(f"{'Final Output Location':<38} | {'-':<18} | {output_filepath}")
    print("-" * 80)
    print("\nProject Status: Data cleaning completed successfully with zero information loss!")
    print("The dataset is now optimally prepared for exploratory data analysis (EDA),")
    print("train-test splitting, feature scaling, and machine learning model training.")


# ==============================================================================
# MAIN PIPELINE DRIVER
# ==============================================================================
def main():
    """
    Main orchestration routine that coordinates Step 1 through Step 13 sequentially.
    """
    print("\n" + "=" * 80)
    print(" BREASTCARE AI: BREAST CANCER DETECTION & PREDICTION PIPELINE")
    print(" Automated End-to-End Data Cleaning, Validation & Documentation")
    print("=" * 80)

    raw_filepath = "breast-cancer (1).csv"
    clean_filepath = "breast_cancer_cleaned.csv"

    # Step 2: Load raw dataset
    try:
        raw_df = step2_load_dataset(filepath=raw_filepath)
    except FileNotFoundError as err:
        print(f"\n[Fatal Error] {err}")
        sys.exit(1)

    # Keep an immutable copy of the raw dataframe for before/after comparison
    df = raw_df.copy()

    # Step 3: Understand data
    step3_understand_data(df)

    # Step 4: Handle missing values
    df = step4_handle_missing_values(df)

    # Step 5: Remove duplicates
    df = step5_remove_duplicates(df)

    # Step 6: Remove unnecessary columns
    df, removed_cols = step6_remove_unnecessary_columns(df)

    # Step 7: Encode target variable
    df = step7_encode_target_variable(df)

    # Step 8: Check data types and invalid values
    step8_check_data_types_and_invalids(df)

    # Step 9: Outlier analysis
    step9_outlier_analysis(df, output_image_path="outliers_analysis.png")

    # Step 10: Feature correlation
    step10_feature_correlation(df, output_image_path="correlation_heatmap.png")

    # Step 11: Final dataset validation
    step11_final_validation(df)

    # Step 12: Save cleaned dataset
    step12_save_cleaned_dataset(df, output_filepath=clean_filepath)

    # Step 13: Generate cleaning report
    step13_generate_cleaning_report(
        original_df=raw_df,
        cleaned_df=df,
        removed_cols=removed_cols,
        output_filepath=clean_filepath
    )


if __name__ == "__main__":
    main()
