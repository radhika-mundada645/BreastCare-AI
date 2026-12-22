"""
================================================================================
BreastCare AI - Master Orchestrator Pipeline
================================================================================
Executes the complete end-to-end comparative framework:
    Stage 1: Supervised Learning Pipeline (4 Algorithms) -> train_model.py
    Stage 2: Unsupervised Learning Pipeline (2 Algorithms) -> unsupervised_pipeline.py
    Stage 3: Cross-Paradigm Comparison & Visualizations -> compare_and_visualize.py
    Stage 4: Comprehensive Research Report Generator -> generate_report.py
    Stage 5: Final Automated Integrity Verification
================================================================================
"""

import os
import sys
import subprocess
import time


def print_header(title: str):
    banner = "=" * 80
    print(f"\n{banner}")
    print(f" {title.upper()}")
    print(f"{banner}\n")


def run_stage(script_name: str, stage_description: str):
    print_header(f"Executing: {stage_description} ({script_name})")
    start_time = time.time()
    
    python_exe = sys.executable
    cmd = [python_exe, script_name]
    
    result = subprocess.run(cmd, capture_output=False)
    elapsed = time.time() - start_time
    
    if result.returncode != 0:
        print(f"\n[FATAL ERROR] Stage '{script_name}' failed with return code {result.returncode}!")
        sys.exit(result.returncode)
        
    print(f"\n[STAGE COMPLETED] {script_name} finished successfully in {elapsed:.2f} seconds.")


def verify_outputs():
    print_header("Stage 5: Automated Integrity Verification of Generated Artifacts")

    required_files = [
        # Supervised outputs
        "results/models/best_model.pkl",
        "results/model_comparison.csv",
        "results/evaluation_results.json",
        "results/feature_names.json",
        "results/training_report.txt",
        "results/supervised/supervised_model_comparison.csv",
        # Unsupervised outputs
        "results/unsupervised/models/kmeans_model.pkl",
        "results/unsupervised/models/gmm_model.pkl",
        "results/unsupervised/unsupervised_model_comparison.csv",
        "results/unsupervised/unsupervised_evaluation.json",
        "results/unsupervised/cluster_assignments.csv",
        "results/unsupervised/unsupervised_report.txt",
        # Comparison outputs
        "results/comparison/cross_paradigm_comparison.csv",
        "results/comparison/combined_model_comparison.csv",
        "results/comparison/all_six_models_comprehensive_metrics.csv",
        "results/comparison/comparison_summary_report.txt",
        "results/comparison/dashboard.html",
        "dashboard.html",
        # Reports
        "Supervised_vs_Unsupervised_Comparison_Report.md",
        # Visualizations
        "results/visualizations/comp_00_master_comparison_dashboard.png",
        "results/visualizations/comp_01_supervised_accuracy.png",
        "results/visualizations/comp_02_unsupervised_silhouette.png",
        "results/visualizations/comp_03_clustering_ari.png",
        "results/visualizations/comp_04_clustering_nmi.png",
        "results/visualizations/comp_05_pca_actual_diagnosis.png",
        "results/visualizations/comp_05_pca_all_models_grid.png",
        "results/visualizations/comp_06_pca_kmeans_clusters.png",
        "results/visualizations/comp_06_roc_curves_comparison.png",
        "results/visualizations/comp_07_pca_gmm_clusters.png",
        "results/visualizations/comp_07_all_six_confusion_matrices.png",
        "results/visualizations/comp_08_supervised_vs_unsupervised_dashboard.png",
        "results/visualizations/comp_09_cluster_to_diagnosis_alignment.png",
        "results/visualizations/comp_10_unsupervised_confusion_matrices.png",
    ]

    missing = []
    print(f"{'Artifact Path':<65} | {'Status'}")
    print("-" * 80)
    for path in required_files:
        if os.path.exists(path):
            size_kb = os.path.getsize(path) / 1024
            print(f"{path:<65} | [OK] ({size_kb:6.1f} KB)")
        else:
            print(f"{path:<65} | [MISSING]")
            missing.append(path)

    print("-" * 80)
    if missing:
        print(f"\n[WARNING] {len(missing)} artifact(s) were not found!")
        sys.exit(1)
    else:
        print("\n[VERIFICATION PASSED] All 23 core artifacts verified on disk!")


def main():
    print("=" * 80)
    print(" BREASTCARE AI: END-TO-END REPRODUCIBLE RESEARCH EXECUTION")
    print(" 4 Supervised Algorithms (SVM, DT, LR, RF)")
    print(" 2 Unsupervised Algorithms (K-Means, GMM)")
    print("=" * 80)

    # 1. Run Supervised Pipeline
    run_stage("train_model.py", "Stage 1: Supervised Model Training & Cross-Validation")

    # 2. Run Unsupervised Pipeline
    run_stage("unsupervised_pipeline.py", "Stage 2: Unsupervised Clustering & Hungarian Label Alignment")

    # 3. Run Comparison & Visualization Pipeline
    run_stage("compare_and_visualize.py", "Stage 3: Cross-Paradigm Comparison & Publication Figures")

    # 4. Generate Reports
    run_stage("generate_report.py", "Stage 4: Markdown & Text Research Report Generator")

    # 5. Verification
    verify_outputs()

    print("\n" + "=" * 80)
    print(" ALL PIPELINES EXECUTED AND VALIDATED WITH ZERO ERRORS!")
    print("=" * 80)


if __name__ == "__main__":
    main()
