HEXA-DME: Explainable Alignment-Free Classification of Gut Microbial Drug-Metabolizing Enzymes

OVERVIEW

This repository contains the Python implementation of the proposed
HexaDME framework for alignment-free classification of gut microbial
drug-metabolizing enzymes using 6-mer frequency features and XGBoost.

The framework classifies seven sequence classes: 1. Azoreductase (AR) 2.
Beta-glucuronidase (βGD) 3. Nitroreductase A (NR-A) 4. Nitroreductase B
(NR-B) 5. Purine nucleoside phosphorylase (PNP) 6. Tyrosine
decarboxylase (TD) 7. Unknown/background

The implementation includes 6-mer feature extraction, stratified 80:20
partitioning, leakage-safe SMOTE-ENN, 10-fold cross-validation, XGBoost
training, hyperparameter tuning, held-out testing, independent
whole-genome validation, AUROC analysis, global gain importance,
class-specific SHAP importance, and Excel/figure export.

FILES

Classifier_Model2.py Main Python implementation of the final XGBoost
model, validation pipeline, independent evaluation, and
feature-importance analysis.

kmer6_dataset.csv Labelled training dataset with 4096 hexamer features
and a Label column.

kmer6_indtest2.csv Independent whole-genome test dataset. The script
expects a Class column and may contain Organism Name and Function
metadata columns.

xgboost_indtest_and_feature_importance.xlsx Generated workbook
containing model configuration, CV results, held-out results, AUROC
data, and feature-importance tables.

DATASET

The labelled dataset contains 21,926 gene sequences represented by 4^6 =
4,096 possible hexamers.

Original class counts: AR : 7,215 βGD : 829 NR-A : 462 NR-B : 911 PNP :
4,449 TD : 60 Unknown : 8,000

The independent dataset is derived from whole bacterial genomes and
remains completely separate from model development.

IMPORTANT: KEGG/NCBI-derived data may be subject to their respective
terms, licenses, and redistribution policies. Verify applicable terms
before redistributing raw datasets.

METHODOLOGY

1.  6-MER REPRESENTATION Each nucleotide sequence is decomposed into
    overlapping 6-mers with stride 1. Frequencies of the 4^6 possible
    hexamers form the feature vector.

2.  STRATIFIED PARTITIONING The labelled dataset is split before
    resampling: Training/CV : 80% Held-out : 20%

    The held-out partition remains real, original, and untouched.

3.  SMOTE-ENN SMOTE-ENN is applied only to training data. SMOTE
    k_neighbors = 5 ENN n_neighbors = 3

    During 10-fold CV, resampling is independently fitted within each
    training fold and is never applied to the corresponding validation
    fold.

4.  XGBOOST Current final-model parameters: n_estimators = 300 max_depth
    = 4 learning_rate = 0.1

    GridSearchCV search space: n_estimators : [100, 200, 300] max_depth
    : [4, 6, 8] learning_rate : [0.05, 0.1]

    GridSearchCV uses 5-fold CV and macro-F1 scoring.

5.  VALIDATION Stratified 10-fold CV is performed within the 80%
    training partition. The final model is evaluated on the untouched
    20% held-out test partition.

6.  INDEPENDENT VALIDATION An independent whole-genome dataset is
    evaluated without resampling.

7.  EXPLAINABILITY Global importance is obtained using XGBoost gain
    importance. Class-specific importance is obtained using SHAP
    TreeExplainer.

    SHAP uses a stratified sample of up to 3,000 genuine sequences from
    the original training partition. Held-out and synthetic SMOTE-ENN
    samples are not used for SHAP analysis.

REQUIREMENTS

Recommended Python version: Python 3.11

Required packages: numpy pandas matplotlib scikit-learn xgboost shap
imbalanced-learn openpyxl

Install with: pip install numpy pandas matplotlib scikit-learn xgboost
shap imbalanced-learn openpyxl

RUNNING

1.  Place Classifier_Model2.py, kmer6_dataset.csv, and
    kmer6_indtest2.csv in the same directory.

2.  Check DATA_PATH and INDTEST_PATH in the configuration section.

3.  Run from a terminal:

        python Classifier_Model2.py

    The script can also be executed directly from Spyder.

A fixed random seed of 42 is used for reproducibility.

KEY CONFIGURATION

    RANDOM_STATE = 42
    TEST_SIZE = 0.20
    N_FOLDS_CV = 10
    GS_N_FOLDS = 5
    GS_SCORING = 'f1_macro'
    TOP_N = 30
    TOP_N_PLOT = 15
    SHAP_SAMPLE_SIZE = 3000

Set RERUN_GRIDSEARCH = True to repeat hyperparameter optimization. The
current script reuses the selected parameters unless this option is
enabled.

LEAKAGE CONTROL

The implementation explicitly controls data leakage: - The 80:20 split
occurs before SMOTE-ENN. - The held-out test partition is never
resampled. - Independent whole-genome data are never used for training
or tuning. - SMOTE-ENN is independently fitted within each CV training
fold. - Validation folds are never exposed to their fold’s resampler. -
SHAP uses genuine non-resampled training sequences only. - Random seed
42 is used throughout.

OUTPUTS

The generated Excel workbook includes: Model_Config
Global_Feature_Importance ClassSpecific_Feature_Imp
Internal_Class_FoldWise Internal_Class_Summary Internal_AUROC_Summary
Internal_AUROC_Data

The script also generates PNG figures for class distribution, held-out
confusion matrix, AUROC curves, independent-test performance,
organism-level accuracy, global feature importance, and class-specific
SHAP importance.

INTERPRETATION

Global gain importance identifies hexamers that contribute strongly to
loss reduction across the XGBoost ensemble.

Class-specific SHAP importance is summarized using mean absolute SHAP
values. Larger values indicate greater contribution to the corresponding
class prediction.

Feature importance identifies discriminative sequence patterns; it does
not by itself establish experimental biochemical causality.

COMPUTATIONAL ENVIRONMENT

The associated manuscript reports: CPU : Intel Core i5-8400, 6 cores / 6
threads RAM : 16 GB OS : Windows 11 GPU : Not used Python: 3.11

XGBoost uses histogram-based tree construction and multi-threaded CPU
execution.
