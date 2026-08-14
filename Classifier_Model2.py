# =============================================================================
# HexaDME - An explainable framework for Classification of Gut Microbial
# Drug-Metabolizing Enzymes
# =============================================================================

import warnings
import textwrap

import numpy  as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection    import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.preprocessing      import LabelEncoder, label_binarize
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics            import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, roc_curve, auc
)

from xgboost import XGBClassifier
import shap

from imblearn.combine   import SMOTEENN
from imblearn.over_sampling  import SMOTE
from imblearn.under_sampling import EditedNearestNeighbours
from imblearn.pipeline  import Pipeline as ImbPipeline

from openpyxl         import Workbook
from openpyxl.styles  import Font, Alignment, Border, Side
from openpyxl.utils   import get_column_letter
from openpyxl.chart   import ScatterChart, BarChart, Series, Reference
from openpyxl.chart.marker import Marker

warnings.filterwarnings('ignore')

# =============================================================================
# 1. CONFIGURATION
# =============================================================================

DATA_PATH    = "kmer6_dataset.csv"       # full labelled training dataset:
                                         # 4096 k-mer feature columns + "Label"
                                         # (7 classes, including "unknown")
INDTEST_PATH = "kmer6_indtest2.csv"      # independent whole-genome test set —
                                         # UPDATE this filename once that file
                                         # is provided (Part B, run separately)

LABEL_COL_TRAIN   = "Label"
LABEL_COL_INDTEST = "Class"
META_COLS_INDTEST = ["Organism Name", "Function"]   # non-feature columns to set aside

# NOTE: the training file no longer carries a gene/genome "Identifier" column
# (removed along with "Function" in this version), so it's no longer possible
# to check whether the "unknown" class is concentrated in a small number of
# source genomes the way we could before. That check was informative last
# time (the "unknown" rows were concentrated in ~27 genomes) — if genome-level
# grouped CV becomes a priority, the Identifier column would need to be
# re-added upstream.

OUTPUT_XLS = "xgboost_indtest_and_feature_importance.xlsx"

RANDOM_STATE  = 42
TEST_SIZE     = 0.20               # internal held-out test partition (stratified),
                                   # split off BEFORE any SMOTE-ENN resampling
N_FOLDS_CV    = 10
GS_N_FOLDS    = 5
GS_SCORING    = 'f1_macro'
TOP_N         = 30                 # top-N k-mers to report (global & per-class)
TOP_N_PLOT    = 15                 # top-N shown in figures (readability only;
                                   # full TOP_N is always in the Excel tables)
SHAP_SAMPLE_SIZE = 3000            # stratified subsample of training data used
                                   # for SHAP (full-data SHAP on ~14k x 4096
                                   # is unnecessarily slow; increase if you
                                   # have time/compute to spare)

# Reuse the best XGBoost hyperparameters identified by GridSearchCV in the
# earlier RF/XGBoost/LightGBM comparison run. Set RERUN_GRIDSEARCH=True to
# re-tune from scratch on the 80% training partition instead.
RERUN_GRIDSEARCH = False
BEST_PARAMS = {'n_estimators': 300, 'max_depth': 4, 'learning_rate': 0.1}
GRIDSEARCH_PARAM_GRID = {
    'n_estimators'  : [100, 200, 300],
    'max_depth'     : [4, 6, 8],
    'learning_rate' : [0.05, 0.1],
}

# -- SMOTE-ENN (class-imbalance correction on TRAINING data only) -----------
USE_SMOTEENN     = True
SMOTE_K_NEIGHBORS = 5     # SMOTE's synthetic-neighbour count (needs >= this many
                          # real samples in the smallest class; smallest class
                          # here has dozens of samples, so 5 is safe)
ENN_N_NEIGHBORS   = 3     # neighbours ENN checks when deciding to prune a sample


def apply_smoteenn(X, y, label=""):
    """Fit SMOTE-ENN on a TRAINING split only and return the resampled data.
    Never call this on validation/test data."""
    before_counts = pd.Series(y).value_counts().sort_index()
    smote_enn = SMOTEENN(
        random_state=RANDOM_STATE,
        smote=SMOTE(k_neighbors=SMOTE_K_NEIGHBORS, random_state=RANDOM_STATE),
        enn=EditedNearestNeighbours(n_neighbors=ENN_N_NEIGHBORS, n_jobs=-1),
    )
    X_res, y_res = smote_enn.fit_resample(X, y)
    after_counts = pd.Series(y_res).value_counts().sort_index()
    print(f"       SMOTE-ENN {label}: {len(y):,} -> {len(y_res):,} samples "
          f"(class counts before: {before_counts.to_dict()} | "
          f"after: {after_counts.to_dict()})")
    return X_res, y_res

PALETTE = ['#1B6CA8', '#E07B39', '#2CA02C', '#D62728', '#9467BD', '#8C564B',
           '#17BECF', '#BCBD22']

XL_COLORS = {
    'navy': '1B2A4A', 'amber': 'E65100', 'green': '2E7D32',
    'red': 'B71C1C', 'gray': '455A64', 'purple': '4A148C',
}

# =============================================================================
# 2. EXCEL HELPER FUNCTIONS  (consistent style with the comparison script)
# =============================================================================

def _xl_header(ws, row, ncols, hex_color=None, start_col=1):
    # No colour fill — plain bold header with a bottom border for separation.
    font   = Font(bold=True, name='Arial', size=10)
    align  = Alignment(horizontal='center', vertical='center', wrap_text=True)
    border = Border(bottom=Side(style='thin', color='000000'))
    for c in range(start_col, start_col + ncols):
        cell = ws.cell(row=row, column=c)
        cell.font = font; cell.alignment = align; cell.border = border

def _xl_title(ws, row, ncols, text, hex_color=None, start_col=1):
    ws.merge_cells(start_row=row, start_column=start_col,
                    end_row=row, end_column=start_col + ncols - 1)
    cell = ws.cell(row=row, column=start_col, value=text)
    cell.font = Font(bold=True, name='Arial', size=11)
    cell.alignment = Alignment(horizontal='left', vertical='center')
    ws.row_dimensions[row].height = 22

def _xl_write_df(ws, df, start_row, start_col, hdr_color=None, float_cols=None, num_fmt='0.0000'):
    _xl_header(ws, start_row, len(df.columns), start_col=start_col)
    for ci, col in enumerate(df.columns, start=start_col):
        ws.cell(row=start_row, column=ci, value=col)
    cen = Alignment(horizontal='center', vertical='center')
    fnt = Font(name='Arial', size=9)
    for ri, row_ser in enumerate(df.itertuples(index=False), start=start_row + 1):
        for ci, (col, val) in enumerate(zip(df.columns, row_ser), start=start_col):
            cell = ws.cell(row=ri, column=ci, value=val)
            cell.alignment = cen
            cell.font = fnt
            if float_cols and col in float_cols and isinstance(val, (float, np.floating)):
                cell.number_format = num_fmt

def _xl_set_widths(ws, width_map):
    for col_letter, w in width_map.items():
        ws.column_dimensions[col_letter].width = w

def _xl_freeze(ws, row=2, col=1):
    ws.freeze_panes = ws.cell(row=row, column=col)

def _build_roc_data_df(curve_dict):
    """curve_dict: {curve_name: (fpr_array, tpr_array)} -> a single wide
    DataFrame with two columns per curve ('<name>_FPR', '<name>_TPR'),
    padded with blanks (None) so curves of different lengths can share one
    sheet — each curve's X/Y pair is self-contained, ready for an Excel
    scatter chart (blank cells are simply not plotted, so no data loss and
    no distortion of shorter curves)."""
    max_len = max((len(fpr) for fpr, _ in curve_dict.values()), default=0)
    data = {}
    for name, (fpr_arr, tpr_arr) in curve_dict.items():
        fpr_col = [None] * max_len
        tpr_col = [None] * max_len
        for i in range(len(fpr_arr)):
            fpr_col[i] = round(float(fpr_arr[i]), 6)
            tpr_col[i] = round(float(tpr_arr[i]), 6)
        data[f'{name}_FPR'] = fpr_col
        data[f'{name}_TPR'] = tpr_col
    return pd.DataFrame(data)

def _xl_write_roc_sheet(wb, sheet_name, title, curve_dict, hdr_color, colors_by_curve):
    """Writes a wide TPR-vs-FPR data table (one X/Y column pair per curve)
    plus a native Excel scatter-with-lines chart built directly from those
    columns — so the AUROC curves can be re-plotted/edited in Excel itself,
    no external image needed."""
    df_roc = _build_roc_data_df(curve_dict)
    curve_names = list(curve_dict.keys())

    ws = wb.create_sheet(sheet_name)
    _xl_title(ws, 1, len(df_roc.columns), title, hdr_color)

    # Header row
    for ci, col in enumerate(df_roc.columns, start=1):
        ws.cell(row=2, column=ci, value=col)
    _xl_header(ws, 2, len(df_roc.columns))

    # Data rows (None -> blank cell, not 0 — keeps shorter curves clean)
    n_rows = len(df_roc)
    for ri in range(n_rows):
        for ci, col in enumerate(df_roc.columns, start=1):
            val = df_roc.iloc[ri, ci - 1]
            if val is not None:
                cell = ws.cell(row=3 + ri, column=ci, value=val)
                cell.number_format = '0.000000'

    _xl_set_widths(ws, {get_column_letter(i + 1): 14 for i in range(len(df_roc.columns))})
    _xl_freeze(ws, row=3)

    # -- Native Excel scatter chart: one X/Y series per curve ------------------
    chart = ScatterChart()
    chart.title = title
    chart.x_axis.title = 'False Positive Rate'
    chart.y_axis.title = 'True Positive Rate'
    chart.x_axis.scaling.min, chart.x_axis.scaling.max = 0, 1
    chart.y_axis.scaling.min, chart.y_axis.scaling.max = 0, 1
    chart.height, chart.width = 16, 24
    chart.style = 2

    for name in curve_names:
        fpr_col_name = f'{name}_FPR'
        tpr_col_name = f'{name}_TPR'
        col_fpr = df_roc.columns.get_loc(fpr_col_name) + 1
        col_tpr = df_roc.columns.get_loc(tpr_col_name) + 1
        n_pts = int((df_roc[fpr_col_name].notna()).sum())
        if n_pts == 0:
            continue
        xref = Reference(ws, min_col=col_fpr, min_row=3, max_row=2 + n_pts)
        yref = Reference(ws, min_col=col_tpr, min_row=3, max_row=2 + n_pts)
        series = Series(yref, xref, title=name.replace('_', ' '))
        series.marker = Marker(symbol='none')
        series.graphicalProperties.line.width = 20000  # EMUs (~1.6pt)
        series.smooth = False
        color = colors_by_curve.get(name)
        if color:
            series.graphicalProperties.line.solidFill = color
        if name == 'Random_Reference':
            series.graphicalProperties.line.dashStyle = 'dash'
            series.graphicalProperties.line.solidFill = '808080'
        chart.series.append(series)

    anchor_col = get_column_letter(len(df_roc.columns) + 2)
    ws.add_chart(chart, f"{anchor_col}2")
    return ws

# =============================================================================
# 3. LOAD TRAINING DATA
# =============================================================================

print("=" * 70)
print("   XGBOOST FINAL MODEL - INDEPENDENT VALIDATION + FEATURE IMPORTANCE")
print("=" * 70)
print(f"\n[1/8] Loading training dataset: {DATA_PATH}")

df_train_raw = pd.read_csv(DATA_PATH)
feature_cols = [c for c in df_train_raw.columns if c != LABEL_COL_TRAIN]
X_full = df_train_raw[feature_cols].values.astype(np.float32)
y_full_raw = df_train_raw[LABEL_COL_TRAIN].values

le = LabelEncoder()
y_full = le.fit_transform(y_full_raw)
classes = le.classes_
n_cls = len(classes)

print(f"       Samples  : {X_full.shape[0]:,}")
print(f"       Features : {X_full.shape[1]:,}  (6-mer frequencies)")
print(f"       Classes  : {n_cls} -> {list(classes)}")

# =============================================================================
# 3b. INTERNAL 80/20 HELD-OUT SPLIT (stratified, on the ORIGINAL data —
#     BEFORE any SMOTE-ENN resampling, so the held-out 20% is always real,
#     untouched, non-synthetic data)
# =============================================================================

print(f"\n       Splitting: {int((1-TEST_SIZE)*100)}% train / {int(TEST_SIZE*100)}% "
      f"held-out test (stratified, pre-resampling) ...")

X_train, X_test, y_train, y_test = train_test_split(
    X_full, y_full,
    test_size    = TEST_SIZE,
    random_state = RANDOM_STATE,
    stratify     = y_full
)
print(f"       Train (pre-resampling) : {X_train.shape[0]:,} samples")
print(f"       Held-out test          : {X_test.shape[0]:,} samples "
      f"(real data only — never resampled)")

dist_rows = []
for cn, ci in zip(classes, range(n_cls)):
    n_tot = int((y_full == ci).sum())
    n_tr  = int((y_train == ci).sum())
    n_te  = int((y_test  == ci).sum())
    dist_rows.append({'Class': cn, 'Total_Count': n_tot,
                       'Train_Count': n_tr, 'Test_Count': n_te})
    print(f"         {cn:<42s}: total={n_tot:>5,}  train={n_tr:>4,}  test={n_te:>3,}")
df_split_dist = pd.DataFrame(dist_rows)

# -- Class-abundance plot: Train (CV) vs Held-out test, side-by-side ---------
fig, ax = plt.subplots(figsize=(11, 6.5))
x = np.arange(n_cls)
bar_w = 0.38
bars_tr = ax.bar(x - bar_w/2, df_split_dist['Train_Count'], width=bar_w,
                  color='#1B6CA8', label=f'Train / CV partition (N={X_train.shape[0]:,})')
bars_te = ax.bar(x + bar_w/2, df_split_dist['Test_Count'], width=bar_w,
                  color='#E07B39', label=f'Held-out test (N={X_test.shape[0]:,})')
for bars in (bars_tr, bars_te):
    for b in bars:
        h = b.get_height()
        ax.annotate(f'{int(h):,}', xy=(b.get_x() + b.get_width()/2, h),
                    xytext=(0, 3), textcoords='offset points',
                    ha='center', va='bottom', fontsize=8)
ax.set_xticks(x)
ax.set_xticklabels(['\n'.join(textwrap.wrap(c.replace('_', ' '), 16)) for c in classes],
                    fontsize=9, rotation=0)
ax.set_ylabel('Sample Count', fontsize=11)
ax.set_title('Class Abundance — Train (CV) Partition vs Held-Out Test\n'
             '(80/20 stratified split, before SMOTE-ENN)', fontsize=12, pad=10)
ax.legend(loc='upper right', fontsize=9)
ax.spines[['top', 'right']].set_visible(False)
ax.grid(True, axis='y', linestyle='--', alpha=0.4)
plt.tight_layout()
plt.savefig("fig0_class_abundance_train_vs_heldout.png", dpi=200, bbox_inches='tight')
plt.show()
print("       Saved -> fig0_class_abundance_train_vs_heldout.png")

# =============================================================================
# 4. HYPERPARAMETERS 
# =============================================================================

if RERUN_GRIDSEARCH:
    print(f"\n[2/8] Re-running GridSearchCV on the 80% TRAINING partition "
          f"(inner {GS_N_FOLDS}-fold, scoring={GS_SCORING}, "
          f"SMOTE-ENN={'on, resampled per fold' if USE_SMOTEENN else 'off'}) ...")
    if USE_SMOTEENN:
        # imblearn's Pipeline resamples the TRAINING portion of every CV fold
        # only, leaving each fold's validation portion untouched — this is
        # the leakage-safe way to combine resampling with GridSearchCV.
        pipe = ImbPipeline([
            ('smoteenn', SMOTEENN(random_state=RANDOM_STATE,
                                   smote=SMOTE(k_neighbors=SMOTE_K_NEIGHBORS, random_state=RANDOM_STATE),
                                   enn=EditedNearestNeighbours(n_neighbors=ENN_N_NEIGHBORS, n_jobs=-1))),
            ('clf', XGBClassifier(objective='multi:softprob', num_class=n_cls,
                                   eval_metric='mlogloss', random_state=RANDOM_STATE,
                                   n_jobs=-1, tree_method='hist')),
        ])
        param_grid_pipe = {f'clf__{k}': v for k, v in GRIDSEARCH_PARAM_GRID.items()}
        gs = GridSearchCV(
            estimator=pipe, param_grid=param_grid_pipe,
            cv=StratifiedKFold(n_splits=GS_N_FOLDS, shuffle=True, random_state=RANDOM_STATE),
            scoring=GS_SCORING, n_jobs=-1, verbose=1, refit=True
        )
        gs.fit(X_train, y_train)
        best_params = {k.replace('clf__', ''): v for k, v in gs.best_params_.items()}
    else:
        sw_train = compute_sample_weight('balanced', y_train)
        base_est = XGBClassifier(objective='multi:softprob', num_class=n_cls,
                                  eval_metric='mlogloss', random_state=RANDOM_STATE,
                                  n_jobs=-1, tree_method='hist')
        gs = GridSearchCV(
            estimator=base_est, param_grid=GRIDSEARCH_PARAM_GRID,
            cv=StratifiedKFold(n_splits=GS_N_FOLDS, shuffle=True, random_state=RANDOM_STATE),
            scoring=GS_SCORING, n_jobs=-1, verbose=1, refit=True
        )
        gs.fit(X_train, y_train, sample_weight=sw_train)
        best_params = gs.best_params_
    print(f"       Best parameters  : {best_params}")
    print(f"       Best CV macro-F1 : {gs.best_score_:.4f}")
else:
    best_params = BEST_PARAMS
    print(f"\n[2/8] Reusing previously identified best hyperparameters "
          f"(RERUN_GRIDSEARCH=False):")
    print(f"       {best_params}")

# =============================================================================
# 5. INTERNAL 10-FOLD CV
# =============================================================================

print(f"\n[3/8] Internal {N_FOLDS_CV}-fold stratified CV on the 80% TRAINING "
      f"partition (held-out test excluded; documentation only, "
      f"SMOTE-ENN={'on' if USE_SMOTEENN else 'off'}) ...")

skf = StratifiedKFold(n_splits=N_FOLDS_CV, shuffle=True, random_state=RANDOM_STATE)

# ── Containers (mirrors the RF/k-mer5 comparison script) ────────────────────
cv_records         = []                                    # overall metrics per fold
class_fold_records = []                                    # per-class metrics per fold

# OOF probability matrix (indexed by the TRAINING-partition sample order)
# for cross-validated AUROC — validation folds are never resampled, so their
# original indices in X_train/y_train stay valid regardless of SMOTE-ENN.
# The held-out test partition (X_test/y_test) never enters this loop.
y_prob_oof = np.zeros((len(y_train), n_cls), dtype=np.float32)

for fold_idx, (tr_idx, val_idx) in enumerate(skf.split(X_train, y_train), start=1):
    Xtr, Xval = X_train[tr_idx], X_train[val_idx]
    ytr, yval = y_train[tr_idx], y_train[val_idx]
    # SMOTE-ENN fit on the TRAINING fold only — Xval/yval stay untouched so
    # validation performance reflects real, non-synthetic samples.
    if USE_SMOTEENN:
        Xtr, ytr = apply_smoteenn(Xtr, ytr, label=f"(fold {fold_idx})")
        clf = XGBClassifier(**best_params, objective='multi:softprob', num_class=n_cls,
                             eval_metric='mlogloss', random_state=RANDOM_STATE,
                             n_jobs=-1, tree_method='hist')
        clf.fit(Xtr, ytr)
    else:
        sw_tr = compute_sample_weight('balanced', ytr)
        clf = XGBClassifier(**best_params, objective='multi:softprob', num_class=n_cls,
                             eval_metric='mlogloss', random_state=RANDOM_STATE,
                             n_jobs=-1, tree_method='hist')
        clf.fit(Xtr, ytr, sample_weight=sw_tr)

    yval_pred = clf.predict(Xval)
    yval_prob = clf.predict_proba(Xval)
    y_prob_oof[val_idx] = yval_prob

    # ── Overall fold metrics ─────────────────────────────────────────────
    rec = {
        'Fold'              : fold_idx,
        'Accuracy'          : accuracy_score(yval, yval_pred),
        'Macro_Precision'   : precision_score(yval, yval_pred, average='macro',    zero_division=0),
        'Macro_Recall'      : recall_score   (yval, yval_pred, average='macro',    zero_division=0),
        'Macro_F1'          : f1_score       (yval, yval_pred, average='macro',    zero_division=0),
        'Weighted_Precision': precision_score(yval, yval_pred, average='weighted', zero_division=0),
        'Weighted_Recall'   : recall_score   (yval, yval_pred, average='weighted', zero_division=0),
        'Weighted_F1'       : f1_score       (yval, yval_pred, average='weighted', zero_division=0),
    }
    cv_records.append(rec)

    # ── Per-class fold metrics ───────────────────────────────────────────
    prec_per = precision_score(yval, yval_pred, average=None, zero_division=0)
    rec_per  = recall_score   (yval, yval_pred, average=None, zero_division=0)
    f1_per   = f1_score       (yval, yval_pred, average=None, zero_division=0)
    for ci, cname in enumerate(classes):
        class_fold_records.append({
            'Class'    : cname,
            'Fold'     : fold_idx,
            'Precision': float(prec_per[ci]),
            'Recall'   : float(rec_per[ci]),
            'F1'       : float(f1_per[ci]),
        })

    print(f"       Fold {fold_idx:>2d}/{N_FOLDS_CV} | Acc={rec['Accuracy']:.4f}  "
          f"Mac-P={rec['Macro_Precision']:.4f}  Mac-R={rec['Macro_Recall']:.4f}  "
          f"Mac-F1={rec['Macro_F1']:.4f}  Wt-F1={rec['Weighted_F1']:.4f}")

# ── Aggregate: overall (mean / SD / min / max across folds) ─────────────────
df_cv = pd.DataFrame(cv_records)
metric_cols_cv = [c for c in df_cv.columns if c != 'Fold']
df_cv_summary = pd.DataFrame([
    {'Metric': mc, 'Mean': df_cv[mc].mean(), 'SD': df_cv[mc].std(),
     'Min': df_cv[mc].min(), 'Max': df_cv[mc].max()}
    for mc in metric_cols_cv
])
print(f"\n       Internal CV Macro-F1: "
      f"{df_cv_summary.loc[df_cv_summary['Metric']=='Macro_F1','Mean'].iloc[0]:.4f} "
      f"+/- {df_cv_summary.loc[df_cv_summary['Metric']=='Macro_F1','SD'].iloc[0]:.4f}")

# ── Aggregate: per-class (mean ± SD across folds) ────────────────────────────
df_cls_fold = pd.DataFrame(class_fold_records)
cls_summary_rows = []
for cname in classes:
    sub = df_cls_fold[df_cls_fold['Class'] == cname]
    cls_summary_rows.append({
        'Class'         : cname,
        'Precision_Mean': sub['Precision'].mean(), 'Precision_SD': sub['Precision'].std(),
        'Recall_Mean'   : sub['Recall'].mean(),    'Recall_SD'   : sub['Recall'].std(),
        'F1_Mean'       : sub['F1'].mean(),        'F1_SD'       : sub['F1'].std(),
    })
df_cls_summary = pd.DataFrame(cls_summary_rows)

print("\n       Internal CV — per-class F1 (mean ± SD across folds):")
for _, r in df_cls_summary.iterrows():
    print(f"         {r['Class']:<42s}: {r['F1_Mean']:.4f} ± {r['F1_SD']:.3f}")

# ── OOF (out-of-fold) AUROC — cross-validated, one-vs-rest ───────────────────
print(f"\n       Computing internal-CV AUROC from OOF probabilities ...")

y_train_bin = label_binarize(y_train, classes=np.arange(n_cls))
fpr_cv_dict, tpr_cv_dict, auc_cv_dict = {}, {}, {}
for ci, cname in enumerate(classes):
    fpr_c, tpr_c, _ = roc_curve(y_train_bin[:, ci], y_prob_oof[:, ci])
    fpr_cv_dict[cname] = fpr_c
    tpr_cv_dict[cname] = tpr_c
    auc_cv_dict[cname] = auc(fpr_c, tpr_c)

fpr_cv_micro, tpr_cv_micro, _ = roc_curve(y_train_bin.ravel(), y_prob_oof.ravel())
auc_cv_micro = auc(fpr_cv_micro, tpr_cv_micro)

common_fpr_cv = np.linspace(0, 1, 500)
mean_tpr_cv = np.zeros_like(common_fpr_cv)
for cname in classes:
    mean_tpr_cv += np.interp(common_fpr_cv, fpr_cv_dict[cname], tpr_cv_dict[cname])
mean_tpr_cv /= n_cls
auc_cv_macro = auc(common_fpr_cv, mean_tpr_cv)

for cname in classes:
    print(f"         {cname:<42s}: AUC = {auc_cv_dict[cname]:.4f}")
print(f"         {'Micro-Average':<42s}: AUC = {auc_cv_micro:.4f}")
print(f"         {'Macro-Average':<42s}: AUC = {auc_cv_macro:.4f}")

df_cv_auroc_summary = pd.DataFrame(
    [{'Curve': cname, 'AUC': auc_cv_dict[cname], 'Type': 'Per-Class (OvR)'} for cname in classes] +
    [{'Curve': 'Micro-Average', 'AUC': auc_cv_micro, 'Type': 'Average'},
     {'Curve': 'Macro-Average', 'AUC': auc_cv_macro, 'Type': 'Average'}]
)

# ── AUROC figure (internal, OOF) ─────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 7.5))
for ci, cname in enumerate(classes):
    ax.plot(fpr_cv_dict[cname], tpr_cv_dict[cname], color=PALETTE[ci % len(PALETTE)],
            lw=2.0, label=f"{cname.replace('_', ' ')}  (AUC = {auc_cv_dict[cname]:.3f})")
ax.plot(fpr_cv_micro, tpr_cv_micro, color='navy', lw=2.2, linestyle='-.',
        label=f"Micro-average  (AUC = {auc_cv_micro:.3f})")
ax.plot(common_fpr_cv, mean_tpr_cv, color='black', lw=2.2, linestyle='--',
        label=f"Macro-average  (AUC = {auc_cv_macro:.3f})")
ax.plot([0, 1], [0, 1], color='gray', lw=1.0, linestyle=':', label='Random classifier')
ax.set_xlim([-0.01, 1.01]); ax.set_ylim([-0.01, 1.02])
ax.set_xlabel('False Positive Rate', fontsize=12)
ax.set_ylabel('True Positive Rate', fontsize=12)
ax.set_title(f'Internal {N_FOLDS_CV}-Fold CV AUROC Curves — XGBoost\n'
             f'(OOF probabilities, OvR)', fontsize=13, pad=10)
ax.legend(loc='lower right', fontsize=8.5, framealpha=0.85)
ax.spines[['top', 'right']].set_visible(False)
ax.grid(True, linestyle='--', alpha=0.4)
plt.tight_layout()
plt.savefig("fig5_internal_cv_auroc.png", dpi=200, bbox_inches='tight')
plt.show()
print("       Saved -> fig5_internal_cv_auroc.png")

# =============================================================================
# 6. FINAL MODEL — TRAINED ON THE 80% TRAINING PARTITION
# =============================================================================

print(f"\n[4/8] Training final XGBoost model on the 80% TRAINING partition "
      f"(N={X_train.shape[0]:,}, SMOTE-ENN={'on' if USE_SMOTEENN else 'off'}) ...")

final_clf = XGBClassifier(**best_params, objective='multi:softprob', num_class=n_cls,
                           eval_metric='mlogloss', random_state=RANDOM_STATE,
                           n_jobs=-1, tree_method='hist')
if USE_SMOTEENN:
    X_train_res, y_train_res = apply_smoteenn(X_train, y_train, label="(training partition)")
    final_clf.fit(X_train_res, y_train_res)
else:
    sw_train_full = compute_sample_weight('balanced', y_train)
    final_clf.fit(X_train, y_train, sample_weight=sw_train_full)
print("       Final model trained.")

# =============================================================================
# 6b. HELD-OUT TEST EVALUATION (real, untouched 20%)
# =============================================================================

print(f"\n[5/8] Evaluating final model on the held-out test partition "
      f"(N={X_test.shape[0]:,}, real data only) ...")

y_heldout_pred = final_clf.predict(X_test)
y_heldout_prob = final_clf.predict_proba(X_test)

heldout_acc = accuracy_score(y_test, y_heldout_pred)
heldout_report = classification_report(y_test, y_heldout_pred, labels=np.arange(n_cls),
                                        target_names=classes, output_dict=True, zero_division=0)
print(f"       Held-out Test Accuracy : {heldout_acc:.4f}")
print(f"       Held-out Test Macro-F1 : {heldout_report['macro avg']['f1-score']:.4f}")

# -- Per-class AUROC (flag small-support classes) + curves for plotting ------
y_heldout_bin = label_binarize(y_test, classes=np.arange(n_cls))
fpr_heldout_dict, tpr_heldout_dict, heldout_auc_dict = {}, {}, {}
valid_classes_heldout = []
for ci, cname in enumerate(classes):
    n_pos = y_heldout_bin[:, ci].sum()
    if n_pos < 2 or n_pos > len(y_test) - 2:
        heldout_auc_dict[cname] = np.nan
        fpr_heldout_dict[cname] = np.array([])
        tpr_heldout_dict[cname] = np.array([])
        continue
    fpr_h, tpr_h, _ = roc_curve(y_heldout_bin[:, ci], y_heldout_prob[:, ci])
    fpr_heldout_dict[cname] = fpr_h
    tpr_heldout_dict[cname] = tpr_h
    heldout_auc_dict[cname] = auc(fpr_h, tpr_h)
    valid_classes_heldout.append(cname)

# Micro-average is always well-defined (pools all one-vs-rest labels/scores).
fpr_heldout_micro, tpr_heldout_micro, _ = roc_curve(y_heldout_bin.ravel(), y_heldout_prob.ravel())
auc_heldout_micro = auc(fpr_heldout_micro, tpr_heldout_micro)

# Macro-average — only over classes with a valid (non-degenerate) ROC curve.
if valid_classes_heldout:
    common_fpr_heldout = np.linspace(0, 1, 500)
    mean_tpr_heldout = np.zeros_like(common_fpr_heldout)
    for cname in valid_classes_heldout:
        mean_tpr_heldout += np.interp(common_fpr_heldout, fpr_heldout_dict[cname], tpr_heldout_dict[cname])
    mean_tpr_heldout /= len(valid_classes_heldout)
    auc_heldout_macro = auc(common_fpr_heldout, mean_tpr_heldout)
else:
    common_fpr_heldout, mean_tpr_heldout, auc_heldout_macro = np.array([]), np.array([]), np.nan

print(f"       Held-out Test AUROC — Micro-Average : {auc_heldout_micro:.4f}")
print(f"       Held-out Test AUROC — Macro-Average : "
      f"{auc_heldout_macro:.4f}" if valid_classes_heldout else "N/A (no class had a valid ROC curve)")

df_heldout_auroc_summary = pd.DataFrame(
    [{'Curve': cname, 'AUC': heldout_auc_dict[cname], 'Type': 'Per-Class (OvR)'} for cname in classes] +
    [{'Curve': 'Micro-Average', 'AUC': auc_heldout_micro, 'Type': 'Average'},
     {'Curve': 'Macro-Average', 'AUC': auc_heldout_macro, 'Type': 'Average'}]
)

# -- Confusion matrix -----------------------------------------------------------
cm_heldout = confusion_matrix(y_test, y_heldout_pred, labels=np.arange(n_cls))
df_cm_heldout = pd.DataFrame(cm_heldout, index=[f"True_{c}" for c in classes],
                              columns=[f"Pred_{c}" for c in classes])

fig, ax = plt.subplots(figsize=(9, 7.5))
im = ax.imshow(cm_heldout, cmap='Greens')
ax.set_xticks(range(n_cls)); ax.set_yticks(range(n_cls))
ax.set_xticklabels(['\n'.join(textwrap.wrap(c.replace('_', ' '), 14)) for c in classes],
                    fontsize=8, rotation=45, ha='right')
ax.set_yticklabels(['\n'.join(textwrap.wrap(c.replace('_', ' '), 14)) for c in classes], fontsize=8)
for i in range(n_cls):
    for j in range(n_cls):
        val = cm_heldout[i, j]
        ax.text(j, i, str(val), ha='center', va='center', fontsize=10,
                color='white' if val > cm_heldout.max() / 2 else 'black', fontweight='bold')
ax.set_xlabel('Predicted Class', fontsize=11)
ax.set_ylabel('True Class', fontsize=11)
ax.set_title(f'Held-Out Test Set — Confusion Matrix\n'
             f'XGBoost, N={X_test.shape[0]} (real, untouched 20% split)', fontsize=12, pad=10)
plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label='Count')
plt.tight_layout()
plt.savefig("fig0_heldout_test_confusion_matrix.png", dpi=200, bbox_inches='tight')
plt.show()
print("       Saved -> fig0_heldout_test_confusion_matrix.png")

# -- Per-class + overall results tables ----------------------------------------
per_class_heldout_rows = []
for cname in classes:
    r = heldout_report[cname]
    per_class_heldout_rows.append({
        'Class': cname, 'Support': int(r['support']),
        'Precision': round(r['precision'], 4), 'Recall': round(r['recall'], 4),
        'F1_Score': round(r['f1-score'], 4),
        'AUC': round(heldout_auc_dict[cname], 4) if not np.isnan(heldout_auc_dict[cname]) else 'N/A (support<2)',
    })
df_heldout_class = pd.DataFrame(per_class_heldout_rows)

df_heldout_overall = pd.DataFrame([
    {'Metric': 'Overall Accuracy', 'Value': round(heldout_acc, 4)},
    {'Metric': 'Macro Precision', 'Value': round(heldout_report['macro avg']['precision'], 4)},
    {'Metric': 'Macro Recall', 'Value': round(heldout_report['macro avg']['recall'], 4)},
    {'Metric': 'Macro F1', 'Value': round(heldout_report['macro avg']['f1-score'], 4)},
    {'Metric': 'Weighted Precision', 'Value': round(heldout_report['weighted avg']['precision'], 4)},
    {'Metric': 'Weighted Recall', 'Value': round(heldout_report['weighted avg']['recall'], 4)},
    {'Metric': 'Weighted F1', 'Value': round(heldout_report['weighted avg']['f1-score'], 4)},
    {'Metric': 'Total Held-Out Samples', 'Value': int(X_test.shape[0])},
])

# =============================================================================
# 7. INDEPENDENT WHOLE-GENOME TEST SET
# =============================================================================

print(f"\n[6/8] Loading and evaluating on independent test set: {INDTEST_PATH}")

df_ind_raw = pd.read_csv(INDTEST_PATH)

meta_present = [c for c in META_COLS_INDTEST if c in df_ind_raw.columns]
non_feature_cols = meta_present + [LABEL_COL_INDTEST]
ind_feature_cols_present = [c for c in df_ind_raw.columns if c not in non_feature_cols]

# --- Align independent-test k-mer columns to the TRAINING feature order,
#     by NAME (robust to any re-ordering). Report mismatches explicitly. ---
missing_in_indtest = sorted(set(feature_cols) - set(ind_feature_cols_present))
extra_in_indtest   = sorted(set(ind_feature_cols_present) - set(feature_cols))

if missing_in_indtest:
    print(f"       WARNING: {len(missing_in_indtest)} training k-mers absent "
          f"from independent test file -> filled with 0.")
if extra_in_indtest:
    print(f"       NOTE: {len(extra_in_indtest)} columns in the independent "
          f"test file are not training features -> ignored: "
          f"{extra_in_indtest[:10]}{'...' if len(extra_in_indtest) > 10 else ''}")

X_ind = df_ind_raw.reindex(columns=feature_cols, fill_value=0).values.astype(np.float32)

y_ind_raw = df_ind_raw[LABEL_COL_INDTEST].values
unseen_labels = sorted(set(y_ind_raw) - set(classes))
if unseen_labels:
    raise ValueError(f"Independent test set contains classes not seen in "
                      f"training and therefore cannot be scored: {unseen_labels}")
y_ind = le.transform(y_ind_raw)

organisms = df_ind_raw['Organism Name'].values if 'Organism Name' in df_ind_raw.columns else None

print(f"       Independent test samples : {X_ind.shape[0]}")
print(f"       Unique organisms         : "
      f"{df_ind_raw['Organism Name'].nunique() if organisms is not None else 'N/A'}")
class_support = pd.Series(y_ind_raw).value_counts().reindex(classes).fillna(0).astype(int)
for cname, cnt in class_support.items():
    flag = "  <-- small support, interpret metrics cautiously" if cnt < 10 else ""
    print(f"         {cname:<42s}: {cnt:>3d}{flag}")

# -- Class-abundance plot: independent test set --------------------------------
fig, ax = plt.subplots(figsize=(11, 6.5))
x = np.arange(n_cls)
bars = ax.bar(x, class_support.values, width=0.55, color='#9467BD')
for b in bars:
    h = b.get_height()
    ax.annotate(f'{int(h):,}', xy=(b.get_x() + b.get_width()/2, h),
                xytext=(0, 3), textcoords='offset points',
                ha='center', va='bottom', fontsize=8)
ax.set_xticks(x)
ax.set_xticklabels(['\n'.join(textwrap.wrap(c.replace('_', ' '), 16)) for c in classes],
                    fontsize=9, rotation=0)
ax.set_ylabel('Sample Count', fontsize=11)
ax.set_title(f'Class Abundance — Independent Test Set (N={X_ind.shape[0]:,})', fontsize=12, pad=10)
ax.spines[['top', 'right']].set_visible(False)
ax.grid(True, axis='y', linestyle='--', alpha=0.4)
plt.tight_layout()
plt.savefig("fig0b_class_abundance_indtest.png", dpi=200, bbox_inches='tight')
plt.show()
print("       Saved -> fig0b_class_abundance_indtest.png")

# -- Predict ------------------------------------------------------------------
y_ind_pred = final_clf.predict(X_ind)
y_ind_prob = final_clf.predict_proba(X_ind)

ind_acc = accuracy_score(y_ind, y_ind_pred)
ind_report = classification_report(y_ind, y_ind_pred, labels=np.arange(n_cls),
                                    target_names=classes, output_dict=True, zero_division=0)
print(f"\n       Independent Test Accuracy : {ind_acc:.4f}")
print(f"       Independent Test Macro-F1 : {ind_report['macro avg']['f1-score']:.4f}")

# -- Per-class AUROC (flag small-support classes) + curves for plotting ------
y_ind_bin = label_binarize(y_ind, classes=np.arange(n_cls))
fpr_ind_dict, tpr_ind_dict, ind_auc_dict = {}, {}, {}
valid_classes_ind = []
for ci, cname in enumerate(classes):
    n_pos = y_ind_bin[:, ci].sum()
    if n_pos < 2 or n_pos > len(y_ind) - 2:
        ind_auc_dict[cname] = np.nan   # AUROC undefined/unstable with <2 positives
        fpr_ind_dict[cname] = np.array([])
        tpr_ind_dict[cname] = np.array([])
        continue
    fpr_c, tpr_c, _ = roc_curve(y_ind_bin[:, ci], y_ind_prob[:, ci])
    fpr_ind_dict[cname] = fpr_c
    tpr_ind_dict[cname] = tpr_c
    ind_auc_dict[cname] = auc(fpr_c, tpr_c)
    valid_classes_ind.append(cname)

# Micro-average is always well-defined (pools all one-vs-rest labels/scores).
fpr_ind_micro, tpr_ind_micro, _ = roc_curve(y_ind_bin.ravel(), y_ind_prob.ravel())
auc_ind_micro = auc(fpr_ind_micro, tpr_ind_micro)

# Macro-average — only over classes with a valid (non-degenerate) ROC curve.
if valid_classes_ind:
    common_fpr_ind = np.linspace(0, 1, 500)
    mean_tpr_ind = np.zeros_like(common_fpr_ind)
    for cname in valid_classes_ind:
        mean_tpr_ind += np.interp(common_fpr_ind, fpr_ind_dict[cname], tpr_ind_dict[cname])
    mean_tpr_ind /= len(valid_classes_ind)
    auc_ind_macro = auc(common_fpr_ind, mean_tpr_ind)
else:
    common_fpr_ind, mean_tpr_ind, auc_ind_macro = np.array([]), np.array([]), np.nan

print(f"       Independent Test AUROC — Micro-Average : {auc_ind_micro:.4f}")
print(f"       Independent Test AUROC — Macro-Average : "
      f"{auc_ind_macro:.4f}" if valid_classes_ind else "N/A (no class had a valid ROC curve)")

df_ind_auroc_summary = pd.DataFrame(
    [{'Curve': cname, 'AUC': ind_auc_dict[cname], 'Type': 'Per-Class (OvR)'} for cname in classes] +
    [{'Curve': 'Micro-Average', 'AUC': auc_ind_micro, 'Type': 'Average'},
     {'Curve': 'Macro-Average', 'AUC': auc_ind_macro, 'Type': 'Average'}]
)

# -- Confusion matrix -----------------------------------------------------------
cm = confusion_matrix(y_ind, y_ind_pred, labels=np.arange(n_cls))
df_cm = pd.DataFrame(cm, index=[f"True_{c}" for c in classes],
                      columns=[f"Pred_{c}" for c in classes])

fig, ax = plt.subplots(figsize=(9, 7.5))
im = ax.imshow(cm, cmap='Blues')
ax.set_xticks(range(n_cls)); ax.set_yticks(range(n_cls))
ax.set_xticklabels(['\n'.join(textwrap.wrap(c.replace('_', ' '), 14)) for c in classes],
                    fontsize=8, rotation=45, ha='right')
ax.set_yticklabels(['\n'.join(textwrap.wrap(c.replace('_', ' '), 14)) for c in classes], fontsize=8)
for i in range(n_cls):
    for j in range(n_cls):
        val = cm[i, j]
        ax.text(j, i, str(val), ha='center', va='center', fontsize=10,
                 color='white' if val > cm.max() / 2 else 'black', fontweight='bold')
ax.set_xlabel('Predicted Class', fontsize=11)
ax.set_ylabel('True Class', fontsize=11)
ax.set_title(f'Independent Whole-Genome Test Set — Confusion Matrix\n'
             f'XGBoost, N={X_ind.shape[0]} genes across '
             f'{df_ind_raw["Organism Name"].nunique() if organisms is not None else "?"} organisms',
             fontsize=12, pad=10)
plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label='Count')
plt.tight_layout()
plt.savefig("fig1_indtest_confusion_matrix.png", dpi=200, bbox_inches='tight')
plt.show()
print("       Saved -> fig1_indtest_confusion_matrix.png")

# -- Per-class metrics table ----------------------------------------------------
per_class_rows = []
for cname in classes:
    r = ind_report[cname]
    per_class_rows.append({
        'Class': cname, 'Support': int(r['support']),
        'Precision': round(r['precision'], 4), 'Recall': round(r['recall'], 4),
        'F1_Score': round(r['f1-score'], 4),
        'AUC': round(ind_auc_dict[cname], 4) if not np.isnan(ind_auc_dict[cname]) else 'N/A (support<2)',
        'Note': 'Small support — interpret cautiously' if class_support[cname] < 10 else '-',
    })
df_ind_class = pd.DataFrame(per_class_rows)

df_ind_overall = pd.DataFrame([
    {'Metric': 'Overall Accuracy', 'Value': round(ind_acc, 4)},
    {'Metric': 'Macro Precision', 'Value': round(ind_report['macro avg']['precision'], 4)},
    {'Metric': 'Macro Recall', 'Value': round(ind_report['macro avg']['recall'], 4)},
    {'Metric': 'Macro F1', 'Value': round(ind_report['macro avg']['f1-score'], 4)},
    {'Metric': 'Weighted Precision', 'Value': round(ind_report['weighted avg']['precision'], 4)},
    {'Metric': 'Weighted Recall', 'Value': round(ind_report['weighted avg']['recall'], 4)},
    {'Metric': 'Weighted F1', 'Value': round(ind_report['weighted avg']['f1-score'], 4)},
    {'Metric': 'Total Independent Samples', 'Value': int(X_ind.shape[0])},
    {'Metric': 'Unique Organisms', 'Value': int(df_ind_raw['Organism Name'].nunique()) if organisms is not None else 'N/A'},
])

# -- Per-organism breakdown ------------------------------------------------------
if organisms is not None:
    df_org = pd.DataFrame({
        'Organism': organisms, 'True_Class': y_ind_raw,
        'Pred_Class': le.inverse_transform(y_ind_pred),
        'Correct': (y_ind == y_ind_pred).astype(int),
    })
    org_summary = (df_org.groupby('Organism')
                   .agg(N_Samples=('Correct', 'size'), N_Correct=('Correct', 'sum'))
                   .reset_index())
    org_summary['Accuracy'] = (org_summary['N_Correct'] / org_summary['N_Samples']).round(4)
    org_summary = org_summary.sort_values('Accuracy').reset_index(drop=True)
else:
    org_summary = pd.DataFrame()

# -- Sample-wise actual vs predicted (every independent-test sample) --------
samplewise_rows = []
for i in range(X_ind.shape[0]):
    row = {
        'Sample_Index': i + 1,
        'Organism': organisms[i] if organisms is not None else 'N/A',
        'True_Class': y_ind_raw[i],
        'Predicted_Class': le.inverse_transform([y_ind_pred[i]])[0],
        'Correct': 'Yes' if y_ind[i] == y_ind_pred[i] else 'No',
    }
    for ci, cname in enumerate(classes):
        row[f'Prob_{cname}'] = round(float(y_ind_prob[i, ci]), 4)
    samplewise_rows.append(row)
df_ind_samplewise = pd.DataFrame(samplewise_rows)
n_correct = (df_ind_samplewise['Correct'] == 'Yes').sum()
print(f"       Sample-wise predictions: {n_correct}/{len(df_ind_samplewise)} correct")
print(f"       Predicted class distribution on independent test:")
for cname, cnt in df_ind_samplewise['Predicted_Class'].value_counts().reindex(classes).fillna(0).astype(int).items():
    print(f"         {cname:<42s}: {cnt:>3d}")

# -- Figure: per-organism accuracy --------------------------------------------
if not org_summary.empty:
    fig, ax = plt.subplots(figsize=(10, max(5, 0.32 * len(org_summary))))
    colors = ['#D62728' if a < 1.0 else '#2CA02C' for a in org_summary['Accuracy']]
    ax.barh(org_summary['Organism'], org_summary['Accuracy'], color=colors,
            edgecolor='black', linewidth=0.5)
    for i, (acc, n) in enumerate(zip(org_summary['Accuracy'], org_summary['N_Samples'])):
        ax.text(acc + 0.01, i, f"{acc:.2f} (n={n})", va='center', fontsize=8)
    ax.set_xlim(0, 1.15)
    ax.set_xlabel('Per-Organism Accuracy', fontsize=11)
    ax.set_title('Independent Test — Accuracy by Organism', fontsize=13, pad=10)
    ax.spines[['top', 'right']].set_visible(False)
    plt.tight_layout()
    plt.savefig("fig4_per_organism_accuracy.png", dpi=200, bbox_inches='tight')
    plt.show()
    print("       Saved -> fig4_per_organism_accuracy.png")

# =============================================================================
# 8. FEATURE IMPORTANCE — GLOBAL (XGBoost gain importance)
# =============================================================================

print(f"\n[7/8] Computing global feature importance (top {TOP_N} k-mers, gain) ...")

gain_importance = final_clf.get_booster().get_score(importance_type='gain')
# get_score keys are like 'f123' -> map back to feature names
fmap_importance = {feature_cols[int(k[1:])]: v for k, v in gain_importance.items()}
df_global_imp = (pd.Series(fmap_importance, name='Gain_Importance')
                  .sort_values(ascending=False)
                  .head(TOP_N)
                  .reset_index()
                  .rename(columns={'index': 'Kmer'}))
df_global_imp.insert(0, 'Rank', range(1, len(df_global_imp) + 1))
df_global_imp['Gain_Importance'] = df_global_imp['Gain_Importance'].round(4)

fig, ax = plt.subplots(figsize=(9, 7.5))
top_plot = df_global_imp.head(TOP_N_PLOT).iloc[::-1]
ax.barh(top_plot['Kmer'], top_plot['Gain_Importance'], color=PALETTE[0],
        edgecolor='black', linewidth=0.5)
ax.set_xlabel('Gain Importance', fontsize=11)
ax.set_title(f'Global Top-{TOP_N_PLOT} 6-mers by XGBoost Gain Importance\n'
             f'(full top-{TOP_N} listed in the Excel workbook)', fontsize=13, pad=10)
ax.spines[['top', 'right']].set_visible(False)
plt.tight_layout()
plt.savefig("fig2_global_feature_importance.png", dpi=200, bbox_inches='tight')
plt.show()
print(f"       Saved -> fig2_global_feature_importance.png")

# =============================================================================
# 9. FEATURE IMPORTANCE — CLASS-SPECIFIC (SHAP)
# =============================================================================

print(f"\n[8/8] Computing class-specific feature importance via SHAP "
      f"(stratified subsample of the ORIGINAL 80% TRAINING partition, "
      f"n<={SHAP_SAMPLE_SIZE}) ...")

if X_train.shape[0] > SHAP_SAMPLE_SIZE:
    X_shap, _, y_shap, _ = train_test_split(
        X_train, y_train, train_size=SHAP_SAMPLE_SIZE,
        stratify=y_train, random_state=RANDOM_STATE
    )
else:
    X_shap, y_shap = X_train, y_train
print(f"       SHAP sample size: {X_shap.shape[0]:,}")

explainer   = shap.TreeExplainer(final_clf)
shap_values = explainer.shap_values(X_shap)   # shape (n, n_features, n_classes) or list[n_classes]

if isinstance(shap_values, list):
    shap_by_class = shap_values                       # list of (n, n_features)
else:
    shap_by_class = [shap_values[:, :, ci] for ci in range(n_cls)]

class_imp_frames = []
for ci, cname in enumerate(classes):
    mean_abs_shap = np.abs(shap_by_class[ci]).mean(axis=0)
    df_ci = (pd.Series(mean_abs_shap, index=feature_cols, name='Mean_Abs_SHAP')
              .sort_values(ascending=False)
              .head(TOP_N)
              .reset_index()
              .rename(columns={'index': 'Kmer'}))
    df_ci.insert(0, 'Rank', range(1, len(df_ci) + 1))
    df_ci.insert(0, 'Class', cname)
    df_ci['Mean_Abs_SHAP'] = df_ci['Mean_Abs_SHAP'].round(5)
    class_imp_frames.append(df_ci)
    print(f"       {cname:<42s}: top k-mer = {df_ci.iloc[0]['Kmer']} "
          f"(mean|SHAP|={df_ci.iloc[0]['Mean_Abs_SHAP']:.5f})")

df_class_imp = pd.concat(class_imp_frames, ignore_index=True)

# -- Combined figure: top-N_PLOT per class, 2x3 grid --------------------------
fig, axes = plt.subplots(2, 3, figsize=(17, 10))
for ci, (cname, ax) in enumerate(zip(classes, axes.flatten())):
    sub = df_class_imp[df_class_imp['Class'] == cname].head(TOP_N_PLOT).iloc[::-1]
    ax.barh(sub['Kmer'], sub['Mean_Abs_SHAP'], color=PALETTE[ci % len(PALETTE)],
            edgecolor='black', linewidth=0.4)
    ax.set_title(cname.replace('_', ' '), fontsize=10)
    ax.tick_params(labelsize=7)
    ax.set_xlabel('Mean |SHAP|', fontsize=8)
fig.suptitle(f'Class-Specific Top-{TOP_N_PLOT} 6-mers (SHAP) — '
             f'full top-{TOP_N} listed in the Excel workbook', fontsize=13, y=1.01)
plt.tight_layout()
plt.savefig("fig3_class_specific_feature_importance.png", dpi=200, bbox_inches='tight')
plt.show()
print("       Saved -> fig3_class_specific_feature_importance.png")

# =============================================================================
# 10. EXCEL EXPORT
# =============================================================================

print(f"\n[+] Exporting all results to Excel: {OUTPUT_XLS} ...")

wb = Workbook()
wb.remove(wb.active)

# -- Data split summary (original -> train / held-out test, pre-resampling) --
ws = wb.create_sheet("Data_Split_Summary")
_xl_title(ws, 1, len(df_split_dist.columns),
          f"Dataset Split — {int((1-TEST_SIZE)*100)}% Train / {int(TEST_SIZE*100)}% Held-Out Test "
          f"(stratified, applied BEFORE SMOTE-ENN)", XL_COLORS['navy'])
_xl_write_df(ws, df_split_dist, 2, 1, XL_COLORS['navy'])
_xl_set_widths(ws, {'A': 40, 'B': 14, 'C': 14, 'D': 14})
_xl_freeze(ws, row=3)

# -- Native Excel bar chart: class abundance, Train (CV) vs Held-out test ----
bar_chart = BarChart()
bar_chart.type = 'col'
bar_chart.title = 'Class Abundance — Train (CV) vs Held-Out Test'
bar_chart.y_axis.title = 'Sample Count'
bar_chart.x_axis.title = 'Class'
bar_chart.height, bar_chart.width = 12, 22
data_ref = Reference(ws, min_col=3, max_col=4, min_row=2, max_row=2 + len(df_split_dist))
cats_ref = Reference(ws, min_col=1, min_row=3, max_row=2 + len(df_split_dist))
bar_chart.add_data(data_ref, titles_from_data=True)
bar_chart.set_categories(cats_ref)
bar_chart.series[0].graphicalProperties.solidFill = '1B6CA8'
bar_chart.series[1].graphicalProperties.solidFill = 'E07B39'
ws.add_chart(bar_chart, f"{get_column_letter(len(df_split_dist.columns) + 2)}2")

# -- Held-out test: overall metrics --------------------------------------------
ws = wb.create_sheet("HeldoutTest_Overall_Metrics")
_xl_title(ws, 1, 2, "Held-Out Test (Real, Untouched 20%) — Overall Metrics", XL_COLORS['green'])
_xl_write_df(ws, df_heldout_overall, 2, 1, XL_COLORS['green'], float_cols=['Value'])
_xl_set_widths(ws, {'A': 32, 'B': 16})
_xl_freeze(ws, row=3)

# -- Held-out test: per-class metrics ------------------------------------------
ws = wb.create_sheet("HeldoutTest_PerClass_Metrics")
_xl_title(ws, 1, len(df_heldout_class.columns), "Held-Out Test — Per-Class Metrics", XL_COLORS['green'])
_xl_write_df(ws, df_heldout_class, 2, 1, XL_COLORS['green'], float_cols=['Precision', 'Recall', 'F1_Score'])
_xl_set_widths(ws, {'A': 38, 'B': 11, 'C': 12, 'D': 10, 'E': 11, 'F': 12})
_xl_freeze(ws, row=3)

# -- Held-out test: AUROC summary (per-class + micro/macro) -------------------
ws = wb.create_sheet("HeldoutTest_AUROC_Summary")
_xl_title(ws, 1, len(df_heldout_auroc_summary.columns),
          "Held-Out Test — AUROC Summary (OvR Strategy)", XL_COLORS['purple'])
_xl_write_df(ws, df_heldout_auroc_summary, 2, 1, XL_COLORS['purple'], float_cols=['AUC'])
_xl_set_widths(ws, {'A': 40, 'B': 12, 'C': 22})
_xl_freeze(ws, row=3)

# -- Held-out test: raw TPR-vs-FPR data + native Excel AUROC chart ------------
heldout_curve_dict = {cname: (fpr_heldout_dict[cname], tpr_heldout_dict[cname]) for cname in classes}
heldout_curve_dict['Micro-Average'] = (fpr_heldout_micro, tpr_heldout_micro)
heldout_curve_dict['Macro-Average'] = (common_fpr_heldout, mean_tpr_heldout)
heldout_curve_dict['Random_Reference'] = (np.array([0.0, 1.0]), np.array([0.0, 1.0]))

heldout_colors = {cname: PALETTE[ci % len(PALETTE)].lstrip('#') for ci, cname in enumerate(classes)}
heldout_colors['Micro-Average'] = '000080'
heldout_colors['Macro-Average'] = '000000'
heldout_colors['Random_Reference'] = '808080'

_xl_write_roc_sheet(
    wb, "HeldoutTest_AUROC_Data",
    "Held-Out Test — TPR vs FPR Data (per-class OvR + Micro/Macro-Average)",
    heldout_curve_dict, XL_COLORS['purple'], heldout_colors
)

# -- Held-out test: confusion matrix -------------------------------------------
ws = wb.create_sheet("HeldoutTest_Confusion_Matrix")
_xl_title(ws, 1, n_cls + 1, "Held-Out Test — Confusion Matrix (rows=True, cols=Predicted)",
          XL_COLORS['green'])
ws.cell(row=2, column=1, value="")
for ci, c in enumerate(df_cm_heldout.columns, start=2):
    ws.cell(row=2, column=ci, value=c)
for ri, (idx, row_vals) in enumerate(df_cm_heldout.iterrows(), start=3):
    ws.cell(row=ri, column=1, value=idx)
    for ci, v in enumerate(row_vals, start=2):
        ws.cell(row=ri, column=ci, value=int(v)).alignment = Alignment(horizontal='center')
_xl_header(ws, 2, n_cls + 1, XL_COLORS['green'])
_xl_set_widths(ws, {get_column_letter(i + 1): 16 for i in range(n_cls + 1)})

# -- Independent test: overall metrics ---------------------------------------
ws = wb.create_sheet("IndTest_Overall_Metrics")
_xl_title(ws, 1, 2, "Independent Whole-Genome Test — Overall Metrics (XGBoost, final model)",
          XL_COLORS['red'])
_xl_write_df(ws, df_ind_overall, 2, 1, XL_COLORS['red'], float_cols=['Value'])
_xl_set_widths(ws, {'A': 32, 'B': 16})
_xl_freeze(ws, row=3)

# -- Independent test: per-class metrics -------------------------------------
ws = wb.create_sheet("IndTest_PerClass_Metrics")
_xl_title(ws, 1, len(df_ind_class.columns), "Independent Test — Per-Class Metrics", XL_COLORS['red'])
_xl_write_df(ws, df_ind_class, 2, 1, XL_COLORS['red'], float_cols=['Precision', 'Recall', 'F1_Score'])
_xl_set_widths(ws, {'A': 38, 'B': 11, 'C': 12, 'D': 10, 'E': 11, 'F': 12, 'G': 32})
_xl_freeze(ws, row=3)

# -- Independent test: AUROC summary (per-class + micro/macro) ----------------
ws = wb.create_sheet("IndTest_AUROC_Summary")
_xl_title(ws, 1, len(df_ind_auroc_summary.columns),
          "Independent Test — AUROC Summary (OvR Strategy)", XL_COLORS['purple'])
_xl_write_df(ws, df_ind_auroc_summary, 2, 1, XL_COLORS['purple'], float_cols=['AUC'])
_xl_set_widths(ws, {'A': 40, 'B': 12, 'C': 22})
_xl_freeze(ws, row=3)

# -- Independent test: raw TPR-vs-FPR data + native Excel AUROC chart ---------
ind_curve_dict = {cname: (fpr_ind_dict[cname], tpr_ind_dict[cname]) for cname in classes}
ind_curve_dict['Micro-Average'] = (fpr_ind_micro, tpr_ind_micro)
ind_curve_dict['Macro-Average'] = (common_fpr_ind, mean_tpr_ind)
ind_curve_dict['Random_Reference'] = (np.array([0.0, 1.0]), np.array([0.0, 1.0]))

ind_colors = {cname: PALETTE[ci % len(PALETTE)].lstrip('#') for ci, cname in enumerate(classes)}
ind_colors['Micro-Average'] = '000080'
ind_colors['Macro-Average'] = '000000'
ind_colors['Random_Reference'] = '808080'

_xl_write_roc_sheet(
    wb, "IndTest_AUROC_Data",
    "Independent Test — TPR vs FPR Data (per-class OvR + Micro/Macro-Average)",
    ind_curve_dict, XL_COLORS['purple'], ind_colors
)

# -- Independent test: confusion matrix ---------------------------------------
ws = wb.create_sheet("IndTest_Confusion_Matrix")
_xl_title(ws, 1, n_cls + 1, "Independent Test — Confusion Matrix (rows=True, cols=Predicted)",
          XL_COLORS['red'])
ws.cell(row=2, column=1, value="")
for ci, c in enumerate(df_cm.columns, start=2):
    ws.cell(row=2, column=ci, value=c)
for ri, (idx, row_vals) in enumerate(df_cm.iterrows(), start=3):
    ws.cell(row=ri, column=1, value=idx)
    for ci, v in enumerate(row_vals, start=2):
        ws.cell(row=ri, column=ci, value=int(v)).alignment = Alignment(horizontal='center')
_xl_header(ws, 2, n_cls + 1, XL_COLORS['red'])
_xl_set_widths(ws, {get_column_letter(i + 1): 16 for i in range(n_cls + 1)})

# -- Independent test: per-organism breakdown ---------------------------------
if not org_summary.empty:
    ws = wb.create_sheet("IndTest_PerOrganism")
    _xl_title(ws, 1, len(org_summary.columns), "Independent Test — Per-Organism Breakdown", XL_COLORS['red'])
    _xl_write_df(ws, org_summary, 2, 1, XL_COLORS['red'], float_cols=['Accuracy'])
    _xl_set_widths(ws, {'A': 38, 'B': 12, 'C': 12, 'D': 12})
    _xl_freeze(ws, row=3)

# -- Independent test: sample-wise actual vs predicted ------------------------
ws = wb.create_sheet("IndTest_SampleWise")
_xl_title(ws, 1, len(df_ind_samplewise.columns),
          "Independent Test — Sample-Wise Actual vs Predicted (with per-class probabilities)",
          XL_COLORS['red'])
prob_cols = [c for c in df_ind_samplewise.columns if c.startswith('Prob_')]
_xl_write_df(ws, df_ind_samplewise, 2, 1, XL_COLORS['red'], float_cols=prob_cols)
_xl_set_widths(ws, {'A': 12, 'B': 30, 'C': 34, 'D': 34, 'E': 9,
                     **{get_column_letter(6 + i): 15 for i in range(n_cls)}})
_xl_freeze(ws, row=3)

# -- Internal CV: fold-wise overall metrics (with MEAN & SD rows) -------------
ws = wb.create_sheet("Internal_Fold_Overall")
_xl_title(ws, 1, len(df_cv.columns),
          f"Internal {N_FOLDS_CV}-Fold CV — Fold-Wise Overall Metrics "
          f"(documentation only — NOT external validation)", XL_COLORS['navy'])
_xl_write_df(ws, df_cv, 2, 1, XL_COLORS['navy'])

mean_row_n = len(df_cv) + 3
fnt_bold = Font(bold=True, name='Arial', size=9)
top_border = Border(top=Side(style='thin', color='000000'))
for c in range(1, len(df_cv.columns) + 1):
    ws.cell(row=mean_row_n, column=c).font = fnt_bold
    ws.cell(row=mean_row_n, column=c).border = top_border
ws.cell(row=mean_row_n, column=1, value='MEAN')
for ci, mc in enumerate(metric_cols_cv, start=2):
    cell = ws.cell(row=mean_row_n, column=ci, value=round(df_cv[mc].mean(), 4))
    cell.number_format = '0.0000'
    cell.alignment = Alignment(horizontal='center')

sd_row_n = mean_row_n + 1
for c in range(1, len(df_cv.columns) + 1):
    ws.cell(row=sd_row_n, column=c).font = fnt_bold
ws.cell(row=sd_row_n, column=1, value='SD')
for ci, mc in enumerate(metric_cols_cv, start=2):
    cell = ws.cell(row=sd_row_n, column=ci, value=round(df_cv[mc].std(), 4))
    cell.number_format = '0.0000'
    cell.alignment = Alignment(horizontal='center')

col_w = {get_column_letter(i + 1): 18 for i in range(len(df_cv.columns))}
col_w['A'] = 8
_xl_set_widths(ws, col_w)
_xl_freeze(ws, row=3)

# -- Internal CV: overall summary (Mean/SD/Min/Max per metric) ----------------
ws = wb.create_sheet("Internal_CV_Summary")
_xl_title(ws, 1, len(df_cv_summary.columns),
          f"Internal {N_FOLDS_CV}-Fold CV Summary — Mean +/- SD (Overall Metrics)",
          XL_COLORS['gray'])
_xl_write_df(ws, df_cv_summary, 2, 1, XL_COLORS['gray'],
             float_cols=['Mean', 'SD', 'Min', 'Max'])
_xl_set_widths(ws, {'A': 26, 'B': 12, 'C': 10, 'D': 10, 'E': 10})
_xl_freeze(ws, row=3)

# -- Internal CV: fold-wise per-class metrics ----------------------------------
ws = wb.create_sheet("Internal_Class_FoldWise")
_xl_title(ws, 1, len(df_cls_fold.columns),
          f"Internal {N_FOLDS_CV}-Fold CV — Fold-Wise Per-Class Metrics "
          f"(Precision | Recall | F1)", XL_COLORS['amber'])
_xl_write_df(ws, df_cls_fold, 2, 1, XL_COLORS['amber'],
             float_cols=['Precision', 'Recall', 'F1'])
# Thin top border at each class-block boundary (visual grouping, no colour)
group_border = Border(top=Side(style='thin', color='999999'))
prev_cname = None
for row_n in range(3, len(df_cls_fold) + 3):
    cname = ws.cell(row=row_n, column=1).value
    if cname != prev_cname and prev_cname is not None:
        for col in range(1, len(df_cls_fold.columns) + 1):
            ws.cell(row=row_n, column=col).border = group_border
    prev_cname = cname
_xl_set_widths(ws, {'A': 40, 'B': 8, 'C': 14, 'D': 14, 'E': 14})
_xl_freeze(ws, row=3)

# -- Internal CV: per-class summary (mean ± SD across folds) ------------------
ws = wb.create_sheet("Internal_Class_Summary")
_xl_title(ws, 1, len(df_cls_summary.columns),
          f"Internal {N_FOLDS_CV}-Fold CV — Per-Class Summary: Mean +/- SD "
          f"(Precision | Recall | F1)", XL_COLORS['red'])
_xl_write_df(ws, df_cls_summary, 2, 1, XL_COLORS['red'],
             float_cols=['Precision_Mean', 'Precision_SD', 'Recall_Mean',
                         'Recall_SD', 'F1_Mean', 'F1_SD'])
_xl_set_widths(ws, {'A': 40, 'B': 16, 'C': 14, 'D': 14, 'E': 14, 'F': 12, 'G': 12})
_xl_freeze(ws, row=3)

# -- Internal CV: OOF AUROC summary (per-class + micro/macro) -----------------
ws = wb.create_sheet("Internal_AUROC_Summary")
_xl_title(ws, 1, len(df_cv_auroc_summary.columns),
          f"Internal {N_FOLDS_CV}-Fold CV — OOF AUROC Summary (OvR Strategy)",
          XL_COLORS['purple'])
_xl_write_df(ws, df_cv_auroc_summary, 2, 1, XL_COLORS['purple'], float_cols=['AUC'])
_xl_set_widths(ws, {'A': 40, 'B': 12, 'C': 22})
_xl_freeze(ws, row=3)

# -- Internal CV: raw TPR-vs-FPR (OOF) data + native Excel AUROC chart --------
cv_curve_dict = {cname: (fpr_cv_dict[cname], tpr_cv_dict[cname]) for cname in classes}
cv_curve_dict['Micro-Average'] = (fpr_cv_micro, tpr_cv_micro)
cv_curve_dict['Macro-Average'] = (common_fpr_cv, mean_tpr_cv)
cv_curve_dict['Random_Reference'] = (np.array([0.0, 1.0]), np.array([0.0, 1.0]))

cv_colors = {cname: PALETTE[ci % len(PALETTE)].lstrip('#') for ci, cname in enumerate(classes)}
cv_colors['Micro-Average'] = '000080'
cv_colors['Macro-Average'] = '000000'
cv_colors['Random_Reference'] = '808080'

_xl_write_roc_sheet(
    wb, "Internal_AUROC_Data",
    f"Internal {N_FOLDS_CV}-Fold CV (OOF) — TPR vs FPR Data (per-class OvR + Micro/Macro-Average)",
    cv_curve_dict, XL_COLORS['purple'], cv_colors
)

# -- Hyperparameters used ------------------------------------------------------
ws = wb.create_sheet("Model_Config")
_xl_title(ws, 1, 2, "Final Model Configuration", XL_COLORS['gray'])
cfg_rows = [
    {'Setting': 'Hyperparameter source', 'Value': 'Re-tuned (GridSearchCV)' if RERUN_GRIDSEARCH else 'Reused from prior comparison run'},
    {'Setting': 'n_estimators', 'Value': best_params['n_estimators']},
    {'Setting': 'max_depth', 'Value': best_params['max_depth']},
    {'Setting': 'learning_rate', 'Value': best_params['learning_rate']},
    {'Setting': 'Total labelled samples (original, pre-split)', 'Value': int(X_full.shape[0])},
    {'Setting': 'Train/held-out-test split', 'Value': f'{int((1-TEST_SIZE)*100)}% / {int(TEST_SIZE*100)}% (stratified, BEFORE resampling)'},
    {'Setting': 'Training partition samples (pre-resampling)', 'Value': int(X_train.shape[0])},
    {'Setting': 'Held-out test samples (real, never resampled)', 'Value': int(X_test.shape[0])},
    {'Setting': 'Class balancing method', 'Value': 'SMOTE-ENN (train folds / training partition only — never test)' if USE_SMOTEENN else "sample_weight='balanced'"},
    {'Setting': 'Final-model training samples (post SMOTE-ENN)', 'Value': int(X_train_res.shape[0]) if USE_SMOTEENN else int(X_train.shape[0])},
    {'Setting': 'SMOTE k_neighbors', 'Value': SMOTE_K_NEIGHBORS if USE_SMOTEENN else 'N/A'},
    {'Setting': 'ENN n_neighbors', 'Value': ENN_N_NEIGHBORS if USE_SMOTEENN else 'N/A'},
    {'Setting': 'Missing k-mers in independent test (filled with 0)', 'Value': len(missing_in_indtest)},
    {'Setting': 'Extra non-training columns in independent test (ignored)', 'Value': len(extra_in_indtest)},
]
_xl_write_df(ws, pd.DataFrame(cfg_rows), 2, 1, XL_COLORS['gray'])
_xl_set_widths(ws, {'A': 52, 'B': 40})

# -- Global feature importance -------------------------------------------------
ws = wb.create_sheet("Global_Feature_Importance")
_xl_title(ws, 1, len(df_global_imp.columns), f"Global Top-{TOP_N} 6-mers (XGBoost Gain Importance)",
          XL_COLORS['green'])
_xl_write_df(ws, df_global_imp, 2, 1, XL_COLORS['green'], float_cols=['Gain_Importance'])
_xl_set_widths(ws, {'A': 8, 'B': 14, 'C': 18})
_xl_freeze(ws, row=3)

# -- Class-specific feature importance -----------------------------------------
ws = wb.create_sheet("ClassSpecific_Feature_Imp"[:31])
_xl_title(ws, 1, len(df_class_imp.columns), f"Class-Specific Top-{TOP_N} 6-mers (SHAP, "
          f"n={X_shap.shape[0]:,} stratified subsample)", XL_COLORS['purple'])
_xl_write_df(ws, df_class_imp, 2, 1, XL_COLORS['purple'], float_cols=['Mean_Abs_SHAP'], num_fmt='0.00000')
_xl_set_widths(ws, {'A': 34, 'B': 8, 'C': 14, 'D': 18})
_xl_freeze(ws, row=3)

wb.save(OUTPUT_XLS)
print(f"       Saved -> {OUTPUT_XLS}")
print(f"       Sheets: {wb.sheetnames}")

print("\n" + "=" * 70)
print("   PIPELINE COMPLETE")
print(f"   Held-Out Test Accuracy    : {heldout_acc:.4f}")
print(f"   Held-Out Test Macro-F1    : {heldout_report['macro avg']['f1-score']:.4f}")
print(f"   Independent Test Accuracy : {ind_acc:.4f}")
print(f"   Independent Test Macro-F1 : {ind_report['macro avg']['f1-score']:.4f}")
print(f"   Figures : fig0_class_abundance_train_vs_heldout.png, fig0b_class_abundance_indtest.png,")
print(f"             fig0_heldout_test_confusion_matrix.png, fig1_indtest_confusion_matrix.png,")
print(f"             fig2_global_feature_importance.png, fig3_class_specific_feature_importance.png,")
print(f"             fig4_per_organism_accuracy.png, fig5_internal_cv_auroc.png")
print(f"   Excel   : {OUTPUT_XLS}")
print("=" * 70)
