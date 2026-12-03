"""
Binary classification of surgical margin status from RNA-Seq gene expression data.

OBJECTIVE:
    Compare Logistic Regression and Random Forest classifiers trained on
    RNA-Seq gene expression features to predict surgical margin outcome
    (positive / negative) across two dataset configurations:
        1. Pan-cancer pooled  — BRCA + HNSC + SARC combined (DE genes + pathways)
        2. Per-cancer         — BRCA, HNSC, SARC trained individually (DE genes + pathways)

DATA:
    - Pan-cancer: NEW_all_DE_combined_data.csv
                  ~4,800 features (DE genes + pathway scores), all cancer types pooled
    - BRCA:       NEW_BRCA_combined_pathway_data.csv  (n=956,  input_dim=1,634)
    - HNSC:       NEW_HNSC_combined_pathway_data.csv  (n=382,  input_dim=760)
    - SARC:       NEW_SARC_combined_pathway_data.csv  (n=197,  input_dim=2,699)
    - All CSVs expected at: ../training_data/
    - Target: margin_status (binary — positive / negative margin)

MODELS:
    Logistic Regression
        - Solver: lbfgs, max_iter=1000, C=1.0
    Random Forest
        - n_estimators=500, class_weight='balanced'
        - min_samples_split=5, min_samples_leaf=2
    Both use n_jobs=-1 for parallelisation.

TRAINING:
    - Class imbalance: SMOTE applied to training split only
    - Split: stratified 80/20 train/test
    - Features standardised with StandardScaler before LR (RF does not require it
      but scaling is applied consistently across both models for comparability)

OUTPUTS:
    results/LR_pancancer_roc_curve.png
    results/LR_pancancer_pr_curve.png
    results/LR_pancancer_confusion_matrix.png
    results/LR_pancancer_classification_report.txt
    results/RF_pancancer_roc_curve.png
    results/RF_pancancer_pr_curve.png
    results/RF_pancancer_confusion_matrix.png
    results/RF_pancancer_classification_report.txt
    results/RF_pancancer_feature_importance.png
    results/LR_{CANCER}_roc_curve.png            (× 3 cancer types)
    results/LR_{CANCER}_pr_curve.png             (× 3)
    results/LR_{CANCER}_confusion_matrix.png     (× 3)
    results/LR_{CANCER}_classification_report.txt (× 3)
    results/RF_{CANCER}_roc_curve.png            (× 3)
    results/RF_{CANCER}_pr_curve.png             (× 3)
    results/RF_{CANCER}_confusion_matrix.png     (× 3)
    results/RF_{CANCER}_classification_report.txt (× 3)
    results/RF_{CANCER}_feature_importance.png   (× 3)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    roc_curve, auc,
    precision_recall_curve,
    confusion_matrix,
    classification_report,
)
from imblearn.over_sampling import SMOTE

warnings.filterwarnings('ignore')

RESULTS_DIR = Path('results')
RESULTS_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42


# --- data loading ---

def load_and_preprocess(csv_path, drop_cols=None, index_col=None,
                        target_col='margin_status', random_state=42):
    """
    Load a CSV, encode the target, apply stratified 80/20 split,
    scale features, and oversample the minority class in training with SMOTE.
    Returns: X_train, X_test, y_train, y_test, feature_names
    """
    data = pd.read_csv(csv_path, sep=',', index_col=index_col)
    data.index.name = None
    data = data.dropna(axis=1)

    if drop_cols:
        data = data.drop(columns=[c for c in drop_cols if c in data.columns])

    le = LabelEncoder()
    data[target_col] = le.fit_transform(data[target_col])

    X = data.drop(columns=[target_col])
    y = data[target_col].to_numpy()
    feature_names = X.columns.tolist()

    print(f'  input_dim={X.shape[1]}, n_samples={len(y)}, '
          f'positive rate={y.mean():.2f}')

    X_scaled = StandardScaler().fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=random_state, stratify=y
    )
    X_train, y_train = SMOTE(random_state=random_state).fit_resample(X_train, y_train)

    return X_train, X_test, y_train, y_test, feature_names


# --- plotting ---

def plot_roc(y_true, y_prob, label, color, save_path):
    """Plot and save a ROC curve."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(fpr, tpr, color=color, lw=2, label=f'{label} (AUC = {roc_auc:.2f})')
    ax.plot([0, 1], [0, 1], color='navy', lw=1.5, linestyle='--', label='Random')
    ax.set(xlim=[0, 1], ylim=[0, 1.05],
           xlabel='False Positive Rate', ylabel='True Positive Rate',
           title=f'ROC Curve — {label}')
    ax.legend(loc='lower right', fontsize=10)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f'  Saved: {save_path}')
    plt.close(fig)


def plot_pr(y_true, y_prob, label, color, save_path):
    """Plot and save a Precision-Recall curve."""
    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    pr_auc = auc(rec, prec)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(rec, prec, color=color, lw=2, label=f'{label} (AUC = {pr_auc:.2f})')
    ax.set(xlim=[0, 1], ylim=[0, 1.05],
           xlabel='Recall', ylabel='Precision',
           title=f'Precision-Recall Curve — {label}')
    ax.legend(loc='upper right', fontsize=10)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f'  Saved: {save_path}')
    plt.close(fig)


def plot_cm(y_true, y_pred, label, save_path):
    """Plot and save an annotated confusion matrix with summary statistics."""
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    total = cm.sum()

    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    ppv         = tp / (tp + fp) if (tp + fp) > 0 else 0
    npv         = tn / (tn + fn) if (tn + fn) > 0 else 0
    accuracy    = (tp + tn) / total

    fig, ax = plt.subplots(figsize=(5, 4.5))
    im = ax.imshow(cm, interpolation='nearest', cmap='Blues')

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=9)
    cbar.set_label('Count', fontsize=9)

    classes = ['Negative', 'Positive']
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(classes, fontsize=11)
    ax.set_yticklabels(classes, fontsize=11)
    ax.set_xlabel('Predicted Label', fontsize=12, labelpad=8)
    ax.set_ylabel('True Label', fontsize=12, labelpad=8)
    ax.set_title(f'Confusion Matrix — {label}', fontsize=13, pad=12)

    thresh = cm.max() / 2.0
    cell_labels = [
        [f'TN\n{tn}\n({100*tn/total:.1f}%)', f'FP\n{fp}\n({100*fp/total:.1f}%)'],
        [f'FN\n{fn}\n({100*fn/total:.1f}%)', f'TP\n{tp}\n({100*tp/total:.1f}%)'],
    ]
    for i in range(2):
        for j in range(2):
            color = 'white' if cm[i, j] > thresh else 'black'
            ax.text(j, i, cell_labels[i][j],
                    ha='center', va='center',
                    fontsize=10, color=color, fontweight='bold')

    stats_text = (
        f'Accuracy: {accuracy:.3f}   '
        f'Sensitivity: {sensitivity:.3f}   '
        f'Specificity: {specificity:.3f}\n'
        f'PPV: {ppv:.3f}   '
        f'NPV: {npv:.3f}'
    )
    fig.text(0.5, -0.04, stats_text, ha='center', fontsize=9,
             bbox=dict(boxstyle='round,pad=0.4', facecolor='#f0f0f0',
                       edgecolor='gray', alpha=0.8))

    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f'  Saved: {save_path}')
    plt.close(fig)


def plot_feature_importance(model, feature_names, label, save_path, top_n=20):
    """Plot and save a horizontal bar chart of the top N RF feature importances."""
    importances = model.feature_importances_
    top_idx   = np.argsort(importances)[::-1][:top_n]
    top_feats = [feature_names[i] for i in top_idx]
    top_vals  = importances[top_idx]

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(top_feats[::-1], top_vals[::-1], color='darkorange')
    ax.set_xlabel('Mean Decrease in Impurity', fontsize=12)
    ax.set_title(f'Top {top_n} Feature Importances — {label}', fontsize=13)
    ax.grid(True, alpha=0.3, axis='x')
    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f'  Saved: {save_path}')
    plt.close(fig)


# --- evaluation ---

def evaluate_model(model, X_test, y_test, label, tag, color, feature_names=None):
    """
    Run full evaluation for a fitted sklearn model:
    ROC curve, PR curve, confusion matrix, classification report.
    If feature_names is provided and the model is a RandomForest,
    a feature importance plot is also saved.
    tag is used to construct output filenames, e.g. 'LR_pancancer'.
    """
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = model.predict(X_test)

    plot_roc(y_test, y_prob, label, color,
             save_path=RESULTS_DIR / f'{tag}_roc_curve.png')
    plot_pr(y_test, y_prob, label, color,
            save_path=RESULTS_DIR / f'{tag}_pr_curve.png')
    plot_cm(y_test, y_pred, label,
            save_path=RESULTS_DIR / f'{tag}_confusion_matrix.png')

    report = classification_report(y_test, y_pred,
                                   target_names=['Negative', 'Positive'])
    print(report)
    report_path = RESULTS_DIR / f'{tag}_classification_report.txt'
    with open(report_path, 'w') as f:
        f.write(report)
    print(f'  Saved: {report_path}')

    if feature_names and hasattr(model, 'feature_importances_'):
        plot_feature_importance(model, feature_names, label,
                                save_path=RESULTS_DIR / f'{tag}_feature_importance.png')


# ── model configs ─────────────────────────────────────────────────────────────

PER_CANCER_CONFIGS = [
    {
        'label':     'BRCA',
        'csv':       '../training_data/NEW_BRCA_combined_pathway_data.csv',
        'drop_cols': ['cancer_type'],
        'index_col': None,
    },
    {
        'label':     'HNSC',
        'csv':       '../training_data/NEW_HNSC_combined_pathway_data.csv',
        'drop_cols': ['cancer_type'],
        'index_col': None,
    },
    {
        'label':     'SARC',
        'csv':       '../training_data/NEW_SARC_combined_pathway_data.csv',
        'drop_cols': ['cancer_type'],
        'index_col': None,
    },
]


# ── main ──────────────────────────────────────────────────────────────────────

if __name__ == '__main__':

    # --- pan-cancer pooled ---

    print('\n=== Pan-Cancer Pooled ===')
    X_train, X_test, y_train, y_test, feat_names = load_and_preprocess(
        csv_path='../training_data/NEW_all_DE_combined_data.csv',
        index_col=None,
    )

    print('\nTraining Logistic Regression — pan-cancer...')
    lr_pan = LogisticRegression(
        max_iter=1000, C=1.0, solver='lbfgs',
        random_state=RANDOM_STATE, n_jobs=-1,
    )
    lr_pan.fit(X_train, y_train)
    evaluate_model(lr_pan, X_test, y_test,
                   label='Logistic Regression — Pan-Cancer (DE Genes + Pathways)',
                   tag='LR_pancancer', color='steelblue')

    print('\nTraining Random Forest — pan-cancer...')
    rf_pan = RandomForestClassifier(
        n_estimators=500, max_depth=None,
        min_samples_split=5, min_samples_leaf=2,
        class_weight='balanced',
        random_state=RANDOM_STATE, n_jobs=-1,
    )
    rf_pan.fit(X_train, y_train)
    evaluate_model(rf_pan, X_test, y_test,
                   label='Random Forest — Pan-Cancer (DE Genes + Pathways)',
                   tag='RF_pancancer', color='darkorange',
                   feature_names=feat_names)

    # --- per cancer type ---

    for cfg in PER_CANCER_CONFIGS:
        cancer = cfg['label']

        print(f'\n=== {cancer} ===')
        X_train, X_test, y_train, y_test, feat_names = load_and_preprocess(
            csv_path=cfg['csv'],
            drop_cols=cfg['drop_cols'],
            index_col=cfg['index_col'],
        )

        print(f'Training Logistic Regression — {cancer}...')
        lr = LogisticRegression(
            max_iter=1000, C=1.0, solver='lbfgs',
            random_state=RANDOM_STATE, n_jobs=-1,
        )
        lr.fit(X_train, y_train)
        evaluate_model(lr, X_test, y_test,
                       label=f'Logistic Regression — {cancer} (DE Genes + Pathways)',
                       tag=f'LR_{cancer}', color='steelblue')

        print(f'Training Random Forest — {cancer}...')
        rf = RandomForestClassifier(
            n_estimators=500, max_depth=None,
            min_samples_split=5, min_samples_leaf=2,
            class_weight='balanced',
            random_state=RANDOM_STATE, n_jobs=-1,
        )
        rf.fit(X_train, y_train)
        evaluate_model(rf, X_test, y_test,
                       label=f'Random Forest — {cancer} (DE Genes + Pathways)',
                       tag=f'RF_{cancer}', color='darkorange',
                       feature_names=feat_names)

