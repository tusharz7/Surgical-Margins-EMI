"""
Binary classification of surgical margin status from RNA-Seq gene expression data.

OBJECTIVE:
    Train and evaluate separate neural network models for each cancer type
    (BRCA, HNSC, SARC) using cancer-specific DE genes combined with pathway
    features, to assess whether per-cancer models outperform pan-cancer pooling.

DATA:
    - BRCA: NEW_BRCA_combined_pathway_data.csv
            956 samples, DE genes + pathway features (input_dim=1,634)
    - HNSC: NEW_HNSC_combined_pathway_data.csv
            382 samples, DE genes + pathway features (input_dim=760)
    - SARC: NEW_SARC_combined_pathway_data.csv
            197 samples, DE genes + pathway features (input_dim=2,699)
    - Target: margin_status (binary — positive / negative margin)

MODEL:
    Fully connected neural network (RNASeqNet) with 7 layers:
        Linear(input_dim → 2048) → BN → ReLU → Dropout(0.5)
        Linear(2048 → 1024)      → BN → ReLU → Dropout(0.5)
        Linear(1024 → 512)       → BN → ReLU → Dropout(0.4)
        Linear(512  → 256)       → BN → ReLU → Dropout(0.4)
        Linear(256  → 128)       → BN → ReLU → Dropout(0.3)
        Linear(128  → 64)        →     ReLU → Dropout(0.3)
        Linear(64   → 1)         → Sigmoid
    A separate model instance is trained per cancer type; input_dim is inferred
    from each dataset so the architecture always matches its checkpoint.

TRAINING:
    - Optimiser:      Adam (lr=1e-3, weight_decay=1e-5)
    - Loss:           Binary cross-entropy (BCELoss)
    - LR schedule:    ReduceLROnPlateau — halves lr after 10 epochs without
                      improvement in validation loss
    - Early stopping: patience=15 epochs; best weights restored on exit
    - Class imbalance: SMOTE applied to training split only
    - Split: stratified 80/20 train/test

OUTPUTS:
    per_cancer_combined_roc_curves.png — Overlaid ROC curves for all three cancer types
    per_cancer_combined_pr_curves.png  — Overlaid precision-recall curves for all three cancer types
    cm_BRCA.png                        — Annotated confusion matrix for BRCA model
    cm_HNSC.png                        — Annotated confusion matrix for HNSC model
    cm_SARC.png                        — Annotated confusion matrix for SARC model
    best_model_BRCA_pathway.pth        — Best checkpoint for BRCA model
    best_model_HNSC_pathway.pth        — Best checkpoint for HNSC model
    best_model_SARC_pathway.pth        — Best checkpoint for SARC model
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import roc_curve, auc, precision_recall_curve, confusion_matrix
from imblearn.over_sampling import SMOTE
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


class RNASeqNet(nn.Module):
    """fully connected network with batch norm, dropout, and sigmoid output for binary classification."""

    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 2048),
            nn.BatchNorm1d(2048),
            nn.ReLU(),
            nn.Dropout(0.5),

            nn.Linear(2048, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Dropout(0.5),

            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.4),

            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.4),

            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x)


def train_and_get_probs(csv_path, save_path, drop_cols=None,
                        target_col="margin_status", batch_size=10,
                        random_state=42, epochs=100, lr=1e-3):
    """load data, train a fresh model, return (y_true, y_prob, y_pred) on the test set."""

    data = pd.read_csv(csv_path, sep=',')
    if drop_cols:
        data = data.drop(columns=[c for c in drop_cols if c in data.columns])
    data.index.name = None
    data = data.dropna(axis=1)

    le = LabelEncoder()
    data[target_col] = le.fit_transform(data[target_col])

    X = data.drop(columns=[target_col])
    y = data[target_col].to_numpy()
    input_dim = X.shape[1]
    print(f"  → input_dim={input_dim}, n_samples={len(y)}")

    X_scaled = StandardScaler().fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=random_state, stratify=y
    )
    X_train, y_train = SMOTE(random_state=random_state).fit_resample(X_train, y_train)

    train_loader = DataLoader(
        TensorDataset(torch.FloatTensor(X_train), torch.LongTensor(y_train)),
        batch_size=batch_size, shuffle=True
    )
    test_loader = DataLoader(
        TensorDataset(torch.FloatTensor(X_test), torch.LongTensor(y_test)),
        batch_size=batch_size, shuffle=False
    )

    model = RNASeqNet(input_dim=input_dim)
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)

    best_val_loss = float('inf')
    patience_counter = 0
    patience = 15

    for epoch in range(epochs):
        model.train()
        train_loss = 0
        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(batch_x).squeeze(), batch_y.float())
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        model.eval()
        val_loss, correct, total = 0, 0, 0
        with torch.no_grad():
            for batch_x, batch_y in test_loader:
                out = model(batch_x).squeeze()
                val_loss += criterion(out, batch_y.float()).item()
                correct += ((out > 0.5).float() == batch_y.float()).sum().item()
                total += batch_y.size(0)

        train_loss /= len(train_loader)
        val_loss   /= len(test_loader)
        scheduler.step(val_loss)

        if epoch % 10 == 0:
            print(f"    Epoch {epoch}: train={train_loss:.4f}  val={val_loss:.4f}  acc={correct/total:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), save_path)
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"    Early stopping at epoch {epoch}")
                break

    model.load_state_dict(torch.load(save_path, map_location='cpu'))
    model.eval()

    all_probs, all_labels = [], []
    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            probs = model(batch_x).squeeze()
            all_probs.extend(probs.cpu().numpy())
            all_labels.extend(batch_y.cpu().numpy())

    y_true = np.array(all_labels)
    y_prob = np.array(all_probs)
    y_pred = (y_prob > 0.5).astype(float)
    return y_true, y_prob, y_pred


def plot_confusion_matrix(y_true, y_pred, label, save_path):
    """plot and save an annotated confusion matrix with per-cell counts,
    percentages, and summary statistics below the figure."""

    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()

    total = cm.sum()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0
    accuracy = (tp + tn) / total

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
             bbox=dict(boxstyle='round,pad=0.4', facecolor='#f0f0f0', edgecolor='gray', alpha=0.8))

    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close(fig)


# ── model configs ─────────────────────────────────────────────────────────────

MODELS = [
    {
        "label":     "BRCA (n = 956)",
        "csv":       "../training_data/NEW_BRCA_combined_pathway_data.csv",
        "save_path": "best_model_BRCA_pathway.pth",
        "drop_cols": ["cancer_type"],
        "color":     "darkorange",
    },
    {
        "label":     "HNSC (n = 382)",
        "csv":       "../training_data/NEW_HNSC_combined_pathway_data.csv",
        "save_path": "best_model_HNSC_pathway.pth",
        "drop_cols": ["cancer_type"],
        "color":     "steelblue",
    },
    {
        "label":     "SARC (n = 197)",
        "csv":       "../training_data/NEW_SARC_combined_pathway_data.csv",
        "save_path": "best_model_SARC_pathway.pth",
        "drop_cols": ["cancer_type"],
        "color":     "gray",
    },
]


# ── main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    fig_roc, ax_roc = plt.subplots(figsize=(8, 6))
    fig_pr,  ax_pr  = plt.subplots(figsize=(8, 6))

    for cfg in MODELS:
        print(f"\nTraining: {cfg['label']} ...")
        y_true, y_prob, y_pred = train_and_get_probs(
            csv_path  = cfg["csv"],
            save_path = cfg["save_path"],
            drop_cols = cfg["drop_cols"],
        )

        fpr, tpr, _ = roc_curve(y_true, y_prob)
        roc_auc = auc(fpr, tpr)
        ax_roc.plot(fpr, tpr, color=cfg["color"], lw=2,
                    label=f'{cfg["label"]} (AUC = {roc_auc:.2f})')

        prec, rec, _ = precision_recall_curve(y_true, y_prob)
        pr_auc = auc(rec, prec)
        ax_pr.plot(rec, prec, color=cfg["color"], lw=2,
                   label=f'{cfg["label"]} (AUC = {pr_auc:.2f})')

        cancer_tag = cfg["label"].split()[0]
        plot_confusion_matrix(y_true, y_pred, cfg["label"],
                              save_path=f'cm_{cancer_tag}.png')

    # roc curve
    ax_roc.plot([0, 1], [0, 1], color='navy', lw=1.5, linestyle='--', label='Random')
    ax_roc.set(xlim=[0, 1], ylim=[0, 1.05],
               xlabel='False Positive Rate', ylabel='True Positive Rate',
               title='ROC Curves — Per-Cancer-Type Neural Network (DE Genes + Pathways)')
    ax_roc.legend(loc='lower right', fontsize=10)
    ax_roc.grid(True, alpha=0.3)
    fig_roc.tight_layout()
    fig_roc.savefig('per_cancer_combined_roc_curves.png', dpi=300, bbox_inches='tight')
    print("Saved: per_cancer_combined_roc_curves.png")

    # precision-recall curve
    ax_pr.set(xlim=[0, 1], ylim=[0, 1.05],
              xlabel='Recall', ylabel='Precision',
              title='Precision-Recall Curves — Per-Cancer-Type Neural Network (DE Genes + Pathways)')
    ax_pr.legend(loc='upper right', fontsize=10)
    ax_pr.grid(True, alpha=0.3)
    fig_pr.tight_layout()
    fig_pr.savefig('per_cancer_combined_pr_curves.png', dpi=300, bbox_inches='tight')
    print("Saved: per_cancer_combined_pr_curves.png")

    plt.show()