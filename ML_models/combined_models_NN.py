"""
Binary classification of surgical margin status from RNA-Seq gene expression data.

OBJECTIVE:
    Compare three neural network models trained on different feature sets to assess
    which gene expression input best predicts surgical margin outcome across
    pan-cancer samples (BRCA, HNSC, SARC pooled).

DATA:
    - Shared DE Genes:      NEW_shared_DE_combined_data.csv
                            11 DE genes shared across all three cancer types,
                            pan-cancer samples pooled
    - DE Genes:             NEW_all_DE_genes_only.csv
                            4,438 differentially expressed genes,
                            pan-cancer samples pooled
    - DE Genes + Pathways:  NEW_all_DE_combined_data.csv
                            4,438 DE genes + 362 pathway features = 4,800 features,
                            pan-cancer samples pooled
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
    A separate model is trained for each feature set; input_dim is inferred
    automatically from the data so the architecture always matches the checkpoint.

TRAINING:
    - Optimiser:      Adam (lr=1e-3, weight_decay=1e-5)
    - Loss:           Binary cross-entropy (BCELoss)
    - LR schedule:    ReduceLROnPlateau — halves lr after 10 epochs without
                      improvement in validation loss
    - Early stopping: patience=15 epochs; best weights restored on exit
    - Class imbalance: SMOTE applied to training split only
    - Split: stratified 80/20 train/test

OUTPUTS:
    combined_roc_curves.png            — Overlaid ROC curves for all three models
    combined_pr_curves.png             — Overlaid precision-recall curves for all three models
    best_model_shared_DE_new.pth       — Best checkpoint for shared DE genes model
    best_model_DE_new.pth              — Best checkpoint for DE genes model
    best_model_DE_and_pathways_new.pth — Best checkpoint for DE + pathways model
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import roc_curve, auc, precision_recall_curve
from imblearn.over_sampling import SMOTE
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


class RNASeqNet(nn.Module):
    """fully connected network with batch norm, dropout, and sigmoid output for binary classification."""

    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 2048), # the starting value of neurons you have in your first fully connected layer 
            nn.BatchNorm1d(2048), # normalizes the outputs of the previous layer so it's more consistent disutribution while training 
            nn.ReLU(), # we want non-linearity, so ReLU makes any negative value into 0 and keeps positive values the same 
            nn.Dropout(0.5), # this value represents the percent of neurons on each training step that randomly turn off so the model needs to rely on many different neurons instead of just memorizing information 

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


def train_and_get_probs(csv_path, save_path, index_col=0,
                        target_col="margin_status", batch_size=10,
                        random_state=42, epochs=100, lr=1e-3):
    """load data, train a fresh model, return (y_true, y_prob) on the test set."""

    data = pd.read_csv(csv_path, sep=',', index_col=index_col)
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

    return np.array(all_labels), np.array(all_probs)


# ── model configs ─────────────────────────────────────────────────────────────

MODELS = [
    {
        "label":     "Shared DE Genes (n = 11)",
        "csv":       "../training_data/NEW_shared_DE_combined_data.csv",
        "save_path": "best_model_shared_DE_new.pth",
        "index_col": 0,
        "color":     "steelblue",
    },
    {
        "label":     "DE Genes (n = 4438)",
        "csv":       "../training_data/NEW_all_DE_genes_only.csv",
        "save_path": "best_model_DE_new.pth",
        "index_col": 0,
        "color":     "darkorange",
    },
    {
        "label":     "DE Genes + Pathways (n = 4800)",
        "csv":       "../training_data/NEW_all_DE_combined_data.csv",
        "save_path": "best_model_DE_and_pathways_new.pth",
        "index_col": None,
        "color":     "seagreen",
    },
]


# ── main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    fig_roc, ax_roc = plt.subplots(figsize=(8, 6))
    fig_pr,  ax_pr  = plt.subplots(figsize=(8, 6))

    for cfg in MODELS:
        print(f"\nTraining: {cfg['label']} ...")
        y_true, y_prob = train_and_get_probs(
            csv_path  = cfg["csv"],
            save_path = cfg["save_path"],
            index_col = cfg["index_col"],
        )

        fpr, tpr, _ = roc_curve(y_true, y_prob)
        roc_auc = auc(fpr, tpr)
        ax_roc.plot(fpr, tpr, color=cfg["color"], lw=2,
                    label=f'{cfg["label"]} (AUC = {roc_auc:.2f})')

        prec, rec, _ = precision_recall_curve(y_true, y_prob)
        pr_auc = auc(rec, prec)
        ax_pr.plot(rec, prec, color=cfg["color"], lw=2,
                   label=f'{cfg["label"]} (AUC = {pr_auc:.2f})')

    # roc curve
    ax_roc.plot([0, 1], [0, 1], color='navy', lw=1.5, linestyle='--', label='Random')
    ax_roc.set(xlim=[0, 1], ylim=[0, 1.05],
               xlabel='False Positive Rate', ylabel='True Positive Rate',
               title='ROC Curves — Neural Network Comparison')
    ax_roc.legend(loc='lower right', fontsize=10)
    ax_roc.grid(True, alpha=0.3)
    fig_roc.tight_layout()
    fig_roc.savefig('combined_roc_curves.png', dpi=300, bbox_inches='tight')
    print("Saved: combined_roc_curves.png")

    # precision-recall curve
    ax_pr.set(xlim=[0, 1], ylim=[0, 1.05],
              xlabel='Recall', ylabel='Precision',
              title='Precision-Recall Curves — Neural Network Comparison')
    ax_pr.legend(loc='upper right', fontsize=10)
    ax_pr.grid(True, alpha=0.3)
    fig_pr.tight_layout()
    fig_pr.savefig('combined_pr_curves.png', dpi=300, bbox_inches='tight')
    print("Saved: combined_pr_curves.png")

    plt.show()