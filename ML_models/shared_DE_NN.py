# binary classification of RNA-Seq data using a fully connected neural network
# input: combined matrix of 11 shared differentially expressed genes, 1535 samples
# target: margin_status (binary label indicating surgical margin outcome)
# uses SMOTE to address class imbalance in training data
# outputs: ROC curve, confusion matrix, classification report

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
from imblearn.over_sampling import SMOTE
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# output directories
RESULTS_DIR = Path("results")
MODEL_DIR = Path("model_paths")
RESULTS_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

# --- data loading ---

combined_data = pd.read_csv(
    "../training_data/NEW_shared_DE_combined_data.csv",
    sep=",",
    index_col=0,
)
combined_data.index.name = None
combined_data = combined_data.dropna(axis=1)


# --- model definition ---

class RNASeqNet(nn.Module):
    """fully connected network with batch norm, dropout, and sigmoid output for binary classification."""

    def __init__(self, input_dim=11):
        super(RNASeqNet, self).__init__()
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
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.net(x)


# --- training loop ---

def train_model(model, train_loader, val_loader, epochs=100, lr=1e-3):
    """trains model with adam optimizer, lr scheduling, and early stopping.
    saves the best checkpoint based on validation loss."""

    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    # halve lr if val loss stops improving for 10 epochs
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)

    best_val_loss = float("inf")
    patience_counter = 0
    patience = 15
    checkpoint_path = MODEL_DIR / "best_model_shared_DE.pth"


        for epoch in range(epochs):
            # training pass
            model.train()
            train_loss = 0
            for batch_x, batch_y in train_loader: #instead of the epochs being trained on each the entire dataset, we break into into minibatches for more memory efficient processing 
                optimizer.zero_grad()
                outputs = model(batch_x)
                loss = criterion(outputs.squeeze(), batch_y.float()) #the binary cross entropy loss function compares predicted probabilities (in outputs) with true surgical margin labels to calculate prediction error
                loss.backward()
                optimizer.step()
                train_loss += loss.item()

            # validation pass
            model.eval() # we have to manually switch to evaluation mode 
            val_loss = 0
            correct = 0
            total = 0
            with torch.no_grad():
                for batch_x, batch_y in val_loader:
                    outputs = model(batch_x)
                    loss = criterion(outputs.squeeze(), batch_y.float())
                    val_loss += loss.item()

                    predicted = (outputs.squeeze() > 0.5).float() # convert predicted probabilities into binary class predicitions (over 0.5 is positive)
                    total += batch_y.size(0)
                    correct += (predicted == batch_y.float()).sum().item()

            train_loss /= len(train_loader)
            val_loss /= len(val_loader)
            accuracy = correct / total

            scheduler.step(val_loss) # monitor validation loss, and if it hasn't imnproved for specificied number of epochs, we reduce learning rate 

            if epoch % 10 == 0:
                print(
                    f"epoch {epoch}: train loss={train_loss:.4f}, "
                    f"val loss={val_loss:.4f}, accuracy={accuracy:.4f}"
                )

            # save best checkpoint and check early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                torch.save(model.state_dict(), "best_model_shared_DE.pth")
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"early stopping at epoch {epoch}")
                    break

        # restore best weights before returning
        model.load_state_dict(torch.load("best_model_shared_DE.pth"))
        return model


# --- main ---

if __name__ == "__main__":

    # encode margin_status labels to 0/1
    le = LabelEncoder()
    combined_data["margin_status"] = le.fit_transform(combined_data["margin_status"])

    X = combined_data.drop(columns=["margin_status"])
    y = combined_data["margin_status"].to_numpy()

    # standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # stratified 80/20 split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )

    # oversample minority class in training set only
    smote = SMOTE(random_state=42)
    X_train, y_train = smote.fit_resample(X_train, y_train)

    # convert to tensors
    X_train_tensor = torch.FloatTensor(X_train)
    y_train_tensor = torch.LongTensor(y_train)
    X_test_tensor = torch.FloatTensor(X_test)
    y_test_tensor = torch.LongTensor(y_test)

    # build data loaders
    batch_size = 10 # data loaders basically divide up the data into small batches to feed into model slowly 
    train_loader = DataLoader(
        TensorDataset(X_train_tensor, y_train_tensor),
        batch_size=batch_size,
        shuffle=True,
    )
    test_loader = DataLoader(
        TensorDataset(X_test_tensor, y_test_tensor),
        batch_size=batch_size,
        shuffle=False,
    )

    # initialize model and print parameter count
    model = RNASeqNet(input_dim=X.shape[1])
    print(f"model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # train (test_loader used as validation; no separate val split currently)
    trained_model = train_model(model, train_loader, test_loader, epochs=100)

    # --- evaluation ---

    trained_model.eval()
    all_predictions, all_labels, all_probabilities = [], [], []

    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            outputs = trained_model(batch_x)
            probabilities = outputs.squeeze()
            predicted = (probabilities > 0.5).float()

            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(batch_y.cpu().numpy())
            all_probabilities.extend(probabilities.cpu().numpy())

    y_true = np.array(all_labels)
    y_pred = np.array(all_predictions)
    y_prob = np.array(all_probabilities)

    test_accuracy = (y_pred == y_true).mean()
    print(f"test accuracy: {test_accuracy:.4f}")

    # roc curve
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC curve (AUC = {roc_auc:.2f})")
    plt.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve — Neural Network, Shared DE Genes")
    plt.legend(loc="lower right")
    plt.savefig(RESULTS_DIR / "shared_DE_NN_roc_curve.png", dpi=300, bbox_inches="tight")
    plt.show()

    # confusion matrix and full classification report
    print("\nconfusion matrix:")
    print(confusion_matrix(y_true, y_pred))

    print("\nclassification report:")
    print(classification_report(y_true, y_pred))