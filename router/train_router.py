# router/train_router.py
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from router.mlp_router import MLPRouter

def train_router(
    dataset,
    epochs: int = 20,
    lr: float = 1e-3,
    batch_size: int = 32,
    pos_weight_factor: float = 10.0,   # upweight y=1 (minority class)
    device: str = "cpu",
) -> MLPRouter:

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    model  = MLPRouter().to(device)

    # Class imbalance: y=1 is rare → boost its loss contribution
    pos_weight = torch.tensor([pos_weight_factor]).to(device)
    criterion  = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer  = torch.optim.Adam(model.parameters(), lr=lr)

    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        for X_batch, y_batch in loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            logits = model(X_batch)          # (B, 1)
            loss   = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch+1:>3}/{epochs}  loss={total_loss/len(loader):.4f}")

    return model


def save_router(model: MLPRouter, path: str = "models/mlp_router.pth"):
    import os; os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(model.state_dict(), path)
    print(f"[Router] Saved → {path}")


def load_router(path: str = "models/mlp_router.pth", device: str = "cpu") -> MLPRouter:
    model = MLPRouter().to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    model.eval()
    return model
