# router/dataset.py
import torch
from torch.utils.data import Dataset

class RouterDataset(Dataset):
    """
    Collect (features, label) pairs offline from a labeled validation pass.

    Label y=1: early exit is wrong AND full model is correct → route to full.
    Label y=0: otherwise → early exit is fine.
    """
    def __init__(self, records: list[dict]):
        """
        records: list of dicts with keys:
            early_logits  : torch.Tensor (1, C)
            full_logits   : torch.Tensor (1, C)
            true_label    : int
            accuracy_debt : float
            energy_deficit: float
        """
        from router.features import extract_features

        self.X, self.y = [], []
        for r in records:
            feats = extract_features(r["early_logits"])           # (1, 3)
            debt  = torch.tensor([[r["accuracy_debt"], r["energy_deficit"]]])
            x     = torch.cat([feats, debt], dim=1).squeeze(0)   # (5,)

            early_pred = r["early_logits"].argmax(dim=1).item()
            full_pred  = r["full_logits"].argmax(dim=1).item()
            label = int(early_pred != r["true_label"] and full_pred == r["true_label"])

            self.X.append(x)
            self.y.append(torch.tensor([float(label)]))

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]