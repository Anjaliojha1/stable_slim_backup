# router/mlp_router.py
import torch
import torch.nn as nn

class MLPRouter(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(5, 16),
            nn.LeakyReLU(0.1),
            nn.Linear(16, 8),
            nn.LeakyReLU(0.1),
            nn.Linear(8, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, 5) → logit (B, 1). Apply sigmoid externally or use BCEWithLogitsLoss."""
        return self.net(x)