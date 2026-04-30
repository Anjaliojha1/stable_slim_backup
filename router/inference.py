import torch
import torch.nn.functional as F
import random
from router.features import extract_features
from router.mlp_router import MLPRouter

def router_decide(
    early_logits: torch.Tensor,
    accuracy_debt: float,
    energy_deficit: float,
    router: MLPRouter,
    threshold: float = 0.5,
    device: str = "cpu",
) -> tuple[str, float]:

    feats = extract_features(early_logits.to(device))
    state = torch.tensor([[accuracy_debt, energy_deficit]], device=device)
    x     = torch.cat([feats, state], dim=1)

    with torch.no_grad():
        logit = router(x)

        # 🔥 FIX 1: better probability calibration
        p_full = float(torch.sigmoid(logit / 3).item())

    # 🔥 FIX 2: exploration
    if random.random() < 0.2:
        decision = "early"
    else:
        decision = "full" if p_full > threshold else "early"

    return decision, p_full