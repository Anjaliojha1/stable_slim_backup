# router/features.py
import torch
import torch.nn.functional as F

def extract_features(logits: torch.Tensor) -> torch.Tensor:
    """
    Args:
        logits: (1, num_classes)
    Returns:
        features: (1, 3) — [confidence, entropy, margin]
    """
    probs = F.softmax(logits, dim=1)                          # (1, C)
    confidence = probs.max(dim=1).values                      # (1,)
    entropy = -(probs * (probs + 1e-8).log()).sum(dim=1)      # (1,)
    top2 = probs.topk(2, dim=1).values                        # (1, 2)
    margin = top2[:, 0] - top2[:, 1]                          # (1,)
    return torch.stack([confidence, entropy, margin], dim=1)  # (1, 3)