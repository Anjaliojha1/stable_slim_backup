# router/collect.py
import torch
from backbone.mobilenet_with_exit import MobileNetWithExit
from controller.lyapunov_controller import LyapunovController

def collect_router_records(model, val_dataset, controller, n: int, device) -> list[dict]:
    """Run full inference pass, storing logits + controller state per sample."""
    import torch.nn.functional as F
    records = []
    model.eval()
    for i in range(n):
        image, true_label = val_dataset[i]
        image = image.unsqueeze(0).to(device)
        state = controller.get_state()
        with torch.no_grad():
            early_logits = model.forward_to_exit(image)
            full_logits  = model.forward_full(image)
        records.append({
            "early_logits"  : early_logits.cpu(),
            "full_logits"   : full_logits.cpu(),
            "true_label"    : true_label,
            "accuracy_debt" : state["accuracy_debt"],
            "energy_deficit": state["energy_deficit"],
        })
        early_pred = early_logits.argmax(dim=1).item()
        controller.update(correct=(early_pred == true_label), used_full=False)
    return records