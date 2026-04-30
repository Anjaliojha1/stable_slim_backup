import torch
import pickle

from router.collect import collect_router_records
from backbone.mobilenet_with_exit import MobileNetWithExit
from controller.lyapunov_controller import LyapunovController
from data.tinyimagenet import get_loaders

device = "cuda" if torch.cuda.is_available() else "cpu"

# Load trained backbone
model = MobileNetWithExit(num_classes=200).to(device)
model.load_state_dict(torch.load("model.pth", map_location=device))

# Load data
_, val_loader = get_loaders(data_root="dataset", batch_size=1)
val_dataset = val_loader.dataset

# Controller
controller = LyapunovController()

# Collect records
records = collect_router_records(
    model=model,
    val_dataset=val_dataset,
    controller=controller,
    n=1000,
    device=device
)

# Save dataset
with open("router_dataset.pkl", "wb") as f:
    pickle.dump(records, f)

print("✅ Router dataset created!")