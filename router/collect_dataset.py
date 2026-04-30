# router/collect_dataset.py
import sys
import os

# ADD THIS (very important)
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import torch
import pickle

from router.collect import collect_router_records
from backbone.mobilenet_with_exit import MobileNetWithExit
from controller.lyapunov_controller import LyapunovController
from data.tinyimagenet import get_loaders

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("[INFO] Loading model...")
    model = MobileNetWithExit(num_classes=200).to(device)
    model.load_state_dict(torch.load("model.pth", map_location=device))
    model.eval()

    print("[INFO] Loading dataset...")
    _, val_loader = get_loaders(data_root="dataset", batch_size=1)
    val_dataset = val_loader.dataset

    print("[INFO] Initializing controller...")
    controller = LyapunovController()

    print("[INFO] Collecting router dataset...")
    records = collect_router_records(
        model=model,
        val_dataset=val_dataset,
        controller=controller,
        n=5000,   # you can increase later
        device=device
    )

    print("[INFO] Saving dataset...")
    with open("router_dataset.pkl", "wb") as f:
        pickle.dump(records, f)

    print("✅ Router dataset created successfully!")

if __name__ == "__main__":
    main()