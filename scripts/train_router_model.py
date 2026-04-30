import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))



import pickle

from router.dataset import RouterDataset
from router.train_router import train_router, save_router

# Load dataset
with open("router_dataset.pkl", "rb") as f:
    records = pickle.load(f)

dataset = RouterDataset(records)

# Train router
model = train_router(
    dataset,
    epochs=20,
    device="cuda"
)

# Save router
save_router(model, "models/mlp_router.pth")

print("✅ Router trained!")