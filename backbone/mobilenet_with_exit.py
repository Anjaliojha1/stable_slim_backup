"""
backbone/mobilenet_with_exit.py
--------------------------------
MobileNetV2 backbone with one early exit classifier.

Architecture:
  - MobileNetV2 (pretrained=False, 200 classes for TinyImageNet)
  - Early exit tapped from features[6]
  - Final classifier at the end of the full network
"""

import torch
import torch.nn as nn
from torchvision import models


class MobileNetWithExit(nn.Module):
    def __init__(self, num_classes: int = 200):
        super().__init__()

        # ── Load MobileNetV2 backbone (no pretrained weights) ──────────────
        base = models.mobilenet_v2(weights="IMAGENET1K_V1")

        # Replace the final classifier to output 200 classes (TinyImageNet)
        base.classifier = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(base.last_channel, num_classes),
        )

        # ── Split backbone into two segments ───────────────────────────────
        # Segment 1: features[0..6]  → used for early exit
        # Segment 2: features[7..]  → rest of the network
        self.early_features = base.features[:7]   # up to and including features[6]
        self.late_features  = base.features[7:]   # everything after features[6]
        self.pool = nn.AdaptiveAvgPool2d((1, 1))        # AdaptiveAvgPool2d(1,1)
        self.classifier     = base.classifier      # final 200-class head

        # ── Early exit head ────────────────────────────────────────────────
        # features[6] outputs 32 channels on 64x64 input
        # We pool → flatten → linear to get 200 class logits
        self.exit_pool = nn.AdaptiveAvgPool2d(1)
        self.exit_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes),
        )

    # ── Full forward pass ──────────────────────────────────────────────────
    def forward(self, x):
        """
        Returns both early-exit logits and final logits.
        Used during training so both heads can be supervised.
        """
        # Pass through early segment
        x_early = self.early_features(x)              # shape: (B, 32, H, W)

        # Early exit branch
        early_pooled     = self.exit_pool(x_early)    # (B, 32, 1, 1)
        early_exit_logits = self.exit_head(early_pooled)  # (B, 200)

        # Continue through the rest of the network
        x_late = self.late_features(x_early)          # (B, 1280, H', W')
        x_late = self.pool(x_late)                    # (B, 1280, 1, 1)
        x_late = torch.flatten(x_late, 1)             # (B, 1280)
        final_logits = self.classifier(x_late)        # (B, 200)

        return early_exit_logits, final_logits

    # ── Inference helper: run ONLY up to the early exit ───────────────────
    def forward_to_exit(self, x):
        """
        Runs only the early segment. Fast path for simple inputs.
        Returns early exit logits.
        """
        x_early = self.early_features(x)
        pooled  = self.exit_pool(x_early)
        return self.exit_head(pooled)

    # ── Inference helper: run the FULL network ────────────────────────────
    def forward_full(self, x):
        """
        Runs the complete network. Used for hard/uncertain inputs.
        Returns final logits.
        """
        x_early = self.early_features(x)
        x_late  = self.late_features(x_early)
        x_late  = self.pool(x_late)
        x_late  = torch.flatten(x_late, 1)
        return self.classifier(x_late)
