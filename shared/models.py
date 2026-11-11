import torch.nn as nn


def block(c_in, c_out):
    """Conv -> BatchNorm -> ReLU."""
    return nn.Sequential(
        nn.Conv1d(c_in, c_out, kernel_size=7, padding=3),
        nn.BatchNorm1d(c_out),
        nn.ReLU(),
    )


class ECGCNN(nn.Module):
    """Small 1D CNN: input (batch, 12, 1000) -> 3 logits."""

    def __init__(self, n_classes=3):
        super().__init__()
        self.features = nn.Sequential(
            block(12, 32), nn.MaxPool1d(2),
            block(32, 64), nn.MaxPool1d(2),   # TODO 1
            block(64, 128),                    # TODO 2
            nn.AdaptiveAvgPool1d(1),          # average over time
        )
        self.classifier = nn.Linear(128, n_classes)   # TODO 3

    def forward(self, x): 
        x = self.features(x)        # (batch, 128, 1)
        x = x.flatten(1)            # (batch, 128)
        return self.classifier(x)   # (batch, 3) logits