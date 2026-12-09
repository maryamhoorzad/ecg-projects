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

class ResBlock(nn.Module):
    """Residual block: main path + skip path, then ReLU."""

    def __init__(self, c_in, c_out, stride=2):
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv1d(c_in, c_out, kernel_size=9, stride=stride, padding=4),
            nn.BatchNorm1d(c_out), nn.ReLU(),
            nn.Conv1d(c_out, c_out, kernel_size=9, padding=4),
            nn.BatchNorm1d(c_out),
        )
        self.skip = nn.Sequential(                       # match the main path's size
            nn.Conv1d(c_in, c_out, kernel_size=1, stride=stride),
            nn.BatchNorm1d(c_out),
        )
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(self.main(x) + self.skip(x))


class ResNet1D(nn.Module):
    """Small 1D ResNet: input (batch, 12, 1000) -> 3 logits. A 'different architecture' update."""

    def __init__(self, n_classes=3):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(12, 32, kernel_size=15, stride=2, padding=7),
            nn.BatchNorm1d(32), nn.ReLU(),
        )
        self.blocks = nn.Sequential(ResBlock(32, 32), ResBlock(32, 64), ResBlock(64, 128))
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Linear(128, n_classes)

    def forward(self, x):
        x = self.blocks(self.stem(x))
        return self.classifier(self.pool(x).flatten(1))