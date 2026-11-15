import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights


class ImageCNN(nn.Module):
    """Pretrained ResNet-18: input (batch, 1, H, W) uint8 -> 3 logits."""

    def __init__(self, n_classes=3, pretrained=True):
        super().__init__()
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        self.net = resnet18(weights=weights)
        self.net.fc = nn.Linear(self.net.fc.in_features, n_classes)  # new last layer
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        x = x.float() / 255.0
        x = x.expand(-1, 3, -1, -1)
        x = (x - self.mean) / self.std
        return self.net(x)