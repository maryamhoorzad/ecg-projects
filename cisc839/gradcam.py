import torch
import torch.nn.functional as F


class GradCAM:
    """Grad-CAM on the last conv block (layer4) of ImageCNN."""

    def __init__(self, model):
        self.model = model.eval()
        self.acts, self.grads = None, None
        layer = model.net.layer4
        layer.register_forward_hook(self._save_acts)
        layer.register_full_backward_hook(self._save_grads)

    def _save_acts(self, module, inputs, output):
        self.acts = output                      # (B, 512, h, w) feature maps

    def _save_grads(self, module, grad_in, grad_out):
        self.grads = grad_out[0]                # (B, 512, h, w) their gradients

    def __call__(self, x, cls):
        """x: (B, 1, H, W) uint8 on device; cls: (B,) target class -> heat (B, H, W) in 0..1."""
        self.model.zero_grad()
        logits = self.model(x)
        logits.gather(1, cls.view(-1, 1)).sum().backward()
        weights = self.grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.acts).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam[:, None], size=x.shape[-2:], mode='bilinear',
                            align_corners=False)[:, 0]
        cam = cam / (cam.amax(dim=(1, 2), keepdim=True) + 1e-8)
        return cam.detach().cpu().numpy()