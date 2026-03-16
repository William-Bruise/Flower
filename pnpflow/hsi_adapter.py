import torch
import torch.nn as nn


class HyperspectralFlowAdapter(nn.Module):
    """Map RGB flow output -> eigen-image features -> hyperspectral channels."""

    def __init__(self, fm_out_channels=3, eigen_channels=16, hsi_channels=31):
        super().__init__()
        self.to_eigen = nn.Sequential(
            nn.Conv2d(fm_out_channels, eigen_channels, kernel_size=1, bias=True),
            nn.SiLU(),
        )
        self.to_hsi = nn.Conv2d(eigen_channels, hsi_channels, kernel_size=1, bias=True)

    def forward(self, x):
        eigen = self.to_eigen(x)
        out = self.to_hsi(eigen)
        return out, eigen


def freeze_module(module):
    for p in module.parameters():
        p.requires_grad = False
