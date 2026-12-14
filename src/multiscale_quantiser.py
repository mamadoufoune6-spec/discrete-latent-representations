import torch
import torch.nn as nn
import torch.nn.functional as F
from quantiser import VectorQuantizer

class MultiscaleResidualVectorQuantizer(nn.Module):
    """Pool the current residual, quantize, upsample, and add detached multiscale corrections."""

    def __init__(
        self,
        scales: tuple = (16, 32, 64, 128),
        num_embeddings: int = 512,
        embedding_dim: int = 256,
        beta: float = 0.25,
    ):
        super().__init__()
        if not scales or any((s <= 0 for s in scales)):
            raise ValueError('Scales must be positive')
        if any((a >= b for a, b in zip(scales, scales[1:]))):
            raise ValueError('Scales must be strictly increasing')
        self.scales = scales
        self.quantizers = nn.ModuleList([
            VectorQuantizer(
                num_embeddings=num_embeddings,
                embedding_dim=embedding_dim,
                beta=beta,
            )
            for _ in scales
        ])

    def downsample(self, x: torch.Tensor, size: int):
        """Adaptive average pooling: [B,T,D] to [B,size,D]."""
        x = x.permute(0, 2, 1)
        y = F.adaptive_avg_pool1d(x, output_size=size)
        y = y.permute(0, 2, 1)
        return y

    def upsample(self, x: torch.Tensor, size: int):
        """Nearest interpolation: [B,s,D] to [B,size,D]."""
        y = x.permute(0, 2, 1)
        z = F.interpolate(y, size=size, mode='nearest')
        return z.permute(0, 2, 1)

    def forward(self, z_e: torch.Tensor):
        """Return z_ST [B,T,D], a list of [B,s_m] indices, and summed stage mean losses."""
        B, T, D = z_e.shape
        residual = z_e
        quantized = torch.zeros_like(z_e)
        total_loss = 0.0
        all_indices = []
        for scale, quantizer in zip(self.scales, self.quantizers):
            downsampled = self.downsample(residual, scale)
            quantised, indices, vq_loss = quantizer(downsampled)
            upsampled = self.upsample(quantised, T)
            quantized = quantized + upsampled.detach()
            residual = residual - upsampled.detach()
            total_loss = total_loss + vq_loss
            all_indices.append(indices)
        z_st = z_e + (quantized - z_e).detach()
        return (z_st, all_indices, total_loss)
