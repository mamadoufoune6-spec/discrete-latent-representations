import torch
import torch.nn as nn
import torch.nn.functional as F
from rvq_vae import Encoder, Decoder
from multiscale_quantiser import MultiscaleResidualVectorQuantizer

class MSRVQVAE(nn.Module):
    """Multiscale residual text autoencoder with separate codebooks and shared tokenwise MLPs."""

    def __init__(
        self,
        vocab_size: int = 32000,
        embedding_dim: int = 256,
        hidden_dim: int = 512,
        num_embeddings: int = 512,
        scales: tuple = (16, 32, 64, 128),
        beta: float = 0.25,
    ):
        super().__init__()
        self.scales = scales
        self.encoder = Encoder(
            vocab_size=vocab_size,
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim,
        )
        self.quantizer = MultiscaleResidualVectorQuantizer(
            scales=scales,
            num_embeddings=num_embeddings,
            embedding_dim=embedding_dim,
            beta=beta,
        )
        self.decoder = Decoder(
            vocab_size=vocab_size,
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim,
        )

    def forward(self, x: torch.Tensor):
        """Reconstruct X; return logits [B,T,V], discrete indices, and CE + quantization loss."""
        if x.size(1) != self.scales[-1]:
            raise ValueError('Input length must match the finest scale')
        z_e = self.encoder(x)
        z_q, indices, vq_loss = self.quantizer(z_e)
        logits = self.decoder(z_q)
        reconstruction_loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), x.reshape(-1))
        total_loss = reconstruction_loss + vq_loss
        return (logits, indices, total_loss)
