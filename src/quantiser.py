import torch
import torch.nn as nn
import torch.nn.functional as F

class VectorQuantizer(nn.Module):
    """Nearest-code VQ for [B,T,D] latents, with a straight-through reconstruction gradient."""

    def __init__(
        self,
        num_embeddings: int = 512,
        embedding_dim: int = 256,
        beta: float = 0.25,
    ):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.beta = beta
        self.codebook = nn.Embedding(num_embeddings, embedding_dim)
        nn.init.normal_(self.codebook.weight, mean=0.0, std=0.2)

    def forward(self, z_e: torch.Tensor):
        """Return z_ST [B,T,D], indices [B,T], and mean codebook + beta*commitment loss."""
        B, T, D = z_e.shape
        z_flat = z_e.reshape(B * T, D)
        distances = torch.cdist(z_flat, self.codebook.weight)
        _, indices = torch.min(distances, dim=1)
        z_q = self.codebook(indices)
        z_q = z_q.reshape(B, T, D)
        z_st = z_e + (z_q - z_e).detach()
        codebook_loss = F.mse_loss(z_q, z_e.detach())
        commitment_loss = F.mse_loss(z_e, z_q.detach())
        loss = codebook_loss + self.beta * commitment_loss
        return (z_st, indices.reshape(B, T), loss)
