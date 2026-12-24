import torch
import torch.nn as nn
import torch.nn.functional as F

class VectorQuantizer(nn.Module):

    def __init__(
        self,
        num_embeddings: int = 512,
        embedding_dim: int = 256,
        beta: float = 0.25
    ):
        super().__init__()

        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.beta = beta

        #create and initialising codebook
        self.codebook = nn.Embedding(num_embeddings, embedding_dim)
        nn.init.normal_(
        self.codebook.weight,
            mean=0.0,
            std=0.2
        )

    def forward(self, z_e: torch.Tensor):

        #flattening input from 3 to 2d
        B, T, D = z_e.shape
        z_flat = z_e.reshape(B * T, D)

        #Calculate distances
        distances = torch.cdist(z_flat, self.codebook.weight)

        #Find nearest codebook indices
        _, indices = torch.min(distances, dim=1)

        #retrieve codebook embeddings
        z_q = self.codebook(indices)

        #restore original shape
        z_q = z_q.reshape(B, T, D)
        #straight through estimator for backpropagation
        z_st = z_e + (z_q - z_e).detach()
        #Compute loss codebook and commitment for backpropagation
        codebook_loss = F.mse_loss(z_q, z_e.detach())
        commitment_loss = F.mse_loss(z_e, z_q.detach())
        loss = codebook_loss + self.beta * commitment_loss
        return z_st, indices.reshape(B, T), loss