import torch
import torch.nn as nn
import torch.nn.functional as F
from residual_quantiser import ResidualVectorQuantizer

class Encoder(nn.Module):
    """Tokenwise embedding/MLP: IDs [B,T] to non-affine-normalized latents [B,T,D]."""

    def __init__(
        self,
        vocab_size: int = 32000,
        embedding_dim: int = 256,
        hidden_dim: int = 512,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.network = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embedding_dim),
            nn.LayerNorm(embedding_dim, elementwise_affine=False),
        )

    def forward(self, x: torch.Tensor):
        """Tokenwise embedding/MLP: IDs [B,T] to non-affine-normalized latents [B,T,D]."""
        embedded = self.embedding(x)
        encoded = self.network(embedded)
        return encoded

class Decoder(nn.Module):
    """Tokenwise MLP mapping [B,T,D] quantized vectors to vocabulary logits [B,T,V]."""

    def __init__(
        self,
        vocab_size: int = 32000,
        embedding_dim: int = 256,
        hidden_dim: int = 512,
    ):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, vocab_size),
        )

    def forward(self, z_q: torch.Tensor):
        """Tokenwise MLP mapping [B,T,D] quantized vectors to vocabulary logits [B,T,V]."""
        return self.network(z_q)

class RVQVAE(nn.Module):
    """Residual-quantized tokenwise autoencoder; targets are input IDs, not next-token IDs."""

    def __init__(
        self,
        vocab_size: int = 32000,
        embedding_dim: int = 256,
        hidden_dim: int = 512,
        num_embeddings: int = 512,
        num_quantizers: int = 3,
        beta: float = 0.25,
    ):
        super().__init__()
        self.encoder = Encoder(
            vocab_size=vocab_size,
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim,
        )
        self.quantizer = ResidualVectorQuantizer(
            num_quantizers=num_quantizers,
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
        z_e = self.encoder(x)
        z_q, indices, vq_loss = self.quantizer(z_e)
        logits = self.decoder(z_q)
        reconstruction_loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), x.reshape(-1))
        total_loss = reconstruction_loss + vq_loss
        return (logits, indices, total_loss)
