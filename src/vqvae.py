import torch
import torch.nn as nn
import torch.nn.functional as F

from quantiser import VectorQuantizer

#maps input text to cont latent space representations
class Encoder(nn.Module):

    def __init__(
        self,
        vocab_size: int = 32000,
        embedding_dim: int = 256,
        hidden_dim: int = 512
    ):
        super().__init__()
        #map token id to embedding vector thts learnt during training
        self.embedding = nn.Embedding(
            vocab_size, embedding_dim
        )

        #transform embedigns to latent space representations, using a feedforward network with GELU activation and layer norm
        self.network = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embedding_dim),
            nn.LayerNorm(
            embedding_dim,
            elementwise_affine=False
        )
)
    def forward(self, x: torch.Tensor):
        #Implement the forward (B, T) -> (B, T, D) 
    
        embedded = self.embedding(x)
        encoded = self.network(embedded)
        return encoded



#recon latent space representations back to token ids 
class Decoder(nn.Module):

    def __init__(
        self,
        vocab_size: int = 32000,
        embedding_dim: int = 256,
        hidden_dim: int = 512
    ):
        super().__init__()

        #Initialise the decoder network
        self.network = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, vocab_size)
        )

    def forward(self, z_q: torch.Tensor):
        return self.network(z_q)


class VQVAE(nn.Module):

    def __init__(
        self,
        vocab_size: int = 32000,
        embedding_dim: int = 256,
        hidden_dim: int = 512,
        num_embeddings: int = 512,
        beta: float = 0.25
    ):
        super().__init__()

        
        self.encoder = Encoder(
            vocab_size=vocab_size,
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim
        )

        
        self.quantizer = VectorQuantizer(
            num_embeddings=num_embeddings,
            embedding_dim=embedding_dim,
            beta=beta
        )

        #projecting quantized latent space representations back to logits over the vocabulary for recon
        self.decoder = Decoder(
            vocab_size=vocab_size,
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim
        )

    def forward(self, x: torch.Tensor):

        #encode(B, T) -> (B, T, D)
        z_e = self.encoder(x)
        #quantises which maps cont vector to nearest codebook emb 
        z_q, indices, vq_loss = self.quantizer(z_e)
        # Decode (B, T, D) -> (B, T, vocab_size)
        logits = self.decoder(z_q)
        reconstruction_loss = F.cross_entropy(
            logits.view(-1, logits.size(-1)),
            x.reshape(-1),
            reduction='mean'
        )   
        #calculate total loss as sum of vq loss and reconstruction loss for backpropagation
        total_loss = vq_loss + reconstruction_loss
        return logits,indices, total_loss

