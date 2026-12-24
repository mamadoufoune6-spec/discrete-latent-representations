import torch
import torch.nn as nn
import torch.nn.functional as F
from vqvae import Encoder, Decoder
from residual_quantiser import ResidualVectorQuantizer
#will follow similar structure to vqvae.py but will use residual quantiser instead of vector quantiser also used encoder and decoder from vqvae to map input text to continuous latent space representations and back to token ids

#3 codebook is the default here
class RVQVAE(nn.Module):
#add num_quantizers and beta as parameters to the RVQVAE class, which will be passed to the ResidualVectorQuantizer
    def __init__(
        self,
        vocab_size: int = 32000,
        embedding_dim: int = 256,
        hidden_dim: int = 512,
        num_embeddings: int = 512,
        num_quantizers: int = 3,
        beta: float = 0.25
    ):
        super().__init__()

        
        self.encoder = Encoder(
            vocab_size=vocab_size,
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim
        )

        
        self.quantizer = ResidualVectorQuantizer(
            num_quantizers=num_quantizers,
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
        #quantise latent representation with multiple codebooks that each approximate the residual error of the previous quantizer
        z_q, indices, vq_loss = self.quantizer(z_e)
        # Decode (B, T, D) -> (B, T, vocab_size)
        logits = self.decoder(z_q)

        # Reconstruction loss
        reconstruction_loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            x.reshape(-1)
        )
        # Total loss
        total_loss = reconstruction_loss + vq_loss
        return logits, indices, total_loss
