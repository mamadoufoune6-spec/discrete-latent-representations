import torch
import torch.nn as nn

from quantiser import VectorQuantizer


class ResidualVectorQuantizer(nn.Module):

    def __init__(
        self,
        num_quantizers: int = 3,
        num_embeddings: int = 512,
        embedding_dim: int = 256,
        beta: float = 0.25
    ):
        super().__init__()

        if num_quantizers < 1:
            raise ValueError("At least one quantizer is required")

        self.num_quantizers = num_quantizers
        #create 3 indpdt vector quanizers (as i defined num_quantizers at 3) with same embedding dim and num embeddings
        self.quantizers = nn.ModuleList([
            VectorQuantizer(
                num_embeddings=num_embeddings,
                embedding_dim=embedding_dim,
                beta=beta
            )
            for _ in range(num_quantizers)
        ])

    def forward(self, z_e: torch.Tensor):
        #initially contains enc output, then will be updated with residuals after each quantizer
        residual = z_e
        quantized = torch.zeros_like(z_e)
        #starts 0 then adds vq loss from each quantizer to get total loss for backpropagation
        total_loss = 0.0
        #holds coebook indices from each quantizer, will be stacked at the end to get final indices
        all_indices = []

        for quantizer in self.quantizers:

            q, indices, vq_loss = quantizer(residual)
            #detach stops later quantiser steps flowing through the earlier quantizer, so each quantizer is trained independently
            quantized = quantized + q.detach()
            residual = residual - q.detach()

            total_loss = total_loss + vq_loss
            all_indices.append(indices)
        #straight through estimator for backpropagation. this works because the gradient of z_st w.r.t. z_e is 1, so the gradient of the loss w.r.t. z_e is the same as the gradient of the loss w.r.t. z_st.
        z_st = z_e + (quantized - z_e).detach()
        indices = torch.stack(all_indices, dim=-1)

        return z_st, indices, total_loss