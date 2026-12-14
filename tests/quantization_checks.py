"""Analytical tests of Mamadou's unmodified multiscale implementation."""
from pathlib import Path
import sys
import torch
import torch.nn.functional as F

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / 'src'))
from multiscale_quantiser import MultiscaleResidualVectorQuantizer
from ms_rvq_vae import MSRVQVAE
from tests.vq_checks import verify_math


def verify_multiscale():
    results = verify_math()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        quantizer = MultiscaleResidualVectorQuantizer((2, 4, 8), 5, 3, .25)
        z = torch.randn(2, 8, 3, requires_grad=True)
        probe = torch.arange(8.).reshape(1, 8, 1)
        assert torch.equal(quantizer.downsample(probe, 2).flatten(), torch.tensor([1.5, 5.5]))
        assert torch.equal(quantizer.upsample(torch.tensor([[[1.], [3.]]]), 8).flatten(),
                           torch.tensor([1., 1., 1., 1., 3., 3., 3., 3.]))
        stages = []
        def hook(module, inputs, output):
            stages.append((module, inputs[0], *output))
        handles = [q.register_forward_hook(hook) for q in quantizer.quantizers]
        quantized, indices, auxiliary = quantizer(z)
        assert isinstance(indices, list)
        assert [list(i.shape) for i in indices] == [[2, 2], [2, 4], [2, 8]]
        residual, accumulated = z.detach().clone(), torch.zeros_like(z)
        errors, expected_losses = [], []
        for size, (module, pooled, q_st, idx, stage_loss) in zip(quantizer.scales, stages):
            target = quantizer.downsample(residual, size)
            assert torch.allclose(pooled, target, atol=1e-6)
            lookup = module.codebook(idx)
            assert torch.equal(idx, torch.cdist(target.reshape(-1, 3), module.codebook.weight).argmin(-1).reshape(2, size))
            assert torch.allclose(lookup, q_st, atol=1e-6)
            correction = quantizer.upsample(lookup.detach(), 8)
            before = residual.square().mean().item()
            residual = residual - correction
            accumulated = accumulated + correction
            errors.append({'scale': size, 'before': before, 'after': residual.square().mean().item()})
            expected_losses.append(F.mse_loss(lookup, pooled.detach()) + .25 * F.mse_loss(pooled, lookup.detach()))
        assert torch.allclose(quantized, accumulated, atol=1e-6)
        assert torch.allclose(auxiliary, sum(expected_losses))
        cotangent = torch.randn_like(z)
        (quantized * cotangent).sum().backward(retain_graph=True)
        assert torch.equal(z.grad, cotangent), 'Global STE must deliver one identity gradient'
        assert all(q.codebook.weight.grad is None for q in quantizer.quantizers)
        expected_encoder = torch.zeros_like(z)
        for module, pooled, _, idx, _ in stages:
            commitment = module.beta * F.mse_loss(pooled, module.codebook(idx).detach())
            expected_encoder += torch.autograd.grad(commitment, z, retain_graph=True)[0]
        actual_encoder = torch.autograd.grad(auxiliary, z, retain_graph=True)[0]
        assert torch.allclose(actual_encoder, expected_encoder, atol=1e-7)
        code_norms = []
        for module, _, _, _, stage_loss in stages:
            full = torch.autograd.grad(auxiliary, module.codebook.weight, retain_graph=True)[0]
            own = torch.autograd.grad(stage_loss, module.codebook.weight, retain_graph=True)[0]
            assert torch.allclose(full, own, atol=1e-7)
            assert full.norm() > 0
            code_norms.append(full.norm().item())
        for handle in handles:
            handle.remove()
        model = MSRVQVAE(17, 3, 8, 5, (2, 4, 8))
        x = torch.randint(0, 17, (2, 8))
        logits, codes, loss = model(x)
        code_only = sum(model.quantizer.upsample(q.codebook(i), 8)
                        for q, i in zip(model.quantizer.quantizers, codes))
        assert torch.allclose(model.decoder(code_only), logits, atol=1e-6)
        # Serializing variable-length indices must preserve each scale independently.
        restored = [torch.tensor(i.tolist()) for i in codes]
        assert all(torch.equal(a, b) for a, b in zip(codes, restored))
    results.update(multiscale_pooling_and_nearest_upsampling=True,
                   current_residual_not_original_input=True, variable_length_index_roundtrip=True,
                   multiscale_single_global_ste_identity=True, no_reconstruction_codebook_gradient=True,
                   own_stage_codebook_gradient_only=True, pooled_commitment_gradient_routing=True,
                   discrete_indices_only_decoding=True,
                   residual_errors_measured_without_monotonicity_assumption=errors,
                   codebook_gradient_norms=code_norms)
    return results


if __name__ == '__main__':
    import json
    torch.set_num_threads(4)
    print(json.dumps(verify_multiscale(), indent=2))
