"""Forward hooks and token-weighted diagnostics; the model objective is unchanged."""
import math

import torch


class Capture:
    def __init__(self, model):
        self.stages = stages(model)
        self.handles = [model.encoder.register_forward_hook(self.encoder),
                        model.quantizer.register_forward_hook(self.quantized)]
        for i, stage in enumerate(self.stages):
            self.handles.append(stage.register_forward_hook(self.stage_hook(i)))
        self.stage_values = {}

    def encoder(self, module, inputs, output):
        self.z_e = output.detach()

    def quantized(self, module, inputs, output):
        self.z_q = output[0].detach()

    def stage_hook(self, i):
        def hook(module, inputs, output):
            self.stage_values[i] = (inputs[0].detach(), output[0].detach(), output[1].detach(), output[2].detach())
        return hook

    def close(self):
        for handle in self.handles:
            handle.remove()


def gradient_norm(module):
    gradients = [p.grad for p in module.parameters() if p.grad is not None]
    value = torch.linalg.vector_norm(torch.stack([g.norm() for g in gradients])).item() if gradients else 0.0
    if not math.isfinite(value):
        raise FloatingPointError("Non-finite gradient norm.")
    return value


def entropy(counts):
    total = sum(counts)
    return -sum((c / total) * math.log2(c / total) for c in counts if c) if total else 0.0


def stages(model):
    """Expose a single VQ or a list of residual stages without changing modules."""
    return list(model.quantizer.quantizers) if hasattr(model.quantizer, 'quantizers') else [model.quantizer]


def state_hash(module):
    """Hash named float32 state tensors for initialization controls."""
    import hashlib
    digest = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()
