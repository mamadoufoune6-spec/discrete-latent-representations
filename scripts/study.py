"""Shared controlled training, quantization adapters and frozen diagnostics."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
from time import perf_counter, time
from datetime import datetime, timezone

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tokenizers import Tokenizer

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / 'src'))
from corpus import DATASET_PATH, load_split
from ms_rvq_vae import MSRVQVAE
from rvq_vae import RVQVAE
from vqvae import VQVAE
from diagnostics import state_hash, stages
from diagnostics import Capture, gradient_norm, entropy

CORE = ['quantiser.py','vqvae.py','residual_quantiser.py','rvq_vae.py', 'multiscale_quantiser.py','ms_rvq_vae.py','corpus.py','diagnostics.py','train_vqvae.py']
PRIMARY = {'MS-1': [16, 32, 64, 128], 'MS-2': [16, 32, 128],
           'MS-3': [8, 16, 32, 128], 'MS-4': [16, 64, 128], 'MS-5': [8, 128]}


def save(path, value):
    # Only experiment-owned metadata is replaced; original artifacts are read-only.
    temporary = path.with_suffix(path.suffix + '.pending')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def event(root, kind, **details):
    item = dict(utc=datetime.now(timezone.utc).isoformat(), event=kind, **details)
    with (root / 'events.jsonl').open('a', encoding='utf-8') as handle:
        handle.write(json.dumps(item, allow_nan=False) + '\n')
    print(json.dumps(item), flush=True)


def definition(name, **updates):
    value = dict(name=name, family='ms', scales=PRIMARY.get(name, [16, 32, 128]),
                 seed=42, beta=.25, weighting='sum', initialization='gaussian',
                 codebook_size=512, epochs=3)
    value.update(updates)
    return value


def source_control(root):
    source = root / 'source'
    source.mkdir(exist_ok=True)
    hashes = {name: sha(PROJECT / 'src' / name) for name in CORE}
    for name in CORE:
        target = source / name
        if target.exists():
            assert sha(target) == hashes[name], 'Source changed during study: ' + name
        else:
            shutil.copy2(PROJECT / 'src' / name, target)
    for name in ('study.py',):
        shutil.copy2(Path(__file__).parent / name, source / name)
    save(root / 'source_hashes.json', hashes)
    return hashes


def prepare(root, cap=0, validation_cap=0):
    tokenizer_path = PROJECT / 'artifacts/tokenizer_fast_32000.json'
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    info, windows = {}, {}
    for split, limit in (('train', cap), ('validation', validation_cap)):
        if not DATASET_PATH.with_name(f'wikitext-{split}.arrow').exists():
            raise FileNotFoundError('Existing Arrow cache required; no download attempted.')
        text = '\n'.join(load_split(split)['text'])
        ids = torch.tensor(tokenizer.encode(text).ids, dtype=torch.long)
        selected = ids[:limit] if limit else ids
        usable = len(selected) // 128 * 128
        if usable == 0:
            raise ValueError('Insufficient tokens for a 128-token window')
        windows[split] = selected[:usable].reshape(-1, 128)
        info[split] = dict(full_tokens=len(ids), requested_token_cap=limit, tokens=usable,
                           omitted_tail_tokens=len(selected)-usable, sequences=len(windows[split]),
                           text_sha256=hashlib.sha256(text.encode()).hexdigest(),
                           selected_ids_sha256=hashlib.sha256(windows[split].numpy().tobytes()).hexdigest())
    counts = torch.bincount(windows['train'].reshape(-1), minlength=32000)
    metadata = dict(splits=info, tokenizer_sha256=sha(tokenizer_path), test_loaded=False)
    save(root / 'data.json', metadata)
    if not (root / 'tokenizer.json').exists():
        shutil.copy2(tokenizer_path, root / 'tokenizer.json')
    return tokenizer, windows, counts, metadata


def orders_for(seed, n, epochs):
    generator = torch.Generator().manual_seed(seed + 1)
    orders = [torch.randperm(n, generator=generator) for _ in range(epochs)]
    hashes = [hashlib.sha256(o.numpy().tobytes()).hexdigest() for o in orders]
    return orders, hashes


def make_model(config):
    kwargs = dict(vocab_size=32000, embedding_dim=config.get('embedding_dim',256), hidden_dim=config.get('hidden_dim',512),
                  num_embeddings=config['codebook_size'], beta=config['beta'])
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(config['seed'])
        # Reproduce historical encoder/decoder RNG consumption exactly.
        base = RVQVAE(vocab_size=32000, embedding_dim=config.get('embedding_dim',256), hidden_dim=config.get('hidden_dim',512),
                      num_embeddings=512, num_quantizers=1, beta=.25)
        if config['family'] == 'ms':
            model = MSRVQVAE(**kwargs, scales=tuple(config['scales']))
        elif config['family']=='vq':
            model = VQVAE(**kwargs)
        else:
            model = RVQVAE(**kwargs, num_quantizers=len(config['scales']))
        model.encoder.load_state_dict(base.encoder.state_dict())
        model.decoder.load_state_dict(base.decoder.state_dict())
        del base
        for i, quantizer in enumerate(stages(model)):
            generator = torch.Generator().manual_seed(config['seed'] + 1000 + i)
            std = .2
            if config['initialization'] == 'scaled_gaussian':
                std *= math.sqrt(config['scales'][i] / 128)
            with torch.no_grad():
                quantizer.codebook.weight.normal_(0, std, generator=generator)
    return model


class LossWeighting:
    """Explicit experiment adapter: weight existing stage losses, never change Q."""
    def __init__(self, model, mode):
        scales = getattr(model, 'scales', [128] * len(stages(model)))
        if mode == 'sum':
            self.weights = [1.] * len(scales)
        elif mode == 'mean':
            self.weights = [1. / len(scales)] * len(scales)
        elif mode == 'positions':
            self.weights = [s / sum(scales) for s in scales]
        else:
            raise ValueError(mode)
        self.losses, self.handles = {}, []
        for i, stage in enumerate(stages(model)):
            def capture(module, inputs, output, index=i):
                self.losses[index] = output[2]
            self.handles.append(stage.register_forward_hook(capture))
        def replace(module, inputs, output):
            loss = sum(w * self.losses[i] for i, w in enumerate(self.weights))
            return output[0], output[1], loss
        self.handles.append(model.quantizer.register_forward_hook(replace))

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.losses.clear()


@torch.no_grad()
def initialize_from_data(model, config, windows, device):
    if config['initialization'] not in ('sampled', 'kmeans'):
        return []
    # Training-only fixed calibration prefix; no decoder/logits needed.
    latent = model.encoder(windows[:256].to(device))
    residual, records = latent.clone(), []
    for i, (scale, stage) in enumerate(zip(config['scales'], stages(model))):
        pooled = model.quantizer.downsample(residual, scale) if config['family'] == 'ms' else residual
        points = pooled.reshape(-1, pooled.size(-1))
        generator = torch.Generator(device=device).manual_seed(config['seed'] + 1000 + i)
        if len(points) > 8192:
            points = points[torch.randperm(len(points), generator=generator, device=device)[:8192]]
        k = config['codebook_size']
        if len(points) >= k:
            centers = points[torch.randperm(len(points), generator=generator, device=device)[:k]].clone()
        else:
            centers = points[torch.randint(len(points), (k,), generator=generator, device=device)].clone()
        if config['initialization'] == 'kmeans':
            for _ in range(10):
                assigned = torch.cdist(points, centers).argmin(-1)
                sums = torch.zeros_like(centers).index_add_(0, assigned, points)
                sizes = torch.bincount(assigned, minlength=k)
                active = sizes > 0
                centers[active] = sums[active] / sizes[active, None]
        stage.codebook.weight.copy_(centers)
        q, _, _ = stage(pooled)
        correction = model.quantizer.upsample(q, 128) if config['family'] == 'ms' else q
        residual -= correction
        records.append(dict(scale=scale, calibration_sequences=min(256, len(windows)),
                            sampled_positions=len(points), distinct_centers=len(torch.unique(centers, dim=0)),
                            selected_center_rms=centers.square().mean().sqrt().item()))
    return records


def as_list(indices):
    return indices if isinstance(indices,list) else ([indices] if indices.ndim==2 else list(indices.unbind(-1)))


@torch.no_grad()
def code_vectors(model, indices, length=128):
    parts = []
    for stage, index in zip(stages(model), as_list(indices)):
        q = stage.codebook(index)
        parts.append(model.quantizer.upsample(q, length) if isinstance(model, MSRVQVAE) else q)
    return parts


class Meter:
    def __init__(self, config, frequencies, device):
        self.config, self.frequencies = config, frequencies
        self.sums, self.stage_sums = Counter(), [Counter() for _ in config['scales']]
        self.counts = [torch.zeros(config['codebook_size'], dtype=torch.long, device=device) for _ in config['scales']]
        self.groups = {name: Counter() for name in ('unseen', '1-9', '10-99', '100-999', '1000+')}
        self.tokens = self.sequences = 0

    @torch.no_grad()
    def add(self, model, capture, x, logits, indices, loss, weights, detailed=True):
        n, b = x.numel(), len(x)
        ce = F.cross_entropy(logits.detach().reshape(-1, 32000), x.reshape(-1), reduction='none')
        correct = logits.detach().argmax(-1).eq(x)
        if not torch.isfinite(loss) or not torch.isfinite(ce).all():
            raise FloatingPointError('Non-finite loss')
        result = dict(loss=loss.item(), reconstruction_ce=ce.mean().item(),
                      accuracy=correct.float().mean().item())
        self.tokens += n
        self.sequences += b
        for key, value in result.items():
            self.sums[key] += value * n
        self.sums['exact_correct'] += correct.all(-1).sum().item()
        if not detailed:
            return result
        self.sums['encoder_ms'] += capture.z_e.square().mean().item() * n
        self.sums['quantized_ms'] += capture.z_q.square().mean().item() * n
        residual = capture.z_e.clone()
        stage_rows, quantization_loss = [], 0.
        for i, (stage, index, scale, weight) in enumerate(zip(stages(model), as_list(indices), self.config['scales'], weights)):
            pooled, q_st, _, stage_loss = capture.stage_values[i]
            lookup = stage.codebook(index)
            correction = model.quantizer.upsample(q_st, 128) if self.config['family'] == 'ms' else q_st
            mse = F.mse_loss(lookup, pooled).item()
            row = dict(codebook_loss=mse, commitment_loss=mse, weighted_commitment_loss=stage.beta * mse,
                       raw_quantization_loss=stage_loss.item(), objective_weight=weight,
                       quantization_loss=weight * stage_loss.item(),
                       pooled_residual_mse=pooled.square().mean().item(),
                       residual_before_mse=residual.square().mean().item(),
                       residual_after_mse=(residual-correction).square().mean().item(),
                       codebook_ms=stage.codebook.weight.square().mean().item(),
                       selected_ms=lookup.square().mean().item())
            residual -= correction
            quantization_loss += row['quantization_loss']
            for key, value in row.items():
                self.stage_sums[i][key] += value * n
            self.counts[i] += torch.bincount(index.flatten(), minlength=self.config['codebook_size'])
            stage_rows.append(row)
        assert math.isclose(loss.item(), result['reconstruction_ce'] + quantization_loss, rel_tol=2e-5, abs_tol=2e-5)
        self.sums['quantization_loss'] += quantization_loss * n
        f = self.frequencies[x.flatten()]
        masks = (f == 0, (f > 0) & (f < 10), (f >= 10) & (f < 100), (f >= 100) & (f < 1000), f >= 1000)
        for (name, total), mask in zip(self.groups.items(), masks):
            total['tokens'] += mask.sum().item()
            total['correct'] += correct.flatten()[mask].sum().item()
            total['ce_sum'] += ce[mask].sum().item()
        result.update(quantization_loss=quantization_loss, stages=stage_rows)
        return result

    def summary(self, detailed=True):
        result = {k: v / self.tokens for k, v in self.sums.items() if k not in ('exact_correct', 'encoder_ms', 'quantized_ms')}
        result.update(tokens=self.tokens, sequences=self.sequences,
                      exact_sequence_accuracy=self.sums['exact_correct'] / self.sequences,
                      reconstruction_perplexity=math.exp(result['reconstruction_ce']))
        if not detailed:
            return result
        result.update(encoder_rms=math.sqrt(self.sums['encoder_ms'] / self.tokens),
                      quantized_rms=math.sqrt(self.sums['quantized_ms'] / self.tokens))
        result['stages'] = []
        entropy_rate = 0.
        for scale, sums, counts in zip(self.config['scales'], self.stage_sums, self.counts):
            counts = counts.cpu().tolist()
            expected = self.sequences * scale
            assert sum(counts) == expected, 'Variable-length code accounting failed'
            h = entropy(counts)
            stage = {k: v / self.tokens for k, v in sums.items()}
            stage.update(scale=scale, assignment_counts=counts, assignment_total=sum(counts),
                         active_codes=sum(c > 0 for c in counts), unused_codes=sum(c == 0 for c in counts),
                         entropy_bits_per_code=h, assignment_perplexity=2 ** h,
                         selected_code_rms=math.sqrt(stage.pop('selected_ms')),
                         codebook_rms=math.sqrt(stage.pop('codebook_ms')))
            result['stages'].append(stage)
            entropy_rate += scale / 128 * h
        result['marginal_entropy_estimate_bits_per_token'] = entropy_rate
        result['frequency_groups'] = {}
        for name, total in self.groups.items():
            n = total['tokens']
            ce = total['ce_sum'] / n if n else None
            result['frequency_groups'][name] = dict(tokens=n, accuracy=total['correct'] / n if n else None,
                                                   reconstruction_ce=ce, reconstruction_perplexity=math.exp(ce) if ce is not None else None)
        unseen = self.groups['unseen']
        seen_n = self.tokens - unseen['tokens']
        seen_correct = sum(t['correct'] for key, t in self.groups.items() if key != 'unseen')
        result['seen_accuracy'] = seen_correct / seen_n if seen_n else None
        result['unseen_accuracy'] = unseen['correct'] / unseen['tokens'] if unseen['tokens'] else None
        return result


@torch.no_grad()
def evaluate(model, capture, windows, frequencies, config, weights, device):
    model.eval()
    meter = Meter(config, frequencies, device)
    if device.type == 'cuda':
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    for x in DataLoader(windows, batch_size=8, shuffle=False):
        x = x.to(device)
        logits, indices, loss = model(x)
        meter.add(model, capture, x, logits, indices, loss, weights)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    result = meter.summary()
    result.update(seconds=perf_counter()-start, phase='frozen_end_of_epoch',
                  peak_gpu_memory_bytes=torch.cuda.max_memory_allocated() if device.type == 'cuda' else None)
    return result


def budget(root):
    record = json.loads((root / 'budget.json').read_text())
    if record['deadline_unix'] is not None and time() >= record['deadline_unix']:
        raise TimeoutError('Approved total GPU wall-time budget reached')


def run_arm(root, config, windows, frequencies, hashes, data, device):
    budget(root)
    arm = root / config['name']
    arm.mkdir(exist_ok=False)
    save(arm / 'config.json', config)
    start = perf_counter()
    model = make_model(config)
    initial = dict(encoder_sha256=state_hash(model.encoder), decoder_sha256=state_hash(model.decoder),
                   codebooks_sha256=[state_hash(q) for q in stages(model)])
    model.to(device)
    calibration = initialize_from_data(model, config, windows['train'], device)
    initial.update(calibration=calibration, after_calibration_sha256=[state_hash(q) for q in stages(model)])
    save(arm / 'initialization.json', initial)
    weighting = LossWeighting(model, config['weighting'])
    capture = Capture(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=.01, betas=(.9, .999), eps=1e-8)
    orders, order_hashes = orders_for(config['seed'], len(windows['train']), config['epochs'])
    save(arm / 'batch_orders.json', dict(seed=config['seed']+1, epoch_order_sha256=order_hashes))
    # Full-size smoke before any optimizer update, including actual ragged indices.
    x = windows['train'][:8].to(device)
    logits, indices, loss = model(x)
    assert list(logits.shape) == [len(x), 128, 32000]
    assert [list(i.shape) for i in as_list(indices)] == [[len(x), scale] for scale in config['scales']]
    loss.backward()
    smoke_gradients = dict(encoder=gradient_norm(model.encoder), decoder=gradient_norm(model.decoder),
                           codebooks=[gradient_norm(q) for q in stages(model)])
    assert smoke_gradients['encoder'] > 0 and smoke_gradients['decoder'] > 0
    assert all(g > 0 for g in smoke_gradients['codebooks'])
    save(arm / 'smoke.json', dict(passed=True, gradient_norms=smoke_gradients,
                                 index_shapes=[list(i.shape) for i in as_list(indices)]))
    optimizer.zero_grad(set_to_none=True)
    best, history, step, selected = float('inf'), [], 0, None
    event(root, 'arm_started', name=config['name'], config=config)
    frequencies = frequencies.to(device)
    with (arm / 'steps.jsonl').open('x', encoding='utf-8') as handle:
        for epoch, order in enumerate(orders, 1):
            model.train()
            online = Meter(config, frequencies, device)
            if device.type == 'cuda':
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            begin = perf_counter()
            for x in DataLoader(windows['train'][order], batch_size=8, shuffle=False):
                budget(root)
                x = x.to(device)
                optimizer.zero_grad(set_to_none=True)
                logits, indices, loss = model(x)
                # Detailed online diagnostics every 25 steps; CE/accuracy cover all.
                observation = online.add(model, capture, x, logits, indices, loss, weighting.weights, detailed=False)
                loss.backward()
                norms = [gradient_norm(model.encoder), gradient_norm(model.decoder),
                         *[gradient_norm(q) for q in stages(model)]]
                step += 1
                observation.update(epoch=epoch, step=step, phase='pre_update_forward_backward', gradient_norms=norms)
                if step % 25 == 1:
                    detail = Meter(config, frequencies, device)
                    detailed = detail.add(model, capture, x, logits, indices, loss, weighting.weights)
                    observation['diagnostics'] = detailed
                handle.write(json.dumps(observation, allow_nan=False) + '\n')
                optimizer.step()
                if step % 250 == 0:
                    handle.flush()
                    event(root, 'progress', name=config['name'], epoch=epoch, step=step,
                          reconstruction_ce=observation['reconstruction_ce'], accuracy=observation['accuracy'])
            if device.type == 'cuda':
                torch.cuda.synchronize()
            train_seconds = perf_counter()-begin
            peak = torch.cuda.max_memory_allocated() if device.type == 'cuda' else None
            train = evaluate(model, capture, windows['train'], frequencies, config, weighting.weights, device)
            validation = evaluate(model, capture, windows['validation'], frequencies, config, weighting.weights, device)
            row = dict(epoch=epoch, step=step, online_train=online.summary(detailed=False), train=train, validation=validation,
                       training_seconds=train_seconds, training_tokens_per_second=online.tokens/train_seconds,
                       peak_gpu_memory_bytes=peak, batch_order_sha256=order_hashes[epoch-1])
            history.append(row)
            save(arm / f'epoch-{epoch:03d}.json', row)
            if validation['reconstruction_ce'] < best:
                best = validation['reconstruction_ce']
                selected = dict(epoch=epoch, validation=validation, train=train)
                temporary = arm / 'best.pending.pt'
                torch.save(dict(model_state_dict=model.state_dict(), optimizer_state_dict=optimizer.state_dict(),
                                config=config, epoch=epoch, step=step, validation=validation,
                                source_hashes=hashes, data=data), temporary)
                temporary.replace(arm / 'best.pt')
            event(root, 'epoch_completed', name=config['name'], epoch=epoch,
                  validation_ce=validation['reconstruction_ce'], validation_accuracy=validation['accuracy'],
                  active_codes=[s['active_codes'] for s in validation['stages']], seconds=perf_counter()-start)
    result = dict(status='complete', config=config, selected=selected, history=history,
                  parameters=sum(p.numel() for p in model.parameters()), codes_per_sequence=sum(config['scales']),
                  nominal_bits_per_token=sum(config['scales']) / 128 * math.ceil(math.log2(config['codebook_size'])),
                  seconds=perf_counter()-start, steps=step, test_evaluated=False)
    save(arm / 'summary.json', result)
    capture.close()
    weighting.close()
    model.cpu()
    del model, optimizer, logits, loss, capture, weighting
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    for name, value in hashes.items():
        assert sha(PROJECT / 'src' / name) == value, 'Original source changed: ' + name
    event(root, 'arm_completed', name=config['name'], seconds=result['seconds'])
    return result
