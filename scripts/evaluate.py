"""Frozen checkpoint verification, prefix decoding, entropy and held-out examples."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tokenizers import Tokenizer
from study import (PROJECT, Capture, LossWeighting, Meter, definition,
                   make_model, as_list, code_vectors, save, entropy, event, budget,
                   DATASET_PATH, load_split)


def checkpoint_config(saved):
    """Read current or original VQ/RVQ framework checkpoint metadata."""
    if 'config' in saved:
        return saved['config']
    if 'model_config' not in saved:
        raise ValueError('Unsupported checkpoint: expected quantization model metadata.')
    model=saved['model_config']
    m=model.get('num_quantizers',1)
    return definition('RVQ-'+str(m),family='rvq',scales=[128]*m,
        beta=model.get('beta',.25),codebook_size=model['num_embeddings'],
        embedding_dim=model['embedding_dim'],hidden_dim=model['hidden_dim'])


def load_arm(checkpoint,device):
    saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
    config=checkpoint_config(saved)
    model=make_model(config)
    model.load_state_dict(saved['model_state_dict'],strict=True)
    model.to(device).eval()
    weighting=LossWeighting(model,config['weighting'])
    return model,weighting,config,saved['validation']


@torch.no_grad()
def latency(model, x, device):
    # Hooks would add diagnostics and retain values; measure after removing them.
    z = model.encoder(x)
    q, indices, _ = model.quantizer(z)
    def measure(fn):
        for _ in range(5):
            fn()
        if device.type == 'cuda':
            torch.cuda.synchronize()
        start = perf_counter()
        for _ in range(25):
            fn()
        if device.type == 'cuda':
            torch.cuda.synchronize()
        return 1000 * (perf_counter()-start) / 25
    return dict(batch_size=len(x), sequence_length=128, repetitions=25,
                quantization_ms=measure(lambda: model.quantizer(z)),
                decoder_ms=measure(lambda: model.decoder(q)),
                indices_lookup_plus_decoder_ms=measure(lambda: model.decoder(sum(code_vectors(model, indices)))),
                note='Warm GPU/CPU batch latency; diagnostics hooks removed; not end-to-end tokenization time.')


@torch.no_grad()
def evaluate_one(root, name, windows, frequencies, tokenizer, device, split, checkpoint):
    budget(root)
    model, weighting, config, expected = load_arm(checkpoint, device)
    capture = Capture(model)
    meter = Meter(config, frequencies.to(device), device)
    stages, k = len(config['scales']), config['codebook_size']
    prefixes = [Counter() for _ in range(stages)]
    prefix_groups = [{g:Counter() for g in ('unseen','1-9','10-99','100-999','1000+')} for _ in range(stages)]
    pairs = [torch.zeros(k*k, dtype=torch.long, device=device) for _ in range(stages-1)]
    original_predict, direct_vs_lookup, max_error = Counter(), 0, 0.
    # Fixed split-relative indices, chosen without looking at predictions.
    example_indices = sorted(set(min(len(windows)-1, p) for p in (0, len(windows)//4, len(windows)//2, 3*len(windows)//4, len(windows)-1)))
    examples, all_sequence_correct = [], []
    stored_indices = [[] for _ in range(stages)]
    begin = perf_counter()
    start_index = 0
    for cpu_x in DataLoader(windows, batch_size=8, shuffle=False):
        budget(root)
        x = cpu_x.to(device)
        logits, indices, loss = model(x)
        meter.add(model, capture, x, logits, indices, loss, weighting.weights)
        predictions = logits.argmax(-1)
        all_sequence_correct.extend(predictions.eq(x).sum(-1).cpu().tolist())
        original_predict.update(predictions.flatten().cpu().tolist())
        codes = as_list(indices)
        for stage_index, code in enumerate(codes):
            stored_indices[stage_index].append(code.cpu())
        parts = code_vectors(model, codes)
        f = meter.frequencies[x.flatten()]
        group_masks = (f==0,(f>0)&(f<10),(f>=10)&(f<100),(f>=100)&(f<1000),f>=1000)
        cumulative = torch.zeros_like(parts[0])
        prefix_predictions = []
        for i, part in enumerate(parts):
            cumulative += part
            decoded = model.decoder(cumulative)
            ce = F.cross_entropy(decoded.reshape(-1, 32000), x.flatten(), reduction='sum').item()
            predicted = decoded.argmax(-1)
            prefixes[i].update(tokens=x.numel(), ce_sum=ce, correct=predicted.eq(x).sum().item(),
                               exact_correct=predicted.eq(x).all(-1).sum().item(), sequences=len(x))
            prefix_predictions.append(predicted.cpu())
            for totals, mask in zip(prefix_groups[i].values(), group_masks):
                totals['tokens'] += mask.sum().item()
                totals['correct'] += predicted.eq(x).flatten()[mask].sum().item()
            if i == stages-1:
                direct_vs_lookup += predicted.ne(predictions).sum().item()
                max_error = max(max_error, (cumulative-capture.z_q).abs().max().item())
        for i in range(stages-1):
            # Aligned immediate coarser index and finer index; nearest interpolation
            # is exactly representable for K<=1024 integer-valued floats here.
            coarse = F.interpolate(codes[i].float().unsqueeze(1), size=codes[i+1].size(1), mode='nearest').squeeze(1).long()
            joint = coarse.flatten()*k + codes[i+1].flatten()
            pairs[i] += torch.bincount(joint, minlength=k*k)
        for local in range(len(x)):
            absolute = start_index+local
            if absolute in example_indices:
                ids = x[local].cpu().tolist()
                examples.append(dict(sequence_index=absolute, selection='fixed split-relative quartiles, no prediction-based selection',
                    input_ids=ids, input_text=tokenizer.decode(ids),
                    predicted_ids=predictions[local].cpu().tolist(),
                    reconstructed_text=tokenizer.decode(predictions[local].cpu().tolist()),
                    code_indices=[c[local].cpu().tolist() for c in codes],
                    prefix_reconstructed_text=[tokenizer.decode(p[local].tolist()) for p in prefix_predictions]))
        start_index += len(x)
    result = meter.summary()
    result.update(seconds=perf_counter()-begin, phase='selected_checkpoint_frozen',
                  decoder_output_types=len(original_predict), codes_only_prediction_disagreements=direct_vs_lookup,
                  max_ste_vs_lookup_latent_error=max_error)
    result['recorded_validation_reproduced']=split=='validation' and result['tokens']==expected['tokens']
    if result['recorded_validation_reproduced']:
        assert abs(result['reconstruction_ce']-expected['reconstruction_ce']) < 1e-5
        assert abs(result['accuracy']-expected['accuracy']) <= 1/result['tokens']
    result['progressive'] = []
    cumulative_codes = 0
    for scale, totals, groups in zip(config['scales'], prefixes, prefix_groups):
        cumulative_codes += scale
        result['progressive'].append(dict(scale=scale, codes_per_sequence=cumulative_codes,
             nominal_bits_per_token=cumulative_codes/128*math.ceil(math.log2(k)),
             reconstruction_ce=totals['ce_sum']/totals['tokens'], accuracy=totals['correct']/totals['tokens'],
             exact_sequence_accuracy=totals['exact_correct']/totals['sequences'],
             frequency_group_accuracy={g:{'tokens':t['tokens'], 'accuracy':t['correct']/t['tokens'] if t['tokens'] else None}
                                       for g,t in groups.items()},
             diagnostic='Prefix inference with full-code-trained decoder, not progressive training'))
    result['cross_scale_conditional_entropy'] = []
    # Independent sum-based indices-only aggregation checks the mean-weighted
    # direct-forward metrics, including the final incomplete batch.
    assert abs(result['progressive'][-1]['reconstruction_ce']-result['reconstruction_ce']) < 1e-5
    assert abs(result['progressive'][-1]['accuracy']-result['accuracy']) <= (direct_vs_lookup+1)/result['tokens']
    assert all(sum(g['tokens'] for g in p['frequency_group_accuracy'].values()) == result['tokens']
               for p in result['progressive'])
    for i, matrix in enumerate(pairs):
        counts = matrix.reshape(k,k).cpu()
        total = counts.sum().item()
        observed_pairs = counts.count_nonzero().item()
        conditional = entropy(counts.flatten().tolist()) - entropy(counts.sum(1).tolist())
        sufficiently_populated = total >= 10*observed_pairs
        result['cross_scale_conditional_entropy'].append(dict(coarser_scale=config['scales'][i],
            finer_scale=config['scales'][i+1], assignments=total, observed_pairs=observed_pairs,
            observations_per_observed_pair=total/observed_pairs if observed_pairs else None,
            conditional_entropy_bits=conditional if sufficiently_populated else None,
            omitted_for_sparse_support=not sufficiently_populated,
            note='Plug-in conditional H(fine|aligned coarse), not joint stream entropy or achieved code rate.'))
    # Sequence-level bootstrap makes the dependence within a 128-token window
    # explicit; it is sampling uncertainty, not cross-training-seed variability.
    generator = torch.Generator().manual_seed(42000)
    successes = torch.tensor(all_sequence_correct, dtype=torch.float64)
    draws = torch.randint(len(successes), (500, len(successes)), generator=generator)
    replicates = successes[draws].mean(1)/128
    result['sequence_bootstrap_accuracy_95_interval'] = torch.quantile(replicates, torch.tensor([.025,.975], dtype=torch.float64)).tolist()
    result['bootstrap_note'] = '500 resamples of fixed-checkpoint windows; does not quantify training-seed uncertainty or document dependence.'
    capture.close()
    weighting.close()
    result['latency'] = latency(model, windows[:8].to(device), device)
    result['parameter_bytes_float32'] = sum(p.numel()*p.element_size() for p in model.parameters())
    result['decoder_and_codebooks_parameter_bytes'] = sum(p.numel()*p.element_size()
        for module in (model.decoder,model.quantizer) for p in module.parameters())
    destination = root / 'evaluation' / name
    destination.mkdir(parents=True, exist_ok=True)
    # Store actual ragged scale streams without any continuous encoder values.
    # Int64 torch serialization is intentionally not called a packed bitstream.
    saved_codes = [torch.cat(parts, dim=0) for parts in stored_indices]
    assert [list(c.shape) for c in saved_codes] == [[len(windows), s] for s in config['scales']]
    archive = destination / f'{split}_indices.pt'
    torch.save(dict(indices=saved_codes, scales=config['scales'], split=split,
                    name=name, tokenizer_sha256=hashlib.sha256((root/'tokenizer.json').read_bytes()).hexdigest(),
                    note='Int64 indices; no latent floats; not a packed or entropy-coded bitstream.'), archive)
    restored = torch.load(archive, map_location='cpu', weights_only=True)['indices']
    assert all(torch.equal(a,b) for a,b in zip(saved_codes,restored))
    result['index_archive_bytes'] = archive.stat().st_size
    result['index_archive_bits_per_token'] = 8*archive.stat().st_size/result['tokens']
    result['index_archive_note'] = 'Actual int64 torch container size; excludes model/tokenizer; not bit packed.'
    save(destination / f'{split}.json', result)
    save(destination / f'{split}_examples.json', examples)
    model.cpu()
    del model, weighting, capture, logits, loss
    torch.cuda.empty_cache()
    event(root, 'checkpoint_evaluated', name=name, split=split, accuracy=result['accuracy'],
          ce=result['reconstruction_ce'], code_only_disagreements=direct_vs_lookup)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--split',choices=('validation','test'),default='validation')
    parser.add_argument('--max-tokens',type=int,help='Default matches saved validation budget; 0 uses all complete windows')
    parser.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--allow-test',action='store_true',help='Explicitly confirm configuration selection is final before test access')
    args=parser.parse_args()
    if args.split=='test' and not args.allow_test:
        parser.error('Freeze model choices first, then supply --allow-test for final test evaluation.')
    if args.max_tokens is not None and args.max_tokens<0:
        parser.error('--max-tokens must be nonnegative.')
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    root=args.output.resolve()
    root.mkdir(parents=True,exist_ok=False)
    save(root/'budget.json',{'deadline_unix':None})
    for split in ('train',args.split):
        if not DATASET_PATH.with_name(f'wikitext-{split}.arrow').exists():
            raise FileNotFoundError('Prepare the existing cache explicitly; no download attempted: '+split)
    saved=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    config=checkpoint_config(saved)
    tokenizer_path=PROJECT/'artifacts/tokenizer_fast_32000.json'
    tokenizer=Tokenizer.from_file(str(tokenizer_path))
    checkpoint_data=saved.get('data',{})
    expected_hash=checkpoint_data.get('tokenizer_sha256')
    if expected_hash:
        assert hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()==expected_hash
    if 'tokenizer_json' in saved:
        assert json.loads(tokenizer.to_str())==json.loads(saved['tokenizer_json'])
    data=checkpoint_data.get('splits',checkpoint_data)
    text='\n'.join(load_split(args.split)['text'])
    ids=torch.tensor(tokenizer.encode(text).ids,dtype=torch.long)
    limit=args.max_tokens
    if limit is None:
        limit=saved['validation']['tokens'] if args.split=='validation' else 0
    limited=ids[:limit] if limit else ids
    usable=len(limited)//128*128
    if not usable:
        raise ValueError('Evaluation requires at least 128 tokens.')
    windows=limited[:usable].reshape(-1,128)
    train_text='\n'.join(load_split('train')['text'])
    train_ids=torch.tensor(tokenizer.encode(train_text).ids,dtype=torch.long)
    n=data.get('train',{}).get('tokens',len(train_ids)//128*128)
    frequencies=torch.bincount(train_ids[:n],minlength=32000)
    save(root/'scope.json',dict(split=args.split,tokens=usable,full_split_tokens=len(ids),
        subset=usable<len(ids)//128*128,training_frequency_tokens=n,test_explicitly_authorized=args.allow_test))
    (root/'tokenizer.json').write_bytes(tokenizer_path.read_bytes())
    name=config['name']
    del saved
    result=evaluate_one(root,name,windows,frequencies,tokenizer,torch.device(args.device),args.split,args.checkpoint)
    print(json.dumps({'name':name,'tokens':result['tokens'],'ce':result['reconstruction_ce'],
        'accuracy':result['accuracy'],'indices_only_disagreements':result['codes_only_prediction_disagreements'],
        'recorded_validation_reproduced':result['recorded_validation_reproduced']}))


if __name__=='__main__':
    main()
