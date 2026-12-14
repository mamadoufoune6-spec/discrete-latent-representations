"""Static research figures and tables from recorded JSON; no model execution."""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def pareto(rows, metric='ce', include_bpe=False):
    points = list(rows)
    if include_bpe:
        points.append(dict(name='BPE IDs (lossless reference)', bits=15., ce=0., accuracy=1.))
    def distortion(row):
        return row['ce'] if metric == 'ce' else 1-row['accuracy']
    return [p['name'] for p in points if not any(
        q['bits'] <= p['bits'] and distortion(q) <= distortion(p) and
        (q['bits'] < p['bits'] or distortion(q) < distortion(p)) for q in points)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--metrics',type=Path,default=Path(__file__).resolve().parents[1]/'experiments/metrics')
    parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parents[1]/'experiments/figures')
    parser.add_argument('--formats',nargs='+',choices=('png','pdf','svg'),default=['png'])
    args = parser.parse_args()
    root = args.metrics.resolve()
    figures = args.output.resolve()
    figures.mkdir(parents=True,exist_ok=True)
    rows, raw = [], {}
    for folder in root.iterdir():
        if (folder / 'summary.json').exists() and (folder / 'config.json').exists():
            result = load(folder / 'summary.json')
            if 'config' not in result:
                continue  # Historical multi-arm comparison has a different schema.
            config, val, train = result['config'], result['selected']['validation'], result['selected']['train']
            name = config['name']
            raw[name] = result
            rows.append(dict(name=name, family=config['family'], seed=config['seed'],
                scales='/'.join(map(str,config['scales'])), weighting=config['weighting'], beta=config['beta'],
                initialization=config['initialization'], codebook_size=config['codebook_size'],
                bits=result['nominal_bits_per_token'], codes=result['codes_per_sequence'],
                ce=val['reconstruction_ce'], accuracy=val['accuracy'], perplexity=val['reconstruction_perplexity'],
                exact_accuracy=val['exact_sequence_accuracy'], train_ce=train['reconstruction_ce'], train_accuracy=train['accuracy'],
                selected_epoch=result['selected']['epoch'], parameters=result['parameters'], seconds=result['seconds'],
                active_codes='/'.join(str(s['active_codes']) for s in val['stages']),
                entropy_estimate=val['marginal_entropy_estimate_bits_per_token']))
    historical = load(root / 'historical_baselines/summary.json')
    for r in historical['results']:
        val, train, m = r['selected']['validation'], r['selected']['train'], r['stages']
        name = 'VQ-1' if m == 1 else f'RVQ-{m}'
        raw[name] = r
        rows.append(dict(name=name, family='historical', seed=42, scales='/'.join(['128']*m), weighting='sum', beta=.25,
            initialization='gaussian', codebook_size=512, bits=r['nominal_bits_per_token'], codes=128*m,
            ce=val['reconstruction_ce'], accuracy=val['accuracy'], perplexity=val['reconstruction_perplexity'],
            exact_accuracy=val['exact_sequence_accuracy'], train_ce=train['reconstruction_ce'], train_accuracy=train['accuracy'],
            selected_epoch=r['selected']['epoch'], parameters=r['parameters'], seconds=r['seconds'],
            active_codes='/'.join(str(s['active_codes']) for s in val['stages']),
            entropy_estimate=val['marginal_entropy_sum_bits']))
    rows.sort(key=lambda r:(r['bits'],r['name']))
    for row in rows:
        history = raw[row['name']]['history']
        train_seconds = sum(h['training_seconds'] for h in history)
        row['training_tokens_per_second'] = sum(h['online_train']['tokens'] for h in history)/train_seconds
        row['peak_gpu_memory_bytes'] = max(h.get('peak_gpu_memory_bytes',h.get('training_peak_gpu_memory_bytes',0)) or 0 for h in history)
        eval_name = 'RVQ-1' if row['name']=='VQ-1' else row['name']
        evaluation = root/'evaluation'/eval_name/'validation.json'
        measured = load(evaluation) if evaluation.exists() else {}
        lat = measured.get('latency',{})
        row['quantization_ms_per_batch'] = lat.get('quantization_ms')
        row['decoder_ms_per_batch'] = lat.get('decoder_ms')
        row['indices_lookup_decoder_ms_per_batch'] = lat.get('indices_lookup_plus_decoder_ms')
        row['int64_torch_archive_bits_per_token'] = measured.get('index_archive_bits_per_token')
    primary_names = ['VQ-1','RVQ-2','RVQ-3','MS-1','MS-2','MS-3','MS-4','MS-5']
    primary = [r for r in rows if r['name'] in primary_names]
    selected_path=root/'final_selection.json'
    selected_name=load(selected_path)['selected_ms'] if selected_path.exists() else None
    diagnostics_rows=primary+[r for r in rows if r['name']==selected_name and r['name'] not in primary_names]
    with (root / 'comparison.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    fronts = dict(primary_ce_learned=pareto(primary), primary_accuracy_learned=pareto(primary,'accuracy'),
                  primary_ce_with_lossless_ids=pareto(primary, include_bpe=True),
                  seed42_all_configurations_ce_learned=pareto([r for r in rows if r['seed']==42]),
                  seed42_all_configurations_accuracy_learned=pareto([r for r in rows if r['seed']==42],'accuracy'),
                  all_observed_runs_ce_learned=pareto(rows),
                  note='Observed single-run points and nominal index rate, not statistical dominance or actual compressed files.')
    (root / 'pareto.json').write_text(json.dumps(fronts,indent=2)+'\n')
    plt.rcParams.update({'font.size':10,'figure.dpi':160,'axes.spines.top':False,'axes.spines.right':False})
    def finish(fig, name):
        fig.tight_layout()
        for ext in args.formats:
            fig.savefig(figures / f'{name}.{ext}', bbox_inches='tight')
        plt.close(fig)
    for key, label, filename in [('accuracy','Validation token accuracy (%)','accuracy_vs_rate'),('ce','Validation reconstruction CE (nats/token)','ce_vs_rate')]:
        fig, ax = plt.subplots(figsize=(9,5))
        for row in primary:
            y = row[key]*100 if key=='accuracy' else row[key]
            ax.scatter(row['bits'],y,s=65,marker='o' if row['family']=='ms' else 's')
            offset = (-25,-14) if row['name']=='MS-2' else (5,5)
            ax.annotate(row['name'], (row['bits'],y),xytext=offset,textcoords='offset points')
        ax.scatter(15,100 if key=='accuracy' else 0,marker='*',s=150,color='black',label='Lossless BPE ID reference')
        ax.axvline(15,ls=':',color='.5',lw=1)
        ax.set(xlabel='Nominal index bits per original BPE token',ylabel=label,title='Primary controlled comparison, seed 42')
        ax.legend(loc='best')
        ax.grid(alpha=.2)
        finish(fig,filename)
    fig, ax = plt.subplots(figsize=(9,5))
    for row in rows:
        primary_point = row['name'] in primary_names
        ax.scatter(row['bits'],row['ce'],s=55 if primary_point else 20,alpha=1 if primary_point else .35,
                   color='tab:blue' if primary_point else 'tab:orange')
        if primary_point:
            offset = (-25,-14) if row['name']=='MS-2' else (4,4)
            ax.annotate(row['name'],(row['bits'],row['ce']),xytext=offset,textcoords='offset points')
        elif row['name']==selected_name:
            ax.scatter(row['bits'],row['ce'],s=85,marker='D',color='darkorange',label='CE-selected MS, seed 42')
            ax.annotate(row['name'],(row['bits'],row['ce']),xytext=(5,6),textcoords='offset points')
        elif row['name'].startswith('RATE-'):
            ax.scatter(row['bits'],row['ce'],s=75,marker='^',color='forestgreen')
            ax.annotate(row['name'].removeprefix('RATE-'),(row['bits'],row['ce']),xytext=(5,-14),textcoords='offset points')
    frontier = sorted([r for r in primary if r['name'] in fronts['primary_ce_learned']],key=lambda r:r['bits'])
    ax.plot([r['bits'] for r in frontier],[r['ce'] for r in frontier],ls='--',label='Primary learned-model frontier')
    auxiliary_frontier=sorted([r for r in rows if r['name'] in fronts['seed42_all_configurations_ce_learned']],key=lambda r:r['bits'])
    ax.plot([r['bits'] for r in auxiliary_frontier],[r['ce'] for r in auxiliary_frontier],ls=':',color='darkorange',label='With ablations/rate controls, seed 42')
    ax.scatter(15,0,marker='*',s=150,color='black',label='Lossless BPE IDs, fixed-width reference')
    ax.set(xlabel='Nominal index bits/token',ylabel='Reconstruction CE',title='Observed rateâ€“distortion points; auxiliary experiments faded')
    ax.legend()
    ax.grid(alpha=.2)
    finish(fig,'pareto_frontier')
    fig, axes = plt.subplots(2,2,figsize=(12,8))
    for row in diagnostics_rows:
        result = raw[row['name']]
        history = result['history']
        epochs = [h['epoch'] for h in history]
        for col, key in enumerate(('reconstruction_ce','accuracy')):
            scale = 100 if key == 'accuracy' else 1
            line, = axes[0,col].plot(epochs,[h['validation'][key]*scale for h in history],label=row['name'])
            axes[1,col].plot(epochs,[h['train'][key]*scale for h in history],color=line.get_color(),label=row['name'])
    for i in range(2):
        for j in range(2):
            axes[i,j].set(xlabel='Epoch',ylabel='Accuracy (%)' if j else 'CE (nats/token)',title=('Validation' if i==0 else 'Frozen training'))
            axes[i,j].grid(alpha=.2)
    axes[0,0].legend(ncol=2,fontsize=8)
    finish(fig,'learning_curves')
    fig, axes = plt.subplots(1,2,figsize=(12,5))
    for row in diagnostics_rows:
        stage = raw[row['name']]['selected']['validation']['stages']
        x = list(range(1,len(stage)+1))
        axes[0].plot(x,[s['active_codes'] for s in stage],marker='o',label=row['name'])
        axes[1].plot(x,[s.get('assignment_perplexity') for s in stage],marker='o',label=row['name'])
    for ax, title in zip(axes,('Active codes per stage (K=512)','Assignment perplexity per stage')):
        ax.set(xlabel='Stage index (scale differs between configurations)',ylabel='Count / effective count',title=title)
        ax.grid(alpha=.2)
    axes[0].legend(fontsize=8,ncol=2)
    finish(fig,'codebook_utilization')
    ms = [r for r in diagnostics_rows if r['family']=='ms']
    fig, axes = plt.subplots(max(1,len(ms)),1,figsize=(10,max(3,2.5*len(ms))),squeeze=False)
    for row, ax in zip(ms,axes[:,0]):
        for stage in raw[row['name']]['selected']['validation']['stages']:
            counts = sorted(stage['assignment_counts'],reverse=True)
            total = sum(counts)
            ax.plot(range(1,len(counts)+1),[c/total for c in counts],label=f"scale {stage['scale']}")
        ax.set(xlabel='Code rank',ylabel='Assignment fraction',yscale='log',title=row['name'])
        ax.legend(fontsize=8,ncol=4)
        ax.grid(alpha=.2)
    finish(fig,'assignment_distributions')
    fig, ax = plt.subplots(figsize=(10,5))
    for row in diagnostics_rows:
        stages = raw[row['name']]['selected']['validation']['stages']
        values = [stages[0]['residual_before_mse']]+[s['residual_after_mse'] for s in stages]
        ax.plot(range(len(values)),values,marker='o',label=row['name'])
    ax.set(xlabel='Number of corrections applied',ylabel='Full-resolution residual MSE',title='Residual errors measured at frozen selected weights')
    ax.legend(ncol=2,fontsize=8)
    ax.grid(alpha=.2)
    finish(fig,'residual_errors')
    fig, axes = plt.subplots(1,2,figsize=(12,5))
    progressive = []
    for path in sorted((root/'evaluation').glob('*/validation.json')):
        name = path.parent.name
        if name not in primary_names and name not in ('RVQ-1',selected_name):
            continue
        measured = load(path)
        progressive.append((name, measured))
        prefix = measured['progressive']
        axes[0].plot([p['nominal_bits_per_token'] for p in prefix],[100*p['accuracy'] for p in prefix],marker='o',label=name)
        axes[1].plot([p['nominal_bits_per_token'] for p in prefix],[p['reconstruction_ce'] for p in prefix],marker='o',label=name)
    for ax, ylabel in zip(axes,('Token accuracy (%)','CE (nats/token)')):
        ax.set(xlabel='Prefix nominal bits/token',ylabel=ylabel,title='Prefix inference; decoder trained on all codes')
        ax.grid(alpha=.2)
    if progressive:
        axes[0].legend(fontsize=8,ncol=2)
    finish(fig,'progressive_reconstruction')

    reference_name=load(root/'ablation_selection.json')['reference']
    factor_sets=[[reference_name,reference_name+'-mean',reference_name+'-positions'],
                 [reference_name]+[reference_name+'-beta-'+str(b) for b in (.1,.5,1.)],
                 [reference_name]+[reference_name+'-'+s for s in ('scaled_gaussian','sampled','kmeans')]]
    fig,axes=plt.subplots(1,3,figsize=(15,5))
    for ax,names,title in zip(axes,factor_sets,('Loss weighting','Commitment coefficient','Initialization')):
        values=[raw[n]['selected']['validation']['reconstruction_ce'] for n in names]
        labels=['reference' if n==reference_name else n.removeprefix(reference_name+'-') for n in names]
        ax.bar(range(len(names)),values,color='tab:blue')
        ax.set_xticks(range(len(names)),labels,rotation=35,ha='right')
        ax.set(title=title,ylabel='Validation CE (lower is better)')
        ax.grid(axis='y',alpha=.2)
    finish(fig,'one_factor_ablations')
    print(f'Wrote nine figure types to {figures.name}; recorded model metrics were not recomputed.')


if __name__=='__main__':
    main()
