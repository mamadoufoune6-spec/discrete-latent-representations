"""Train one VQ, RVQ or MS-RVQ model using the verified reconstruction protocol."""
import argparse
import json
from pathlib import Path
import sys
from time import time
from datetime import datetime,timezone
import torch

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT))
sys.path.insert(0,str(PROJECT/'scripts'))
from study import (definition,source_control,save,prepare,run_arm,make_model,
                   LossWeighting,initialize_from_data,as_list,code_vectors)
from diagnostics import gradient_norm, stages
from tests.quantization_checks import verify_multiscale


def smoke(config,windows,device):
    """Actual model forward/backward and indices-only decoding, without training."""
    model=make_model(config).to(device)
    initialize_from_data(model,config,windows,device)
    weighting=LossWeighting(model,config['weighting'])
    x=windows[:2].to(device)
    logits,indices,loss=model(x)
    assert logits.shape==(*x.shape,32000)
    assert [list(i.shape) for i in as_list(indices)]==[[len(x),s] for s in config['scales']]
    lookup=model.decoder(sum(code_vectors(model,indices)))
    assert torch.allclose(logits,lookup,atol=2e-6)
    loss.backward()
    norms={'encoder':gradient_norm(model.encoder),'decoder':gradient_norm(model.decoder),
           'codebooks':[gradient_norm(q) for q in stages(model)]}
    assert norms['encoder']>0 and norms['decoder']>0
    # Data-calibrated centers can exactly match a tiny smoke fixture, giving
    # a legitimate zero auxiliary gradient. Analytical tests cover nonzero routes.
    weighting.close()
    return {'passed':True,'family':config['family'],'shape':list(logits.shape),
            'index_shapes':[list(i.shape) for i in as_list(indices)],'gradient_norms':norms}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--family',choices=('vq','rvq','ms'),required=True)
    parser.add_argument('--stages',type=int,default=2)
    parser.add_argument('--scales',nargs='+',type=int,default=[16,64,128])
    parser.add_argument('--codebook-size',type=int,default=512)
    parser.add_argument('--beta',type=float,default=.25)
    parser.add_argument('--weighting',choices=('sum','mean','positions'),default='sum')
    parser.add_argument('--initialization',choices=('gaussian','scaled_gaussian','sampled','kmeans'),default='gaussian')
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--epochs',type=int,default=3)
    parser.add_argument('--embedding-dim',type=int,default=256)
    parser.add_argument('--hidden-dim',type=int,default=512)
    parser.add_argument('--train-tokens',type=int,default=100000,help='0 uses all complete official training windows')
    parser.add_argument('--validation-tokens',type=int,default=20000,help='0 uses all complete official validation windows')
    parser.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--max-seconds',type=float,default=0,help='0 disables the between-batch wall-time guard')
    parser.add_argument('--smoke-only',action='store_true')
    args=parser.parse_args()
    if min(args.stages,args.codebook_size,args.epochs,args.embedding_dim,args.hidden_dim)<=0:
        parser.error('Counts and dimensions must be positive.')
    if min(args.train_tokens,args.validation_tokens,args.beta,args.max_seconds)<0:
        parser.error('Budgets and beta must be nonnegative.')
    scales=args.scales if args.family=='ms' else [128]*(args.stages if args.family=='rvq' else 1)
    if args.family=='ms' and (not scales or scales[-1]!=128 or any(a>=b for a,b in zip(scales,scales[1:])) or min(scales)<=0):
        parser.error('MS scales must increase strictly and end at 128.')
    root=(args.output or PROJECT/'runs'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')).resolve()
    root.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    started=time()
    save(root/'budget.json',{'started_unix':started,'deadline_unix':started+args.max_seconds if args.max_seconds else None})
    hashes=source_control(root)
    save(root/'mathematical_checks.json',verify_multiscale())
    config=definition(args.family,family=args.family,scales=scales,codebook_size=args.codebook_size,
        beta=args.beta,weighting=args.weighting,initialization=args.initialization,seed=args.seed,
        epochs=args.epochs,embedding_dim=args.embedding_dim,hidden_dim=args.hidden_dim)
    tokenizer,windows,counts,data=prepare(root,256 if args.smoke_only else args.train_tokens,
                                         128 if args.smoke_only else args.validation_tokens)
    if args.smoke_only:
        result=smoke(config,windows['train'],torch.device(args.device))
        save(root/'smoke.json',result)
        print(json.dumps(result))
    else:
        run_arm(root,config,windows,counts,hashes,data,torch.device(args.device))


if __name__=='__main__':
    main()
