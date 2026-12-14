"""Run a frozen published manifest into a new directory; never overwrite results."""
import argparse
import json
from pathlib import Path
from time import time
import traceback
import torch
from study import source_control,save,prepare,run_arm
from tests.quantization_checks import verify_multiscale


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--budget-minutes',type=float,default=90)
    parser.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--smoke-only',action='store_true',help='Forward/backward checks only; no optimizer training')
    args=parser.parse_args()
    if args.budget_minutes<=0:
        parser.error('Budget must be positive.')
    root=args.output.resolve()
    root.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    configs=json.loads(args.manifest.read_text())
    if len({c['name'] for c in configs})!=len(configs):
        parser.error('Manifest names must be unique.')
    save(root/'manifest.json',configs)
    save(root/'budget.json',{'started_unix':time(),'deadline_unix':time()+60*args.budget_minutes})
    hashes=source_control(root)
    save(root/'mathematical_checks.json',verify_multiscale())
    tokenizer,windows,counts,data=prepare(root,256 if args.smoke_only else 0,128 if args.smoke_only else 0)
    if args.smoke_only:
        from train_vqvae import smoke
        checks=[smoke(config,windows['train'],torch.device(args.device)) for config in configs]
        save(root/'smoke.json',checks)
        print(json.dumps({'smoke_only':True,'passed_models':len(checks)}))
        return
    for config in configs:
        try:
            run_arm(root,config,windows,counts,hashes,data,torch.device(args.device))
        except Exception:
            (root/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8')
            raise


if __name__=='__main__':
    main()
