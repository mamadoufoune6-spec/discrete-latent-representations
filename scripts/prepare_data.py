"""Prepare canonical Arrow files; no download unless --download is supplied."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from corpus import DATASET_PATH, load_split


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download',action='store_true')
    parser.add_argument('--splits',nargs='+',choices=('train','validation','test'),default=['train','validation'])
    args=parser.parse_args()
    for split in args.splits:
        data=load_split(split,allow_download=args.download)
        path=DATASET_PATH.with_name(f'wikitext-{split}.arrow')
        if not path.exists():
            from datasets.arrow_writer import ArrowWriter
            path.parent.mkdir(parents=True,exist_ok=True)
            temporary=path.with_suffix('.pending.arrow')
            if temporary.exists():
                raise FileExistsError('A pending Arrow file exists; inspect it before retrying.')
            with ArrowWriter(path=str(temporary),features=data.features) as writer:
                for batch in data.iter(batch_size=1000):
                    writer.write_batch(batch)
                writer.finalize()
            temporary.replace(path)
        print(f'{split}: {len(data)} rows ready')


if __name__=='__main__':
    main()
