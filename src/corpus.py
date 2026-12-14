"""Pinned WikiText-2 loading with an explicit download boundary."""
import os
from pathlib import Path
from datasets import Dataset, load_dataset

PROJECT = Path(__file__).resolve().parents[1]
DATASET_REVISION = 'b08601e04326c79dfdd32d625aee71d232d685c3'
CACHE_DIR = Path(os.environ.get('TEXT_REPRESENTATIONS_CACHE', PROJECT/'.cache/huggingface/datasets'))
DATASET_PATH = CACHE_DIR/'Salesforce___wikitext'/'wikitext-2-raw-v1'/'0.0.0'/DATASET_REVISION/'wikitext-train.arrow'


def load_split(split, allow_download=False):
    """Load an official split; downloading requires explicit caller permission."""
    if split not in ('train','validation','test'):
        raise ValueError('Expected train, validation or test.')
    path=DATASET_PATH.with_name(f'wikitext-{split}.arrow')
    if path.exists():
        return Dataset.from_file(str(path))
    if not allow_download:
        raise FileNotFoundError('Prepare data first: python scripts/prepare_data.py --download')
    return load_dataset('Salesforce/wikitext','wikitext-2-raw-v1',split=split,
                        revision=DATASET_REVISION,cache_dir=str(CACHE_DIR))
