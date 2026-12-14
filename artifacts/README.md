# Saved tokenizer

`tokenizer_fast_32000.json` is the author's existing Hugging Face byte-level BPE
tokenizer, trained only on official WikiText-2 raw training text. It contains the
32,000-entry vocabulary, ordered merges and pipeline settings. This release does
not retrain it or fit on validation/test.

Settings: ByteLevel `add_prefix_space=False`, `use_regex=True`; native BPE trainer
minimum frequency 1; full initial 256-byte alphabet; ByteLevel decoder; no added
special tokens. The dataset revision and SHA-256 are in docs/provenance.json.

The standalone BPE training implementation remains in the author's BPE-Tokenizer
repository. This quantization repository includes only the artifact/loading
infrastructure needed for reproducibility. Dataset-derived content retains its
upstream provenance and notices in NOTICE.md.
