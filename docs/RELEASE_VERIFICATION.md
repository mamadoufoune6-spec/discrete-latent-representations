# Release verification — 14 December 2026

Verification ran from the clean standalone repository directory using the
existing Python 3.12.10 environment (Torch 2.11.0+cu128, Datasets 5.2.0 and
Tokenizers 0.23.3). No packages were installed, corpus downloaded or full training
experiment rerun. Plotting used a separate existing Python environment with
Matplotlib 3.10.9.

## Passed checks

- Seven unittest groups: analytical nearest-code/STE/gradient routing, VQ/RVQ
  equivalence, all three model forward/backward and optimizer steps, four-scale
  gradients and ragged serialization, Unicode tokenizer round trips, published
  result-table consistency, assignment accounting and final-test chronology.
- Six cleaned architecture modules have identical class ASTs after excluding
  docstrings. Six independent original-versus-cleaned forward/indices/loss and
  parameter/input-gradient comparisons were exact. Originals were read as ASTs;
  no original module/demo was imported or executed.
- CLI forward/backward smoke checks for VQ, RVQ and MS at V=32,000, D=256,
  H=512, plus all five primary manifest configurations. No optimizer training.
- One engineering fixture ran **one optimizer update on 128 training tokens**
  at D=8/H=16/K=8, saved a checkpoint and reproduced its 128-token validation
  metrics. This is not a research result and its outputs are ignored by Git.
- The standalone evaluator strictly loaded the historical MS-4-kmeans checkpoint
  and decoded a **256-token validation subset** with zero indices-only prediction
  disagreements. It explicitly did not claim to reproduce whole-split metrics.
- All nine figure types regenerated as 27 PNG/PDF/SVG exports into ignored runs/.
  The public nine PNGs retain the original bytes. All 27 original export files
  were checked for valid format structure; unique plots were visually reviewed.
- Published lightweight JSON records match the saved study semantically, examples
  match byte for byte, and three recorded-data tests verify tables/histogram accounting and
  selection before final test. References were checked against linked paper records.
- README/document paths, Python syntax, privacy patterns, file sizes and exclusions
  were audited before commit. Of 915 original project files, 914 were unchanged;
  a concurrent comment-only edit in src/multiscale_quantiser.py was preserved.
  Its executable AST matches the recorded source. Content hashes were checked
  below 2 MB and size/mtime above, including checkpoints. No original outputs or
  weights were deleted, and release cleanup wrote only to the separate repository.

The study's earlier full 22-checkpoint verification remains historical evidence;
the release did not repeat all full evaluations. Historical checkpoints and source
snapshots remain local. See architecture_equivalence.json and release_verification.json.

## Commands exercised

```sh
python -m unittest discover -s tests -v
python scripts/prepare_data.py
python src/train_vqvae.py --family vq --smoke-only --device cpu --output runs/smoke-vq
python src/train_vqvae.py --family rvq --stages 2 --smoke-only --device cpu --output runs/smoke-rvq
python src/train_vqvae.py --family ms --scales 16 64 128 --smoke-only --device cpu --output runs/smoke-ms
python scripts/reproduce.py --manifest configs/primary.json --smoke-only --device cpu --output runs/primary-smoke
python scripts/plot_results.py --output runs/regenerated-figures --formats png pdf svg
```

The data commands reused the compatible existing cache via the documented
environment variable. Checkpoint evaluation and the single-update fixture were
also exercised; outputs stayed in runs/. New output names are needed to repeat
commands because existing run directories are protected.

## Boundaries and remaining limitations

No fresh isolated dependency installation was performed; import checks used the
clean release directory with existing packages. Full research recipes were not
executed, respecting the completed experimental phase. CPU is supported; recorded
GPU training behavior is documented rather than rebenchmarked. Exact-sequence
and rare-token failures, limited seeds, nominal-versus-actual storage differences,
and the upstream dataset-card license-version inconsistency remain documented.
MIT covers original code; dataset material retains its upstream notices.
