# Reproducibility

## Environment and data

Core runs used Python 3.12.10, Torch 2.11.0+cu128, Datasets 5.2.0,
Tokenizers 0.23.3 and an RTX 4080 SUPER (16 GB). Plotting used Matplotlib 3.10.9.
Install the pinned requirements in a new virtual environment. For the recorded
CUDA build, first run:

```sh
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip install -r requirements-plots.txt
```

The standard requirements also support CPU. CUDA/driver compatibility is needed
only for GPU execution. Release verification reused an existing environment from
a clean repository directory; it did not install packages or rerun full training.

```sh
python scripts/prepare_data.py --download
```

This explicitly prepares official train/validation Arrow files for the pinned
revision. The HF builder may materialize extra cache files internally, but no test
split is loaded by this command unless requested. To prepare final test explicitly:

```sh
python scripts/prepare_data.py --download --splits test
```

For a compatible existing cache, set `TEXT_REPRESENTATIONS_CACHE` and omit
`--download`. Windows PowerShell example, using your own cache path:

```powershell
$env:TEXT_REPRESENTATIONS_CACHE = 'path/to/huggingface/datasets'
python scripts/prepare_data.py
```

Saved tokenizer SHA-256 is in [provenance.json](provenance.json). The corpus loader
pins `Salesforce/wikitext`, `wikitext-2-raw-v1`, revision
`b08601e04326c79dfdd32d625aee71d232d685c3`. Split rows are joined with newline and
tokenized once. Complete non-overlapping 128-token windows are retained:
2,290,432 training / 246,912 validation tokens. Trailing omissions, text hashes
and selected-ID hashes are preserved in experiment data records. Targets are X.

## Tests and short verification

```sh
python -m unittest discover -s tests -v
python scripts/reproduce.py --manifest configs/primary.json --smoke-only --device cpu --output runs/primary-smoke
```

Tests require no corpus download or GPU. Data-dependent smoke commands need the
prepared cache. The smoke command performs forward/backward checks, not optimizer
training. It handles original ragged multiscale indices. Data-calibrated codebooks
can have zero auxiliary gradient on a tiny exactly fitted smoke fixture; analytic
tests separately verify the nonzero codebook gradient routes.

## Published experiment recipes

The JSON manifests freeze the settings actually measured. They do not retune on
the now-reported test results. These commands start **new full training**, often
several minutes per model on the recorded GPU; do not confuse them with tests:

```sh
python scripts/reproduce.py --manifest configs/baselines.json --output runs/baselines --budget-minutes 30
python scripts/reproduce.py --manifest configs/primary.json --output runs/primary --budget-minutes 30
python scripts/reproduce.py --manifest configs/ablations.json --output runs/ablations --budget-minutes 40
python scripts/reproduce.py --manifest configs/rate_matched.json --output runs/rate --budget-minutes 20
python scripts/reproduce.py --manifest configs/additional_seeds.json --output runs/seeds --budget-minutes 30
```

Alternatively `configs/all_runs.json` contains the 22 measured settings. Fresh
output directories are required. Wall-time guards run between batches, not as a
hard OS timeout. Incomplete arms are not labeled completed comparisons.
CPU execution is available with `--device cpu`, with a different runtime budget.

The original 19 additional runs completed in about 68 minutes of study wall time,
including frozen evaluations, metadata and gaps. That is not pure GPU-kernel time.
The three baseline runs were recorded earlier, not included in that training count.

Shared defaults: batch 8, T=128, D=256, H=512, Gaussian std=0.2, non-affine
LayerNorm, AdamW lr=1e-4/wd=0.01/betas=(0.9,0.999)/eps=1e-8, float32/highest matmul
precision, no scheduler, clipping or AMP. Codebooks use independent seed+1000+m
generators; permutations use seed+1. Initialization hashes/orders are recorded.
GPU deterministic algorithms were not forced, so bitwise cross-device training
reproduction is not guaranteed.

For a new study, make decisions using validation before opening test. The original
reference MS-4 was selected by lowest validation CE among primary MS points below
15 bits/token. One-factor ablations kept its scale schedule fixed. The chosen
k-means setting and original VQ control were repeated for seeds 43/44. These
limited repeats do not establish the uncertainty of all other configurations.

## Evaluate saved weights

Checkpoints are excluded from Git. After reproducing a run, for example:

```sh
python scripts/evaluate.py --checkpoint runs/primary/MS-4/best.pt --output runs/evaluate-ms4
```

It strictly loads weights, verifies direct versus indices-only decoding, saves
variable-length int64 index streams, computes prefix/frequency/residual metrics
and benchmarks warmed batch latency without diagnostic hooks. Default validation
budget matches the checkpoint; `--max-tokens 256` performs a clearly recorded subset
check and `--max-tokens 0` uses all complete validation windows. Subset checks do
not claim reproduction of whole-split research metrics.

To recreate the selected model, use the ablations manifest, then freeze choices
before final test evaluation:

```sh
python scripts/evaluate.py --checkpoint runs/ablations/MS-4-kmeans/best.pt --split test --allow-test --output runs/test-ms4
```

The explicit test flag confirms final selection. The earlier AR project inspected
WikiText test; this study does not claim a globally untouched external benchmark.
The evaluator also reads compatible original quantization-framework checkpoints.
Historical release figures/metrics are inspectable without those weights;
independently redoing their model evaluation requires checkpoints or retraining.

## Figures and measured evidence

```sh
python scripts/plot_results.py
python scripts/plot_results.py --output runs/figures --formats png pdf svg
```

These commands read published lightweight metrics without models, datasets or
Torch imports. The first regenerates nine PNGs; the second generates all 27
exports into ignored runs/. Re-derived CSV/frontier summaries use only measured
records. The static comprehensive report preserves the original interpretation.

Source snapshots/checkpoints/step logs remain in the original local project.
This release retains all arm summaries, frozen epoch metrics, settings, seeds,
initialization/order hashes, mathematical/smoke checks, validation/test evaluations,
assignment histograms, examples and figures. Large weights, int64 archives,
per-step logs, duplicate tokenizer snapshots and datasets are excluded.

See [RELEASE_VERIFICATION.md](RELEASE_VERIFICATION.md) for commands actually run
during packaging, including the single-update engineering fixture. Those fixture
outputs are ignored and are not added to the scientific result tables.
