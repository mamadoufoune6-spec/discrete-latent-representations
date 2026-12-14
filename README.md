# Discrete Latent Representations

An educational experimental study of **VQ-VAE, RVQ-VAE and multiscale RVQ-VAE
for text reconstruction**. The project asks how quantization architecture,
initialization and loss weighting affect the reconstruction–representation cost
trade-off on WikiText-2.

The emphasis is mathematical understanding, readable implementation and controlled
experiments. This is groundwork for later Next-Concept Modeling work. It contains
no latent generator and makes no architectural-novelty or state-of-the-art
compression claim.

## Architecture and mathematics

```text
Text → saved byte-level BPE → token IDs [B,T]
  → Embedding → Linear → GELU → Linear → non-affine LayerNorm
  → discrete quantizer → quantized vectors [B,T,D]
  → Linear → GELU → vocabulary logits [B,T,V] → reconstructed IDs
```

The learned encoder/decoder operate independently on each token. MS-RVQ adds
fixed neighboring-position mixing through average pooling inside the quantizer.

For encoder vector z and codebook entries e_k, nearest-neighbor VQ selects

$$k^*=\arg\min_k\|z-e_k\|_2^2,\qquad q=e_{k^*}.$$

With stop-gradient sg, the straight-through estimator and auxiliary objective are

$$z_{ST}=z+\operatorname{sg}(q-z),$$

$$\mathcal L=\operatorname{CE}(\mathrm{decoder}(z_{ST}),X)
+\|\operatorname{sg}(z)-q\|_2^2
+\beta\|z-\operatorname{sg}(q)\|_2^2.$$

Codebook and commitment terms are mean MSEs with different gradient routes.
Reconstruction gradients reach the encoder through one global STE; codebooks
learn through their auxiliary losses. Targets are the original IDs **X**.

| Architecture | Quantization | Index structure | Nominal bits per token |
|---|---|---|---|
| VQ | One nearest-code lookup per token | `[B,T]` | `ceil(log2 K)` |
| RVQ | Quantize successive residuals at full resolution | `[B,T,M]` | `M ceil(log2 K)` |
| MS-RVQ | Pool current residual, quantize, upsample and accumulate | list of `[B,s_m]` | `ceil(log2 K) sum(s_m)/T` |

Residual corrections are detached. MS-RVQ uses adaptive average pooling and
nearest-neighbor upsampling. Original stage-mean losses are **summed**, so stage
count also changes total auxiliary pressure. See
[mathematical foundations](docs/MATHEMATICAL_FOUNDATIONS.md) for derivations,
gradient checks and weighting alternatives.

## Controlled experiments

- Pinned official WikiText-2 raw train/validation splits; the same saved
  **32,000-entry BPE tokenizer**, trained on training text only.
- Three epochs; T=128, D=256, hidden width 512, batch size 8, K=512 for the
  primary comparison. AdamW: learning rate 1e-4, weight decay 0.01, beta=0.25.
- Shared encoder/decoder initialization, matched Gaussian codebook prefixes and
  identical epoch batch permutations, initially seed 42.
- Historical VQ/RVQ baselines reused only after exact source, tokenizer, data,
  initialization and batch-order comparability checks.
- **19 additional runs** cover five MS schedules, loss weighting, beta,
  initialization, approximate rate matching and selected seed-43/44 repeats.
- Checkpoints selected by frozen validation reconstruction CE. Test evaluated
  after choices were frozen. All **22 selected checkpoints** reproduced validation
  metrics; decoding from saved indices alone had zero prediction disagreements.

These are reconstruction metrics; exp(CE) is reconstruction perplexity. The earlier
autoregressive project inspected WikiText-2 test during development, so final test
results here are held out within this study, rather than a globally untouched
external benchmark.

## Results

Original full-data comparison:

| Model | Validation CE | Token accuracy | Nominal bits/token |
|---|---:|---:|---:|
| VQ-VAE | 4.885 | 33.80% | 9 |
| RVQ-VAE, 2 stages | 1.984 | 63.10% | 18 |
| RVQ-VAE, 3 stages | 0.642 | 87.04% | 27 |

Primary multiscale comparison and selected controls:

| Configuration | Nominal bits/token | Validation CE | Token accuracy |
|---|---:|---:|---:|
| MS-1 | 16.875 | 3.032 | 53.68% |
| MS-2 | 12.375 | 3.556 | 47.96% |
| MS-3 | 12.9375 | 3.494 | 49.57% |
| MS-4 | 14.625 | 3.244 | 50.33% |
| MS-5 | 9.5625 | 4.092 | 43.60% |
| MS-4-kmeans | 14.625 | 2.768 | 54.54% |
| RATE-RVQ2-K64 | 12 | 2.876 | 49.88% |
| RATE-VQ1-K1024 | 10 | 5.029 | 33.40% |

**Selected MS setting:** scales **(16, 64, 128)**, separate 512-entry codebooks,
training-residual k-means initialization, original summed losses and beta=0.25.
It uses **14.625 nominal bits/token**, achieves validation CE **2.768 / 54.54%**,
and test CE **2.812 / 54.43%**. Across three seeds, validation accuracy is
**54.13% ± 0.48 percentage points SD**. This is a validation-selected setting;
the fixed historical baselines received less hyperparameter exploration.

![Validation accuracy versus nominal rate](experiments/figures/accuracy_vs_rate.png)
*Primary seed-42 comparison. The lossless reference stores original BPE IDs at
15 theoretical fixed-width bits/token; learned models incur reconstruction error.*

![Observed rate–distortion frontiers](experiments/figures/pareto_frontier.png)
*The auxiliary frontier includes approximate-rate controls and one-factor
ablations. Lines connect observed points; they do not measure intermediate rates.*

## Findings and limitations

- **MS-RVQ did not establish a universal advantage.** Ordinary 12-bit RVQ
  outperformed primary MS-2/MS-3 on both accuracy and CE at lower nominal cost.
  MS-5 outperformed the tested 10-bit single-codebook VQ configuration.
- Initialization mattered: k-means raised MS-4 validation accuracy from 50.33%
  to 54.54%, with active codes changing from `[38,122,166]` to `[111,279,311]`.
  Assignment distributions remain concentrated; activity alone is not balance.
- **Exact 128-token sequence reconstruction remained 0%.** Rare and unseen
  tokens remain a major weakness. Average token accuracy does not imply readable,
  exact or semantically faithful text recovery.
- Nominal rate is **not encoded bitstream length**. No bit packing or entropy
  coder was implemented; actual int64 archives and roughly 100 MB of float32
  model parameters are accounted for separately. No actual compression advantage
  was established.
- Coarse codes have not been shown to be semantic. Prefix-only decoding uses a
  decoder trained on all codes. There is no contextual encoder/decoder, nested
  progressive training, learned latent prior or complete NCM reproduction.
- Three seeds cover the selected MS setting and VQ control; other configurations
  remain single-seed results. Three epochs establish a matched budget, not convergence.

![Codebook utilization](experiments/figures/codebook_utilization.png)
*Frozen validation active-code counts and assignment perplexity. Stage resolutions
differ across schedules; the selected k-means setting is included.*

![Progressive reconstruction](experiments/figures/progressive_reconstruction.png)
*Prefix inference with the full-code-trained decoder; this is an inference
diagnostic. Coarse-to-fine token recovery does not establish semantic concepts.*

![Training and validation learning curves](experiments/figures/learning_curves.png)
*Frozen end-of-epoch train/validation metrics, separated from online pre-update
training diagnostics. Additional figures include residual errors and assignments.*

The [complete experimental report](docs/EXPERIMENTAL_REPORT.md) retains all
comparisons, negative results, frequency groups, residuals, runtime, text examples
and methodological limits. [Metrics](experiments/metrics/),
[all nine figures](experiments/figures/) and
[reconstruction examples](experiments/reconstructed_examples/) are available.
Earlier synthetic instability and the confounded initialization/learning-rate
changes are documented in [experimental history](docs/EXPERIMENTAL_HISTORY.md).

## Install and run

Tested with Python 3.12. Activate the new environment before running commands:

```sh
git clone https://github.com/mamadoufoune6-spec/discrete-latent-representations.git
cd discrete-latent-representations
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

For the recorded CUDA build, install `torch==2.11.0` from
`https://download.pytorch.org/whl/cu128` before the requirements file. CPU execution
is supported. Dataset preparation is explicit and downloads data only with this flag:

```sh
python scripts/prepare_data.py --download
```

To reuse compatible cached Arrow files, set `TEXT_REPRESENTATIONS_CACHE` to the
datasets cache directory and omit `--download`. No corpus is bundled.

Forward/backward checks at the recorded dimensions, without optimizer training:

```sh
python src/train_vqvae.py --family vq --smoke-only --device cpu --output runs/smoke-vq
python src/train_vqvae.py --family rvq --stages 2 --smoke-only --device cpu --output runs/smoke-rvq
python src/train_vqvae.py --family ms --scales 16 64 128 --smoke-only --device cpu --output runs/smoke-ms
```

Train each architecture on a prefix pilot; use `--train-tokens 0
--validation-tokens 0` for all complete official windows:

```sh
python src/train_vqvae.py --family vq --epochs 3 --output runs/vq
python src/train_vqvae.py --family rvq --stages 2 --epochs 3 --output runs/rvq
python src/train_vqvae.py --family ms --scales 16 64 128 --initialization kmeans --epochs 3 --output runs/ms
```

Full recorded recipes and evaluation/plotting commands are in
[REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md). Full manifests start extensive new
training; they were **not rerun during release preparation**. Fresh output
directories are required. Historical checkpoints remain local and are excluded
from Git; evaluating a new clone requires retraining or supplying compatible weights.

## Implementation, attribution and future work

The core quantisation architectures were implemented by the repository author
with educational guidance. AI-assisted development was used for auxiliary training
infrastructure, automated experimentation, verification, plotting and documentation.
Cleanup removed toy entry points, normalized filenames and added docstrings while
preserving the original class ASTs and verified forward/gradient behavior.

Six separate architecture modules show the progression from VQ to RVQ to MS-RVQ.
Small duplicated encoder/decoder definitions in VQ/RVQ preserve the original
learning progression and initialization behavior. See [provenance](docs/provenance.json)
and [release verification](docs/RELEASE_VERIFICATION.md).

Future work includes closer rate matching for the selected MS configuration,
better utilization, actual packed/entropy-coded storage, contextual encoders and
decoders, and hierarchical latent prediction. These remain unfinished.

Original research is credited in [REFERENCES.md](docs/REFERENCES.md): VQ-VAE,
classical multistage quantization, SoundStream, VAR, NCM, WikiText and BPE.
The [standalone BPE project](https://github.com/mamadoufoune6-spec/BPE-Tokenizer)
and [earlier autoregressive model](https://github.com/mamadoufoune6-spec/BPE-Autoregressive-Transformer)
provide related background.

Original code is [MIT licensed](LICENSE). Dataset-derived material retains its
upstream licensing and attribution; see [NOTICE.md](NOTICE.md).
