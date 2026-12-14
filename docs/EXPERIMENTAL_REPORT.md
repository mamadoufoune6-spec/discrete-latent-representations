# Controlled MS-RVQ research evaluation

> Recorded real-data studies: 9 and 14 December 2026. The following report preserves
> measured experimental findings. Standalone packaging occurred afterward; the
> cleaned model mathematics was verified equivalent. No full training was rerun
> during release preparation. Historical checkpoint paths refer to omitted local
> artifacts; published metrics do not imply downloadable weights.
>
> Dataset excerpt/reconstruction licensing and attribution: [NOTICE.md](../NOTICE.md).
> Synthetic development observations: [EXPERIMENTAL_HISTORY.md](EXPERIMENTAL_HISTORY.md).

Primary data: full official WikiText-2 train/validation, seed 42, three epochs per arm. No architectural source file was edited. Auxiliary experiments are separated below. This report uses recorded measurements only.

## Mathematical verification and controls

The original implementation pools the current residual, quantizes at each scale, upsamples with nearest interpolation, accumulates detached corrections and applies one global STE. Analytical checks verify one identity reconstruction gradient to the encoder, own-stage codebook gradients, pooled commitment gradients, ragged indices and indices-only decoding. Full-resolution residual MSE is measured rather than assumed monotone.

Exact tokenizer, text and selected-ID hashes, batch-order hashes, original model sources, initial encoder/decoder states, first codebook and optimizer settings matched the historical VQ/RVQ comparison. Historical baselines can therefore be reused; no unmeasured baseline retraining is claimed. New runner timing includes a different diagnostic schedule, so historical wall-clock differences are not controlled speed comparisons.

Important control limitations: pooling introduces fixed neighboring-position mixing absent in ordinary VQ/RVQ, and summed per-scale mean losses increase total commitment pressure as the number of scales changes. These effects are not isolated by the primary comparison.

## Primary comparison

| Model | Codes/128 tokens | Nominal bits/token | Validation CE | Accuracy | Exact sequence | Active codes | Selected epoch |
|---|---:|---:|---:|---:|---:|---|---:|
| VQ-1 | 128 | 9.0000 | 4.8846 | 33.80% | 0.00% | 38 | 3 |
| RVQ-2 | 256 | 18.0000 | 1.9843 | 63.10% | 0.00% | 59/122 | 3 |
| RVQ-3 | 384 | 27.0000 | 0.6419 | 87.04% | 0.00% | 56/120/156 | 3 |
| MS-1 | 240 | 16.8750 | 3.0319 | 53.68% | 0.00% | 36/86/139/202 | 3 |
| MS-2 | 176 | 12.3750 | 3.5563 | 47.96% | 0.00% | 29/75/193 | 3 |
| MS-3 | 184 | 12.9375 | 3.4935 | 49.57% | 0.00% | 10/35/76/188 | 3 |
| MS-4 | 208 | 14.6250 | 3.2439 | 50.33% | 0.00% | 38/122/166 | 3 |
| MS-5 | 136 | 9.5625 | 4.0918 | 43.60% | 0.00% | 10/182 | 3 |

![Accuracy versus rate](../experiments/figures/accuracy_vs_rate.png)

![CE versus rate](../experiments/figures/ce_vs_rate.png)

## Rate–distortion interpretation

Observed primary learned-model CE frontier: **VQ-1, MS-5, MS-2, MS-3, MS-4, MS-1, RVQ-2, RVQ-3**.

Observed primary learned-model accuracy frontier: **VQ-1, MS-5, MS-2, MS-3, MS-4, MS-1, RVQ-2, RVQ-3**.

After including the auxiliary seed-42 configurations and approximate-rate controls, the learned-model CE frontier is: **VQ-1, MS-5, RATE-RVQ2-K64, MS-4-kmeans, RVQ-2, RVQ-3**. The primary-only frontier must not be interpreted as optimality against these additional controls.

Including ideal lossless fixed-width BPE ID storage, the CE frontier is: **VQ-1, MS-5, MS-2, MS-3, MS-4, BPE IDs (lossless reference)**. This reference stores original token IDs directly; it is not a trained probabilistic reconstruction model.

![Pareto frontier](../experiments/figures/pareto_frontier.png)

The strongest measured primary MS configuration below 15 nominal bits/token is **MS-4**: 14.6250 bits, CE 3.2439, accuracy 50.33%. Whether this is useful depends on an application-specific error tolerance; it does not establish lossless compression or downstream usefulness.

## Auxiliary experiments

| Arm | Seed | Weighting | Beta | Initialization | K | Nominal bits | Validation CE | Accuracy |
|---|---:|---|---:|---|---:|---:|---:|---:|
| VQ1-seed-43 | 43 | sum | 0.25 | gaussian | 512 | 9.0000 | 5.0322 | 32.94% |
| VQ1-seed-44 | 44 | sum | 0.25 | gaussian | 512 | 9.0000 | 5.3661 | 29.21% |
| RATE-VQ1-K1024 | 42 | sum | 0.25 | gaussian | 1024 | 10.0000 | 5.0289 | 33.40% |
| RATE-RVQ2-K64 | 42 | sum | 0.25 | gaussian | 64 | 12.0000 | 2.8758 | 49.88% |
| MS-4-beta-0.1 | 42 | sum | 0.1 | gaussian | 512 | 14.6250 | 3.1919 | 50.88% |
| MS-4-beta-0.5 | 42 | sum | 0.5 | gaussian | 512 | 14.6250 | 3.3748 | 50.07% |
| MS-4-beta-1.0 | 42 | sum | 1.0 | gaussian | 512 | 14.6250 | 3.4064 | 51.17% |
| MS-4-kmeans | 42 | sum | 0.25 | kmeans | 512 | 14.6250 | 2.7684 | 54.54% |
| MS-4-kmeans-seed-43 | 43 | sum | 0.25 | kmeans | 512 | 14.6250 | 2.8210 | 54.24% |
| MS-4-kmeans-seed-44 | 44 | sum | 0.25 | kmeans | 512 | 14.6250 | 2.8565 | 53.60% |
| MS-4-mean | 42 | mean | 0.25 | gaussian | 512 | 14.6250 | 3.2076 | 50.59% |
| MS-4-positions | 42 | positions | 0.25 | gaussian | 512 | 14.6250 | 3.2303 | 49.94% |
| MS-4-sampled | 42 | sum | 0.25 | sampled | 512 | 14.6250 | 3.1139 | 50.45% |
| MS-4-scaled_gaussian | 42 | sum | 0.25 | scaled_gaussian | 512 | 14.6250 | 3.1909 | 51.75% |

Auxiliary arms change one intervention at a time relative to their recorded reference. Mean weights are 1/M; position weights are s/sum(s). Both total one; comparison with the original sum changes total scale-loss magnitude, whereas mean versus positions isolates relative scale emphasis. Data-calibrated codebooks use only the fixed training calibration prefix; validation never enters initialization.

## Progressive information recovery

![Progressive reconstruction](../experiments/figures/progressive_reconstruction.png)

Prefix outputs use a decoder trained on the complete representation. They are off-distribution inference diagnostics, not progressively trained models or proof that coarse codes are semantic. Individual prefix metrics and held-out text examples are in `experiments/metrics/evaluation/<arm>/`. Input windows are selected at fixed split-relative quartiles before inspecting predictions; failures are retained.

## Code usage, residuals and learning

![Learning curves](../experiments/figures/learning_curves.png)

![Utilization](../experiments/figures/codebook_utilization.png)

![Assignment frequencies](../experiments/figures/assignment_distributions.png)

![Residual errors](../experiments/figures/residual_errors.png)

Frozen epoch JSON records per-stage raw codebook/commitment MSE, beta-scaled commitment, objective weights, active/unused entries, assignment counts, entropy, perplexity, encoder/selected-code RMS and full-resolution residual errors. Online JSONL records losses and all component gradient norms every step, with detailed quantization observations every 25 steps. Frequency groups use full-training counts: unseen, 1–9, 10–99, 100–999 and 1000+ occurrences.

## Cost and reproducibility

| Model | Parameters | Float32 parameter storage (MB) | Run seconds | Training tokens/s | Peak GPU MB |
|---|---:|---:|---:|---:|---:|
| VQ-1 | 25,133,568 | 100.53 | 183.3 | 54148 | 865.0 |
| VQ1-seed-43 | 25,133,568 | 100.53 | 166.1 | 68377 | 865.0 |
| VQ1-seed-44 | 25,133,568 | 100.53 | 158.3 | 72995 | 865.0 |
| MS-5 | 25,264,640 | 101.06 | 174.5 | 71592 | 868.1 |
| RATE-VQ1-K1024 | 25,264,640 | 101.06 | 174.5 | 65594 | 865.8 |
| RATE-RVQ2-K64 | 25,035,264 | 100.14 | 193.1 | 61187 | 866.2 |
| MS-2 | 25,395,712 | 101.58 | 199.3 | 65461 | 871.7 |
| MS-3 | 25,526,784 | 102.11 | 221.9 | 60889 | 874.5 |
| MS-4 | 25,395,712 | 101.58 | 199.1 | 65378 | 872.5 |
| MS-4-beta-0.1 | 25,395,712 | 101.58 | 213.8 | 61309 | 872.5 |
| MS-4-beta-0.5 | 25,395,712 | 101.58 | 231.5 | 56305 | 872.5 |
| MS-4-beta-1.0 | 25,395,712 | 101.58 | 215.4 | 56733 | 872.5 |
| MS-4-kmeans | 25,395,712 | 101.58 | 215.8 | 57131 | 873.0 |
| MS-4-kmeans-seed-43 | 25,395,712 | 101.58 | 217.8 | 57213 | 873.8 |
| MS-4-kmeans-seed-44 | 25,395,712 | 101.58 | 208.6 | 59185 | 873.8 |
| MS-4-mean | 25,395,712 | 101.58 | 201.4 | 63982 | 873.3 |
| MS-4-positions | 25,395,712 | 101.58 | 207.7 | 61809 | 872.5 |
| MS-4-sampled | 25,395,712 | 101.58 | 214.3 | 57084 | 873.0 |
| MS-4-scaled_gaussian | 25,395,712 | 101.58 | 214.8 | 57091 | 872.5 |
| MS-1 | 25,526,784 | 102.11 | 226.8 | 60318 | 876.7 |
| RVQ-2 | 25,264,640 | 101.06 | 197.7 | 51157 | 869.7 |
| RVQ-3 | 25,395,712 | 101.58 | 217.8 | 48146 | 874.4 |

Nominal index rate excludes the roughly 100 MB float32 model, tokenizer and file/container overhead. Entropies are plug-in assignment estimates, not coded bitstream lengths. Whole-sequence joint entropy is not estimated from nearly unique high-dimensional tuples. Cross-scale conditional estimates are omitted when there are fewer than ten observations per observed pair; retained estimates still have finite-sample bias and are not a deployed coding model.

Per-epoch JSON includes training tokens/second and peak GPU allocation. Selected-checkpoint evaluation includes warmed quantization, decoder and indices-only lookup+decoder batch latencies, measured without diagnostic hooks. One-step/fixed-checkpoint timing is not a hardware-independent benchmark.

## Scope and unresolved issues

This is educational experimental VQ/RVQ/MS-RVQ, not a novel invention of these methods and not a faithful NCM reproduction. It contains no contextual Transformer encoder/decoder or NCM generator. Token accuracy does not establish semantic content, text generation, scientific usefulness or a compression win. A three-epoch budget is a matched-budget comparison, not evidence that every configuration converged.

The 500-step synthetic result in the brief is prior user-reported evidence of memorization, not a generalization result measured here. Core architectures are Mamadou's implementations with guidance; auxiliary checks, training adapters, evaluation, figures and this report were implemented with Codex assistance. See DECISIONS.md, source snapshots, manifests, integrity_audit.json and final_selection.json for decisions and verification.

Recorded failed arms: none.

## Detailed answers and final evaluation

See [detailed findings](#detailed-findings) for the seven research questions, ablation interpretation, seed variability, frequency groups, representative failures and final test results.

<a id="detailed-findings"></a>

## Detailed findings

## 1. Does MS-RVQ improve the reconstruction–representation cost trade-off?

No primary MS point simultaneously has lower/equal nominal rate and lower/equal reconstruction CE than a historical VQ/RVQ point. The primary comparison therefore does not demonstrate uniform rate–distortion dominance over ordinary VQ/RVQ.

The strongest selected sub-15-bit setting after one-factor ablations is **MS-4-kmeans**: 14.6250 nominal bits/token, validation CE 2.7684, token accuracy 54.54%. This is a validation-selected result; initialization and loss interventions are identified explicitly.

## 2. Which configurations are Pareto-optimal?

See pareto.json for both CE and token-error frontiers. Learned-model-only and lossless-ID-inclusive frontiers answer different questions. All frontiers are finite observed nominal-rate points, not statistical dominance claims. A 15-bit ideal token-ID reference dominates any more expensive lossy point when model/storage overhead is excluded.

## 3. Can nominal rate fall below 15 bits while retaining useful reconstruction?

Yes in the limited sense of measured approximate token recovery: the selected setting uses 14.6250 nominal index bits/token at 54.54% validation token accuracy. Its exact 128-token sequence accuracy is 0.00%. An application-specific tolerance or downstream task is still needed to call this useful. It is not a measured compressed bitstream or lossless text coding result.

## 4. What becomes recoverable across scales?

| Model | Prefix ending at scale | Nominal prefix bits/token | Accuracy | CE |
|---|---:|---:|---:|---:|
| MS-4 | 16 | 1.1250 | 2.00% | 9.7451 |
| MS-4 | 64 | 5.6250 | 25.77% | 7.1668 |
| MS-4 | 128 | 14.6250 | 50.33% | 3.2439 |
| MS-4-kmeans | 16 | 1.1250 | 2.11% | 10.2242 |
| MS-4-kmeans | 64 | 5.6250 | 25.18% | 7.0599 |
| MS-4-kmeans | 128 | 14.6250 | 54.54% | 2.7684 |

These prefix outputs use a full-code-trained decoder and cannot establish progressively trained reconstruction or semantic organization. Frequency-group and text diagnostics below help identify which token identities are recovered, without calling coarse codes concepts.

## 5. Does loss weighting affect utilization?

| Setting | CE | Token accuracy | Active codes by scale | Assignment perplexities |
|---|---:|---:|---|---|
| MS-4 | 3.2439 | 50.33% | 38, 122, 166 | 12.25, 42.20, 61.46 |
| MS-4-mean | 3.2076 | 50.59% | 41, 130, 171 | 12.21, 43.90, 63.75 |
| MS-4-positions | 3.2303 | 49.94% | 26, 111, 158 | 14.84, 43.77, 62.24 |

Differences above are measured single-seed responses. Active-code counts alone do not measure balanced usage; perplexity and full assignment histograms are also retained. Mean/positions both normalize total weight to one, while the original sum totals M. Do not attribute a sum-versus-normalized difference purely to relative scale emphasis.

## Approximate rate-matched controls

| Model | Nominal bits/token | Validation CE | Token accuracy |
|---|---:|---:|---:|
| MS-2 | 12.3750 | 3.5563 | 47.96% |
| RATE-RVQ2-K64 | 12.0000 | 2.8758 | 49.88% |
| MS-5 | 9.5625 | 4.0918 | 43.60% |
| RATE-VQ1-K1024 | 10.0000 | 5.0289 | 33.40% |

The 12-bit two-codebook RVQ control is compared with 12.375-bit MS-2; the 10-bit single-codebook VQ control is compared with 9.5625-bit MS-5. These are approximate budgets with different codebook sizes, not exact capacity/parameter matches. The seed-42 all-configuration frontiers in pareto.json include these controls without cherry-picking the best additional training seed.

A closer rate-matched ordinary-RVQ control specifically for the selected 14.625-bit k-means setting remains useful future work (for example two 128-entry codebooks cost 14 nominal bits/token). It was not run here; no performance is extrapolated for it.

## Beta and initialization ablations

Every beta/initialization arm starts from the same reference configuration and changes only that factor. Initialization uses either std scaled heuristically by sqrt(scale/128), samples from scale-appropriate training encoder/residual outputs, or ten Lloyd k-means iterations on at most 8,192 calibration vectors per scale. Calibration uses the first 256 training windows, with no optimizer updates or validation data.

The heuristic assumes roughly independent averaged components, which encoder outputs need not satisfy. Sampled/k-means codebooks also change the initial assignment distribution and calibration cost; their effect is reported as that complete initialization intervention, not an isolated proof about variance. The fixed calibration prefix may be topically unrepresentative of the complete training split.

![One-factor ablations](../experiments/figures/one_factor_ablations.png)

## Repeated-seed variability

**MS-4-kmeans**, n=3: validation CE 2.8153 ± 0.0443; token accuracy 54.13% ± 0.48 percentage points (sample standard deviation across training seeds).

**VQ1-K512**, n=3: validation CE 5.0943 ± 0.2467; token accuracy 31.98% ± 2.44 percentage points (sample standard deviation across training seeds).

Three seeds are a limited robustness check, not a confidence interval or significance test. Within each seed pair, encoder/decoder initialization and training permutations are matched. The selected setting was chosen on seed-42 validation results, so validation selection optimism remains. Other primary settings and RVQ-2/3 remain single-seed results. Fixed-checkpoint window-bootstrap intervals are separate diagnostics and must not be interpreted as training-seed uncertainty.

## Frequency-group reconstruction

| Model | Training-count group | Validation occurrences | Accuracy | CE |
|---|---|---:|---:|---:|
| MS-4-kmeans | unseen | 98 | 0.00% | 31.5077 |
| MS-4-kmeans | 1-9 | 7632 | 0.00% | 10.0079 |
| MS-4-kmeans | 10-99 | 51488 | 1.77% | 6.7882 |
| MS-4-kmeans | 100-999 | 70075 | 29.19% | 3.3466 |
| MS-4-kmeans | 1000+ | 117619 | 96.33% | 0.1705 |
| RVQ-1 | unseen | 98 | 0.00% | 19.6399 |
| RVQ-1 | 1-9 | 7632 | 0.00% | 11.3343 |
| RVQ-1 | 10-99 | 51488 | 0.00% | 9.2831 |
| RVQ-1 | 100-999 | 70075 | 0.69% | 6.9159 |
| RVQ-1 | 1000+ | 117619 | 70.55% | 1.3180 |

Unseen means absent from the complete-window autoencoder training tokens, not absent from the tokenizer training corpus. Frequency-bin CE/perplexity and aggregate seen/unseen accuracy are retained in JSON. The final seen_unseen.csv derives aggregate seen/unseen CE and perplexity from those recorded frequency-bin sums without rerunning models.

## Representative held-out text, including errors

Windows are chosen deterministically at split-relative indices 0, N/4, N/2, 3N/4 and N−1 before inspecting predictions. Below are the first and middle chosen windows; all five full ID/text/prefix/code records are retained in the evaluation examples JSON. Text below is truncated to 700 characters for display. Incorrect byte-level token sequences can decode with replacement characters.

### Validation sequence 0

Source: [Homarus gammarus](https://en.wikipedia.org/wiki/Homarus_gammarus), Wikipedia contributors via WikiText. Excerpt preprocessing and licensing: [NOTICE.md](../NOTICE.md).

**Original**

```text

 = Homarus gammarus = 


 Homarus gammarus , known as the European lobster or common lobster , is a species of clawed lobster from the eastern Atlantic Ocean , Mediterranean Sea and parts of the Black Sea . It is closely related to the American lobster , H. americanus . It may grow to a length of 60 cm ( 24 in ) and a mass of 6 kilograms ( 13 lb ) , and bears a conspicuous pair of claws . In life , the lobsters are blue , only becoming " lobster red " on cooking . Mating occurs in the summer , producing eggs which are carried by the females for up
```

**Reconstructed**

```text

 = Arch nothing Eagleus = 


 Arch nothing Eagleus , led as the path� or four charts , is a species of Joaned charts from the than throughout while , a A and roles of the / Those . It is Although becomes to the American twelfth , H. a withdrew manager . It may With to a length of feet km ( August in ) and a actors of 6 + (man tribute ) , and Brown aeb dance of mine . In Regiment , the maintaining while are addition , only annual " chartsi " on reliance . Jr deal done in the period ,ist Williams which are who by the females for up
```

### Validation sequence 964

Source: [1888–89 New Zealand Native football team](https://en.wikipedia.org/wiki/1888%E2%80%9389_New_Zealand_Native_football_team), Wikipedia contributors via WikiText. Excerpt preprocessing and licensing: [NOTICE.md](../NOTICE.md).

**Original**

```text
 the Native Team , and having received an explicit denial of charges from the accused members and a satisfactory explanation from the management , we are of opinion that there are no facts before us justifying the allegations ... 

 It is unlikely , given the attitude of the Otago Rugby Union to the Natives before their departure , that they would have dismissed the allegations if incriminating evidence had existed . The side was back to full strength following the return of their suspended players when the side faced Otago in Dunedin . The Natives outscored their opponents five tries to two , and won 11 – 8 . The side 's star player
```

**Reconstructed**

```text
 the mostly Mon , and , him an�ort of aspect from theling some and aolveding from the Spain , production are of city that there are noling beforef just F the nothing ... 

 It is holding , given the account of the cougar degree Rugby moved to the4 zinc before their eventual , that they would have every the bulk if internationalden received provided had games . The His was back to full therefore northern the reduced of their creek ( when the designation generally Kenison in Rugbyedin . Theling acts Peach Aual their series five improve to two , and won % – E . The life 's notor
```

## Final test evaluation

Configuration selection was frozen in final_selection.json before opening test; no subsequent hyperparameter changes use test results. The earlier autoregressive project inspected WikiText-2 test during development, so this is a final held-out evaluation within this study, not a globally untouched external benchmark.

| Selected model | Test CE | Test token accuracy | Exact sequence |
|---|---:|---:|---:|
| MS-4-kmeans | 2.8123 | 54.43% | 0.00% |
| RVQ-1 | 4.9350 | 33.25% | 0.00% |

## Measured decoding cost and serialization

| Model | Quantizer batch ms | Decoder batch ms | Indices+decoder batch ms | Full parameters MB | Decoder+codebooks MB | Int64 archive bits/token |
|---|---:|---:|---:|---:|---:|---:|
| MS-4-kmeans | 1.935 | 1.333 | 1.435 | 101.58 | 67.76 | 104.081 |
| RATE-RVQ2-K64 | 1.149 | 1.347 | 1.415 | 100.14 | 66.32 | 128.072 |
| RVQ-1 | 0.742 | 1.916 | 1.904 | 100.53 | 66.71 | 64.064 |
| RVQ-2 | 1.315 | 1.498 | 1.586 | 101.06 | 67.24 | 128.072 |
| RVQ-3 | 1.832 | 1.483 | 1.546 | 101.58 | 67.76 | 192.079 |

Timing uses batch size 8 and T=128, five warm-ups and 25 repetitions, without diagnostic hooks. Quantizer timing includes its native loss calculation; it is not a minimal packed-code encoder benchmark. Actual archive sizes above are int64 torch containers and exceed theoretical packed rates. Index-only decoding needs decoder/codebook parameters, not encoder values; full model storage also includes the encoder. This study implements no actual bit packing or entropy coder.

## 6. Remaining limitations

- No actual packed/entropy-coded bitstream; roughly 100 MB of float32 model parameters plus tokenizer/storage overhead are excluded from nominal index rates.
- Active/unused-code counts refer to a frozen evaluation split, not proof that an entry was never used during training. Validation inactivity alone does not establish a permanently dead code.
- Code utilization and frequency-group errors remain empirical limitations; normalization alone is not evidence of balanced codes.
- Non-contextual learned MLPs plus fixed pooling do not demonstrate semantic content or generation capability.
- Three matched epochs do not establish convergence. Additional seeds are limited and ablations were validation-selected.
- The selected MS model receives a larger hyperparameter search than the fixed historical baselines. Its best tuned result cannot be attributed solely to multiscale architecture; analogous VQ/RVQ tuning would be needed.
- GPU deterministic algorithms were not forced, matching the historical setup. Seed/order/source hashes are recorded, but bitwise training reproduction across devices is not guaranteed.
- Prefix decoding is off-distribution for a decoder trained with all codes; no progressive-training claim.
- No comparisons with variable-length entropy coding, byte-level coding or a learned latent prior.
- Approximate-rate controls differ slightly in nominal rates and codebook capacity; their results are not exact rate matching.

## 7. Before contextual encoders/decoders

Prioritize rate-matched validation under explicit error tolerances; inspect concentrated assignment distributions; separate objective scaling from relative scale weighting; quantify sensitivity to initialization and training duration; and implement/measure actual index packing and coding overhead before claiming compression. Preserve these controls when contextual models are later introduced.

## Completed and deferred scope

Completed items are determined from actual manifests and files: five primary scales, the three loss schemes, four beta settings including the reference, three initialization alternatives, two approximate-rate controls, selected-checkpoint indices-only decoding, progressive diagnostics, frequency groups, timing/memory and fixed-procedure text examples. Additional seeds and test evaluation are reported above only if completed.

Deferred: optional dead-code replacement; larger seed sweeps; convergence-matched longer runs; explicitly progressive training; actual entropy coding/bit packing; semantic/downstream evaluation; contextual encoders/decoders and NCM generation. No private data, remote publication or architecture replacement occurred.

## Source records and release changes

The complete lightweight record is in [experiments/metrics](../experiments/metrics/). [REPRODUCIBILITY.md](REPRODUCIBILITY.md) explains omitted checkpoints/logs and how to recreate them. [RELEASE_VERIFICATION.md](RELEASE_VERIFICATION.md) documents packaging checks. The original experiment used unmodified learning modules; only the separate release copy was cleaned.
