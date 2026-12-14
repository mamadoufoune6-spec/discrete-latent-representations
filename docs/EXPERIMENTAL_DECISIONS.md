# MS-RVQ study decisions — 14 December 2026

- Scope: educational comparison of reconstruction and representation cost. No
  contextual Transformer, NCM generator, architecture rewrite or GitHub push.
- Source: newly written MS components are in the original learning workspace.
  `rvqvae.py` and `residual_quantisaer.py` are the actual existing filenames;
  resolve these imports rather than changing the author's files to match the brief.
- All original architecture and autoregressive source files remain untouched.
  Infrastructure, experiment adapters and outputs live in this experiment directory.
- Approved total GPU budget: 90 minutes, including selected ablations and seeds.
  Primary work uses a conservative 88-minute wall-time ledger, with allowance for
  preflight and a short pipeline smoke. Cap checks happen between batches.
- Existing VQ/RVQ baselines are reused only after exact tokenizer, selected-token
  and text hashes, batch orders, model-source hashes, encoder/decoder initial
  states, codebook prefix and optimizer settings agree. Preflight passed all checks.
- Primary MS-1 through MS-5 retain the author's summed scale losses, beta=.25,
  Gaussian codebook std=.2, seed 42, three epochs, full official train/validation,
  batch size 8, T=128, D=256, H=512, K=512 and original AdamW settings.
- Each scale uses a mean MSE, so the primary sum gives scales equal loss weight
  despite unequal positions. Ablations: mean uses 1/M; positions uses s/sum(s).
  Both normalize total weight to one. Comparing positions with mean isolates the
  distribution of weight; comparing either with sum also changes total magnitude.
- Pooling is fixed mixing of neighboring positions. Although the learned
  encoder/decoder are per-token MLPs, MS-RVQ's quantizer introduces context mixing.
  This difference from VQ/RVQ is a comparison limitation, not a semantic claim.
- Shared stage-index initialization permits exact prefix matching to old RVQ;
  stage number is not the same as scale resolution across all MS configurations.
- Prefix-only decoding uses the full-representation-trained decoder and is an
  inference diagnostic. It is not progressively trained reconstruction.
- Nominal rate is ceil(log2(K))*sum(scales)/128. No packed bitstream or entropy
  coder exists. Model/codebook storage is reported separately. BPE ID reference
  is lossless only for the token IDs; byte/tokenizer overhead is excluded.
- Use validation for ablation selection. Do not load test until configurations
  are finalized. Test results must never guide further hyperparameter choices.
- Synthetic 500-step results in the brief are user-reported prior evidence; they
  are not newly reproduced research measurements in this study.
- Further experiments will be chosen after primary validation results. Do not
  attribute combined interventions to one cause. Record unrun requests explicitly.

These are historical pre-release study decisions. The later public release was separately authorized.
