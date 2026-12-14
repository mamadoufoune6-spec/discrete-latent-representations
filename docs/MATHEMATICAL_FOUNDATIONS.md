# Mathematical foundations and verification

Let encoder outputs be Z in R^(B x T x D). For scale s, P_s is adaptive average
pooling to s positions and U_s is nearest-neighbor upsampling to T positions.
For the requested scales, s divides T=128, so pooling uses non-overlapping equal
bins and upsampling repeats each selected vector T/s times.

## Original MS-RVQ forward and gradient paths

At stage m:

1. R_0 = Z, and A_m = P_(s_m)(R_(m-1)).
2. I_m[b,j] = argmin_k ||A_m[b,j] - E_m[k]||².
3. Q_m = E_m[I_m], shape [B,s_m,D].
4. C_m = U_(s_m)(Q_m), shape [B,T,D].
5. R_m = R_(m-1) - stop_gradient(C_m).
6. Q_total = sum_m stop_gradient(C_m).
7. Z_ST = Z + stop_gradient(Q_total - Z).

The stored indices are a list of [B,s_m] tensors, not a rectangular [B,T,M]
array. Each list element must retain its own scale and sequence order. Code-only
reconstruction computes sum_m U_(s_m)(E_m[I_m]) and passes that sum directly to
the trained decoder. It does not need encoder values or continuous residuals.
Small float32 differences from subtraction/addition in STE are measured.

The global STE has dZ_ST/dZ = I and dZ_ST/dE_m = 0 for reconstruction gradients.
It therefore supplies one encoder reconstruction gradient, not M copies.
Detaching each correction also prevents a later stage's auxiliary loss from
updating an earlier codebook through its residual contribution.

The existing stage quantizer itself returns an STE vector. Its contribution is
detached by the outer multiscale accumulator; it does not create an additional
reconstruction path. Its quantization loss retains the required gradient paths.

The stage objective is:

L_m = mean(||stop_gradient(A_m)-Q_m||²)
      + beta * mean(||A_m-stop_gradient(Q_m)||²).

The codebook term updates selected entries of E_m. The commitment term reaches
the encoder through pooling. The encoder contribution is

2*beta/(B*s_m*D) * P_(s_m)^T(A_m-Q_m).

Because residual corrections are detached, dR_(m-1)/dZ is the identity. The
gradient from all scale commitments therefore adds through their respective
pooling adjoints. Analytical checks compare these gradients and own-stage
codebook gradients explicitly, using nonconstant random cotangents for the STE.

## Loss weighting interventions

The original total objective is CE(decoder(Z_ST), X) + sum_m L_m.
The per-scale L_m are means. Equal scale weights do not mean equal weight per
latent position: a coarse position contributes to a mean with fewer positions.

- **sum:** w_m=1; total auxiliary weight M, preserves the author's implementation.
- **mean:** w_m=1/M; equal scale emphasis and total auxiliary weight one.
- **positions:** w_m=s_m/sum_j(s_j); equivalent to an average over all latent
  positions, while preserving each stage's existing mean and beta.

Mean versus positions controls total weight while redistributing emphasis.
Sum versus either normalized scheme also changes objective magnitude relative to
reconstruction. All schemes weight both codebook and commitment components.
Beta-only ablations change commitment pressure while keeping raw codebook weight.
The experiment adapter reweights the original returned losses; it changes no
nearest-neighbor assignments, residual equations, STE or model source file.

## Residual approximation error

For equal pooling bins,

||R-U_s(Q)||² = ||R-U_s(P_s R)||² + (T/s)*||P_s R-Q||².

Thus nearest-code selection minimizes approximation error over the available
piecewise-constant corrections for that stage, but is not guaranteed to beat
applying zero correction: zero may not belong to the codebook. The actual
full-resolution MSE before and after every correction is recorded. Increasing
residual MSE or worsening prefix accuracy is not automatically an implementation
bug; prefix decoding also uses a decoder trained for the full representation.

## Representation cost and entropy

For K entries per codebook, the nominal fixed-width index cost is

ceil(log2 K) * sum_m s_m / T bits per original BPE token.

At K=512, the five primary rates are 16.875, 12.375, 12.9375, 14.625 and 9.5625.
Original BPE token IDs need ceil(log2 32000)=15 nominal fixed-width bits/token.
These are theoretical packed index counts, not the size of a torch/JSON file.
They exclude the decoder, codebooks, encoder, tokenizer and container overhead.

Assignment entropy is estimated separately at every scale. Summing
(s_m/T)*H(I_m) gives a marginal estimate assuming separate streams; it does not
measure a joint sequence entropy or achieved compression. Sparse high-dimensional
sequence tuples do not support a reliable full joint estimate here. Pairwise
conditional estimates use aligned coarser indices and include a support-size
guard; even retained plug-in estimates are biased finite-sample diagnostics.

## Interpretation limits before contextual models

Pooling mixes neighboring positions, while the original VQ/RVQ bottlenecks act
per token. That is a real architectural difference in the comparison, even
though all learned encoder/decoder layers are shared tokenwise MLP designs.
There is no evidence that pooled codes are semantic concepts. A nominally lower
rate with reconstruction errors is a lossy trade-off, not a lossless compression
win. Contextual encoders/decoders should wait until code utilization, seed
sensitivity, loss weighting and practical storage/coding costs are understood.

## Sources and implementation boundary

See [REFERENCES.md](REFERENCES.md) for research attribution. Core mathematical operations were preserved during cleanup; [architecture_equivalence.json](architecture_equivalence.json) records normalized class-AST equality and exact original-versus-release forward/gradient checks. Dataset excerpts retain the licensing described in [NOTICE.md](../NOTICE.md).
