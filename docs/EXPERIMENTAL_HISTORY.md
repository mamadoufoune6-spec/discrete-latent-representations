# Earlier synthetic experiments and instability

This history was supplied by the repository author before the real-data studies.
The small synthetic experiments were not independently rerun for this release.
Treat their numbers as prior user-reported development observations, not new
measurements or controlled causal estimates.

| Development stage | Reported observation |
|---|---|
| Uniform codebook in [-1/K,1/K], lr=1e-3, fixed 16-token batch | Initial loss 10.4362; peak accuracy 93.75%; encoder RMS rose about 0.218 → 44.22; one active code; instability |
| Gaussian std=0.2 **and** lr reduced to 1e-4 | Temporarily 100% accuracy; magnitude growth/collapse delayed, not prevented |
| Add non-affine encoder LayerNorm; retain Gaussian/lr=1e-4 | At 500 steps: 100% accuracy, total loss 0.8299, RMS about 1, 16 active codes |
| Three-stage RVQ, detached corrections/global STE | At 500 steps: 100% accuracy, CE 0.0038, quantization loss 1.9227, total 1.9265, active [15,15,16], RMS about 1 |
| MS-RVQ scales (2,4,8,16), fixed 32 positions | At 500 steps: 100% accuracy, CE 0.0436, quantization loss 0.8707, total 0.9143, active [4,8,14,25] |

Gaussian initialization and learning rate changed together in the second stage.
Their individual causal contributions cannot be separated from that experiment.
LayerNorm stabilized encoder magnitude in the reported small-batch setting; it
did not establish balanced code use or real-data generalization. The subsequent
WikiText experiments still showed concentrated assignment distributions.

The old VQ toy demonstration also mixed pre-update loss with post-update encoder
RMS in its logging. The real-data framework separates pre-update online diagnostics
from frozen end-of-epoch evaluations. Toy training entry points were removed from
the release core; their useful gradient checks live in tests/.

See [EXPERIMENTAL_REPORT.md](EXPERIMENTAL_REPORT.md) for the measured real-data
results, which are preserved separately from these synthetic development reports.
