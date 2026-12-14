# Published experiment record

- `metrics/`: complete lightweight comparisons for 19 additional arms and three
  historical baselines, including every frozen epoch and checkpoint evaluation.
- `figures/`: nine distinct PNGs, selected from the 27 original PNG/PDF/SVG exports.
  Vector duplicates remain local and can be regenerated with scripts/plot_results.py.
- `reconstructed_examples/`: all fixed-procedure validation examples and the two
  selected final-test example sets, including failures and prefix outputs.

Historical source-hash filenames and checkpoint references describe the original
research layout. They are retained for provenance; they do not mean the release
contains those checkpoints or the unrelated autoregressive model. The cleaned
architecture mappings and equivalence checks are in docs/.

Historical completion/protocol files record the state of the study before its
later public release. No new full research training was performed for packaging.
Original datasets, weights, all 27 exports and step logs remain untouched locally.
