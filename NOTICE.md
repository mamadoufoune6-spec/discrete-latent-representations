# Third-party and dataset notices

The MIT license covers the author's original code and original documentation.
It does not replace upstream licenses for dependencies, dataset content, quoted
examples or other third-party material. No third-party library implementation,
research-paper PDF, pretrained external model or complete dataset is vendored.

## WikiText and Wikipedia-derived material

WikiText was introduced by Stephen Merity, Caiming Xiong, James Bradbury and
Richard Socher. Credit the [WikiText dataset](https://huggingface.co/datasets/Salesforce/wikitext)
and the [original paper](https://arxiv.org/abs/1609.07843), and retain credit to
the Wikipedia contributors who wrote the underlying articles.

The [pinned dataset card](https://huggingface.co/datasets/Salesforce/wikitext/blob/b08601e04326c79dfdd32d625aee71d232d685c3/README.md)
lists `cc-by-sa-3.0` and `gfdl` in its metadata, while its prose links CC BY-SA 4.0.
This upstream version inconsistency is recorded rather than silently replacing
the notice with MIT. Source material retains its upstream terms; license links:
[CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/),
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/),
[GFDL](https://www.gnu.org/licenses/fdl-1.3.html).

The repository includes small fixed-window excerpts and experimental
reconstructions, not the corpus. Reference excerpts were processed by WikiText,
joined with newlines, sliced through the saved BPE tokenizer and displayed as
reconstruction examples. Generated reconstructions are modified outputs and
must not be mistaken for original Wikipedia statements. Attribution to the
source articles is indexed in
[experiments/reconstructed_examples/ATTRIBUTION.json](experiments/reconstructed_examples/ATTRIBUTION.json).
Reuse of these excerpts/adaptations must retain the attribution, indicate changes
and follow the applicable upstream share-alike terms; no additional dataset rights
are granted here. Wikipedia pages may have changed since the dataset snapshot.

The included tokenizer was trained by the author using Hugging Face Tokenizers
on the training split. Its provenance is documented in artifacts/README.md;
inclusion does not relicense underlying dataset content.

## Dependencies and research

PyTorch, Hugging Face Datasets, Hugging Face Tokenizers and optional Matplotlib
are installed separately and retain the licenses/notices supplied with their
distributions. Mathematical ideas are credited in docs/REFERENCES.md. The core
models are educational implementations; no upstream research implementation was
copied into the architecture modules.
