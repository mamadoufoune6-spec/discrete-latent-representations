# Verified references

Titles, authors, dates and links were checked against the linked primary paper
records or proceedings on 14 December 2026. SoundStream, NCM and the WikiText
paper are cited by their verified arXiv editions rather than an inferred venue.

1. **VQ-VAE.** Aaron van den Oord, Oriol Vinyals and Koray Kavukcuoglu.
   *Neural Discrete Representation Learning.* Advances in Neural Information
   Processing Systems 30, 2017.
   [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2017/hash/7a98af17e63a0ac09ce2e96d03992fbc-Abstract.html),
   [arXiv:1711.00937](https://arxiv.org/abs/1711.00937).
2. **Classical multistage quantization.** Biing-Hwang Juang and Augustine H. Gray Jr.
   *Multiple stage vector quantization for speech coding.* ICASSP 1982, pp. 597–600.
   [DOI:10.1109/ICASSP.1982.1171604](https://doi.org/10.1109/ICASSP.1982.1171604).
   Metadata cross-checked with [DBLP](https://dblp.org/rec/conf/icassp/JuangG82)
   and the author's publication list. RVQ predates contemporary neural codecs.
3. **Neural residual VQ.** Neil Zeghidour, Alejandro Luebs, Ahmed Omran,
   Jan Skoglund and Marco Tagliasacchi.
   *SoundStream: An End-to-End Neural Audio Codec.* arXiv:2107.03312, 2021.
   [Paper](https://arxiv.org/abs/2107.03312). Relevant neural-codec context;
   this repository does not implement SoundStream's audio architecture or losses.
4. **Multiscale/next-scale modeling.** Keyu Tian, Yi Jiang, Zehuan Yuan,
   Bingyue Peng and Liwei Wang.
   *Visual Autoregressive Modeling: Scalable Image Generation via Next-Scale Prediction.*
   Advances in Neural Information Processing Systems 37, 2024, pp. 84839–84865.
   [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2024/hash/9a24e284b187f662681440ba15c416fb-Abstract-Conference.html),
   [arXiv:2404.02905](https://arxiv.org/abs/2404.02905).
   Inspiration for multiscale residual hierarchies; no VAR image generator is implemented.
5. **Future NCM reproduction target.** Hermann Kumbong, Ishan S. Khare,
   Iddah Mlauzi, Andrew Woen, Charles Ding, E. Kelly Buchanan, Simran Arora,
   Azalia Mirhoseini and Christopher Ré.
   *Next-Concept Modeling: Fast, Parallel Coarse-to-Fine Text Generation.*
   arXiv:2610.14162v1, 2026.
   [Paper](https://arxiv.org/abs/2610.14162),
   [authors' implementation](https://github.com/HazyResearch/ncm).
   Full NCM has a multiscale tokenizer and a coarse-to-fine generator. This
   repository implements an educational quantization precursor, without that generator.
6. **WikiText.** Stephen Merity, Caiming Xiong, James Bradbury and Richard Socher.
   *Pointer Sentinel Mixture Models.* arXiv:1609.07843, 2016.
   [Paper](https://arxiv.org/abs/1609.07843),
   [pinned dataset card](https://huggingface.co/datasets/Salesforce/wikitext/blob/b08601e04326c79dfdd32d625aee71d232d685c3/README.md).
7. **BPE in NLP.** Rico Sennrich, Barry Haddow and Alexandra Birch.
   *Neural Machine Translation of Rare Words with Subword Units.* ACL 2016,
   Volume 1: Long Papers, pp. 1715–1725.
   [ACL Anthology](https://aclanthology.org/P16-1162/),
   [DOI:10.18653/v1/P16-1162](https://doi.org/10.18653/v1/P16-1162).
   The saved tokenizer uses Hugging Face byte-level BPE; it is not asserted to
   match every preprocessing choice in this paper.

These methods are established research. Independent implementation with guidance
does not imply invention of VQ, RVQ, MS-RVQ or NCM. No paper text or figures are
redistributed here; the experiment figures were generated from this project's results.
