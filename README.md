# Discrete Latent Representations
## Introduction
Discrete latent representations(which we will denote as DLR from this point onwards) is interesting as text is discret, unlike other modalities like image or video whihc are contionous. As we map tokens into DLR we attempt to abstract language allowing LM's to operate on the coarser representations before later refining into individual tokens.

We use residual vector quantisers alongside standard vecftor quantisers as they allow for smaller codebooks where the first approximates the vector and the rest encode the residual error that the prior layer missed. Further by having multiple codebooks we can store way more combinations of embedding vectors. For example, in our default 3 codebook model we have $512\times3$ individual embeddings whilst also being able to represent $512^3$ combintations.

The aim of this project is to see whether residual and multiscale quantisation would outperform standard vector quantisation on reconstruction of discrete text representations. Whilst we would also explore the relationship between representatonal capacity, codebook utilisation and reconstruction accuracy. This is preliminary work into hierachical discrete representational learning for non autoregressive language modelling(lm).
## Mathematical framework
### Vector quantisation
We denote the encoder output and codebook as follows:
'''math
Z_e = E_{\theta}(x), \qquad
\mathcal{C} = \{e_{1},\ldots,e_{K}\},
\qquad e_k \in \mathbb{R}^{D}
'''

We define our nearest neighbour selection, process of choosing the closest or matching pairs:
'''math
k^{*} = \text{argmin}_{k\in\{1,\ldots,K\}} ||z_{e} - e_k||_{2}^{2}
\qquad z_q = e_{k^*}
'''
We map a continous latent vector to its nearest codebook entry using euclidian distance. Then we obtain a discrete index(ID) that represents the selected embedding.

### Residual vector quantisation
Here we define the initial residual $r_0 = z_e$ and at each quantisation stage we will encode the residual error that the previous codebook has missed.
'''math
q_m = \text{argmin}_{e\in\mathcal{C_m}}|| r_{m-1} - e||_{2}^{2}
\qquad \text{Where} r_m = r_{m-1} -q_m
\qquad
\text{the final quantised representation is: } z_q=\sum_{m=1}^{M}q_m
'''
The final quantised representation is an approximation of the original vector z_e, leaving behind a remainder $r_{M} = z_e - z_q$.

### Straight through estimator
When we try to differentiate the nearest neighbour selection due to argmin being piecewise constant we get gradient 0 almost everywhere(and undefined at boundaries) which is pointless for backpropogation. As such we use straight through estimator:
'''math
z_{ST}=z_e + sg(z_q - z_e)
\qquad z_{ST}=z_q
'''
the stop gradient operator(sg) has properties of:
'''math
sg(x) = x,
\qquad \frac{\delta sg(x)}{\delta x} = 0
'''
where during the forward pass sg acts as the identity hence $z_{ST}=z_q$ whereas during the back pass sg blocks gradient from flowing back hence:
'''math
qquad\frac{\delta z_{ST}}{\delta z_e} = I_D \text{ Identity matrix}
'''

### Training objective 
The objective consists of 3 components of loss which is recon loss, codebook loss and commitment loss. We use cross entropy to measure reconstruction error between original token and prediction. 
$$
\mathcal{L}_{CE} =
-\frac{1}{BT}\sum_{b=1}^{B}\sum_{t=1}^{T}
\log p_{\theta}(x_{b,t}\mid z_{q,b,t}),
\qquad \text{ B is Batch size and T is sequence length}
$$

Codebook loss is used to push embedding towards respective input vector:
$$
\mathcal{L}_{CB}^{(m)} =
\operatorname{MSE}(\operatorname{sg}(r_{m-1}),q_m)
$$
The commitment loss encourages the encoder to produce
representations that remain close to the selected embeddings.
$$
\mathcal{L}_{commit}^{(m)} =
\operatorname{MSE}(r_{m-1},\operatorname{sg}(q_m))
$$
We combine these losses across all quantisation stages
to obtain our overall training objective.
$$
\mathcal{L}_{total} =
\mathcal{L}_{CE} +
\sum_{m=1}^{M}
\left(
\mathcal{L}_{CB}^{(m)} +
\beta\mathcal{L}_{commit}^{(m)}
\right)
$$
Where $\beta$ controls the contribution of the commitment
loss, with $\beta=0.25$ in our default configuration.
Standard vector quantisation corresponds to the special
case where $M=1$.

## Model Architecture
![VQ-VAE Architecture](artifacts/figures/vqvae_architecture.svg)

### VQ-VAE
The baseline architecture consists of an MLP encoder, a vector quantiser and an MLP decoder. The encoder and decoder operate independently on each token, without taking the surrounding tokens into consideration.

![RVQ and Multiscale Architecture](artifacts/figures/rvq_ms.svg)

### RVQ-VAE
We retain the same encoder and decoder architecture but introduce multiple codebooks to successively quantise the residual error. This allows us to increase the representational capacity without substantially increasing the size of each individual codebook.

### MS-RVQ-VAE
We extend residual vector quantisation by introducing quantisation at different sequence resolutions. Adaptive average pooling is applied to the residual before quantisation, followed by nearest neighbour upsampling to recover the original sequence length.

Our selected configuration uses three resolutions of 16, 64 and 128 positions, allowing the model to progressively reconstruct information from coarse to fine representations.


## Methodology
### Dataset and Tokenisation

We use the WikiText-2 dataset alongside a byte-level BPE tokeniser with a vocabulary size of 32,000.

I initially implemented a custom BPE algorithm in Python to understand the process of vocabulary construction and iterative token merging. However, due to computational inefficiencies in my implementation, we use the Hugging Face Rust-based BPE implementation for the experiments.

The tokenised dataset is divided into non-overlapping sequences of 128 tokens, with the original input tokens serving as the reconstruction targets.

### Experimental Configuration

To ensure a controlled comparison, we maintain the same encoder and decoder initialisation, training data, batch ordering and optimisation settings across the primary experiments.
|Hyperparameter| Value |
|---|---|
|Embedding dimension|256|
|Hidden dimension|512|
|Codebook size|512|
|Commitment coefficient|0.25|
|Optimiser|AdamW|
|Learning rate|0.0001|
|Weight Decay|0.01|
|batch size|8|
|Sequence length|128|
|Epochs|3|
|Random seed|42|


Models are selected according to their lowest validation reconstruction cross entropy.

### Evaluation Metrics
Alongside reconstruction cross entropy and token reconstruction accuracy, we investigate codebook utilisation, assignment entropy and representational cost.

For standard and residual vector quantisation, the nominal representational cost per token is given by:
$$
R_{\mathrm{RVQ}} = M\lceil\log_2 K\rceil
$$
But for multiscale residual vector quantisation, this becomes:
$$
R_{\mathrm{MS}} =
\frac{\lceil\log_2 K\rceil}{T}
\sum_{m=1}^{M}s_m
$$
for $s_m$ the sequence resolution at the $m$-th quantisation stage.

These quantities represent theoretical fixed-width index storage rather than measured compressed file sizes.
## Results and Discussion
### VQ and RVQ Comparison
|Architecture|Codebooks|Bits|Validation CE|Validation acc|
|---|---|---|---|---|
|VQ-VAE|1|9|4.885|33.8%|
|RVQ-VAE|2|18|1.984|63.1%|
|RVQ-VAE|3|27|0.642|87.04%|

We observe a substantial increase in reconstruction accuracy as the number of codebooks increases, from 33.80% using a single codebook to 87.04% using three codebooks. But this improvement comes at the cost of increasing the number of discrete indices required to represent each token. Therefore higher reconstruction accuracy does not necessarily translate into a more efficient representation.
### Multiscale Quantisation 
I investigated several multiscale configurations to determine whether comparable reconstruction performance can be achieved at a lower representational cost.

|Configuration|Resolution|Bits|Validation CE|Validation acc|
|---|---|---|---|---|
|MS1|16,32,64,128|16.875|3.032|53.68%|
|MS2|16,32,128|12.375|3.556|47.96%|
|MS3|8,16,32,128|12.938|3.494|49.57%|
|MS4|16,64,128|14.625|3.244|50.33%|
|MS5|8,128|9.563|4.092|43.60%|

Multiscale is seen reducing bits by quantisaing at lower resolutions however it doesnt outperform standard RVQ-VAE at similar bit rates, but a more thorough study has yet to be done. When I did a K-mean initialisation it improved accuracy for MS4 however I have yet to do it for the other configs.
|Config|Bits|Validation CE|Validation acc|
|---|---|---|---|
|MS4(K mean)|14.625|2.768|54.54%|

Further codebook initialisation is seen making greater use of the codebooks embeddings increasing from 38,122,166 to 111,279,311. This then means that how we initialise also matters not just the total capacity.
## Limitations
It must be noted that high reconstruction accuracy doesnt imply that the discrete representations contain meaningful info semantically. An actual compression advanyage has yet to be shown as i havent included model parameter and other overheads which may make it less advantages over the BPE tokeniser
## Future work
The next phase of this project will entail a more rigourous compasrison of initialisation across all architectures aswell as rate matched comparisons between RVQ and MSRVQ. I would also explore using contextual encoders and decoders for learning semantically meaningful discrete representations.
## Reproducibility
The reported results were obtained using the [original experimental implementation]:(https://github.com/mamadoufoune6-spec/discrete-latent-representations/tree/84cc8ec6e7782581f30aff506a5623e8734217d2)
## Reference
1. Van den Oord et al,(2018).
[Neural Discrete Representation Learning](https://arxiv.org/abs/1711.00937)
2. Weng L (2018).
[From Autoencoder to Beta-VAE](https://lilianweng.github.io/posts/2018-08-12-vae/)
3. Kumbong H et al,(2026).
[Next Concept Modelling:Fast, Parallel Coarse to Fine Text Generation](https://arxiv.org/pdf/2610.14162)
