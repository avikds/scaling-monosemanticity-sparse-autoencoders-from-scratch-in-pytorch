# Scaling Monosemanticity: Sparse Autoencoders from Scratch in PyTorch

Scaling Monosemanticity: Extracting Interpretable Features from Claude 3 Sonnet (Templeton et al., Anthropic, 2024), rebuilt in PyTorch at CPU size on a small language model trained on TinyStories. Cache the residual stream at the model's middle layer and apply the paper's single dataset-wide scale, so the average squared norm equals the width of the stream. Build the paper's sparse autoencoder: a linear encoder with a ReLU, a linear decoder, and a loss of squared reconstruction error plus an L1 penalty in which every feature is weighted by the norm of its decoder column, with no unit-norm constraint. Train it at three sizes and measure what the paper reports: active features per token, variance explained and the share of dead features. Sweep the number of features against the number of training steps, find the compute-optimal runs and fit their power laws. Then read the features the way the paper does: examples in activation buckets, a 0 to 3 specificity rubric (scored by a program here, not a language model) against activation level, the correlation of each feature with every neuron of the earlier layers, feature splitting across dictionary sizes by cosine similarity, and feature completeness against concept frequency. Finally steer the model by clamping a feature to multiples of its maximum activation while keeping the reconstruction error, and compare gradient attribution with ablation. The final script prints every result next to the paper's numbers, with a plain note on what a model this small does and does not reproduce.

## How to run

```bash
python scaffold.py
```

## Steps

- [x] **1.** cache_activations
- [x] **2.** activation_scale
- [x] **3.** SparseAutoencoder
- [x] **4.** sae_loss
- [x] **5.** sae_metrics
- [x] **6.** train_sae
- [x] **7.** compute_optimal
- [x] **8.** activation_buckets
- [x] **9.** specificity_by_level
- [x] **10.** max_neuron_correlation
- [x] **11.** feature_splits
- [x] **12.** coverage_crossing
- [x] **13.** clamp_feature
- [x] **14.** attribution_and_ablation

## Results

```
[1] TinyGPT on TinyStories: 19,000 training rows of 32 word-level tokens, vocabulary 512.
    4 pre-norm blocks, d_model = 64, 267,648 parameters, 600 AdamW updates: training loss 5.43 to 1.90, held-out 1.64.
    The SAEs read the residual stream after block 2 of 4, the middle of the model.
    (paper: the middle layer of Claude 3 Sonnet, a production model whose size is not reported.)

[2] Cached 93,000 training tokens and 18,600 held-out tokens (position 0, <bos>, dropped).
    Raw average squared norm 57.95; one scale c = 1.0509 for every token makes it 64.00 = D.

[3] Three SAEs with lambda = 5, 3000 Adam steps of 256 tokens, lr 0.001 (about 8.3 passes over the cache;
    the paper makes one pass). Measured on the held-out tokens:
      features   x D     L0  var. explained    dead  alive   decoder norms min / median / max
           256     4    5.1           0.781   16.0%    215      0.424 / 1.409 / 2.423
         1,024    16   13.6           0.803   22.9%    790      0.084 / 0.993 / 2.731
         4,096    64   29.6           0.823   45.0%   2253      0.057 / 0.755 / 2.386
    (paper, about 1M, 4M and 34M features: L0 below 300 and at least 65% of the variance explained for all
    three; dead fractions roughly 2%, 35% and 65%. No unit-norm constraint: the norms above are learned.)

[4] Sweep: F in [64, 128, 256, 512, 1024] by S in [250, 500, 1000, 2000] steps, everything else fixed; loss = MSE + 5 x L1 on held-out tokens.
    Compute-optimal runs (C = F x S):
      F =    64  S =   250  C =    16,000  loss 43.727
      F =    64  S =   500  C =    32,000  loss 41.014
      F =    64  S =  1000  C =    64,000  loss 38.892
      F =   128  S =  1000  C =   128,000  loss 38.092
      F =   128  S =  2000  C =   256,000  loss 37.171
      F =   256  S =  2000  C =   512,000  loss 36.464
      F =   512  S =  2000  C = 1,024,000  loss 35.991
      F =  1024  S =  2000  C = 2,048,000  loss 35.674
    Power-law fits on the frontier: loss ~ C^-0.039, F* ~ C^0.58, S* ~ C^0.42 (the two exponents add to 1.00).
    Optimal F grows faster than optimal S here.
    (paper: loss falls roughly as a power law in compute; optimal F and S both grow as power laws, F somewhat
    faster than S at the budgets tested. No exponents are printed.)

[5] Reading the 1,024-feature SAE (feature activation = f_i x ||W_dec[:, i]||, held-out tokens).
    feature 407, explanation ['girl'], max activation 1.33:
                 top  1.33  ... a time there was a little [girl]
                 top  1.33  ... a time there was a little [girl]
      weakest bucket  0.06  ... anna and ben were [twins]
    feature 384, explanation ['who'], max activation 1.90:
                 top  1.90  ... bob was a very <unk> bunny [who]
                 top  1.90  ... had a big sister named <unk> [who]
      weakest bucket  0.31  ... to paint with her <unk> . [she]
    feature 923, explanation ['bird'], max activation 1.29:
                 top  1.29  ... with a red ball . the [dog]
                 top  1.17  ... lived in a tree . the [bird]
      weakest bucket  0.14  ... an <unk> cat named tom . [tom]
    Specificity: mean rubric score (0-3, scored by program) per activation bucket, weakest first,
    50 random alive features against 50 random MLP neurons of block 2 (positive part):
      features: 1.28  1.62  2.19  2.71  2.84   all non-zero 1.98
      neurons:  0.53  0.62  0.94  1.43  2.41   all non-zero 0.66
    (paper: strong activations are almost all scored highly; specificity falls as activation weakens;
    features are more specific than neurons of the previous layer.)
    Zeroing every activation below a fifth of its feature's maximum: mean score 1.98 -> 2.34, variance explained 0.803 -> 0.774.
    (paper: rounding small activations to zero can improve specificity without much reconstruction error.)
    Largest |correlation| with any of the 512 MLP neurons of blocks 1-2: 0.3 or less for 31% of alive features (median 0.39);
    with any of the 64 residual-stream coordinates: 0.3 or less for 67%.
    (paper: 82% of features have no neuron in earlier layers with correlation above 0.3.)

[6] Feature splitting by cosine similarity of decoder directions (alive features, tau = 0.7):
      256 -> 1,024: 2.5% of the larger SAE's features are new; 78% of the smaller SAE's features have 2 or more children (largest: 26);
      46% of the larger SAE's features are near-copies (cosine 0.99 or more) of a smaller-SAE feature.
      1,024 -> 4,096: 3.5% of the larger SAE's features are new; 63% of the smaller SAE's features have 2 or more children (largest: 38);
      58% of the larger SAE's features are near-copies (cosine 0.99 or more) of a smaller-SAE feature.
    Example of a split: 256-SAE feature 167 ['he', 'she'] and its children in the 1,024-SAE that are not near-copies:
      feature   71  cosine 0.95  ['he', 'who']
      feature   74  cosine 0.97  ['she']
      feature   86  cosine 0.98  ['he', 'she']
      feature  134  cosine 0.97  ['he', 'she']
      feature  372  cosine 0.99  ['he', 'she']
      feature  584  cosine 0.95  ['he', 'she']
    (paper: a San Francisco feature of the 1M SAE splits into 2 features of the 4M SAE and 11 of the 34M SAE;
    larger SAEs also hold concepts with no analogue in smaller ones. Near-copies are not splitting: they are
    the same direction learned more than once, which a 64-wide stream with 1,024 features makes easy.)

[7] Completeness: a word counts as covered when one of the 5 features with the highest mean activation on it
    is explained by that word (465 words, frequencies from the training tokens).
      features  alive  1 / alive  50% crossing  covered
           256    215   4.65e-03      2.73e-03    14.2%
         1,024    790   1.27e-03      1.13e-03    23.0%
         4,096   2253   4.44e-04      9.64e-04    29.2%
    (paper: for each SAE the crossing is consistently slightly below 1 / alive features, and larger SAEs cover
    rarer concepts.)

[8] Steering the 1,024-SAE: clamp one feature at every position to a multiple of its maximum activation,
    keep the error term. Score: probability mass on the 5 tokens the model most expects after the feature's
    word (when that word really is the current token), averaged over 100 held-out rows; entropy in nats.
            feature (word)           0x           1x           2x           5x          10x         100x
               1023 (girl)   0.12 / 2.2   0.14 / 2.2   0.15 / 2.3   0.25 / 2.6   0.75 / 1.9   0.98 / 0.6
              518 (little)   0.10 / 2.2   0.11 / 2.2   0.11 / 2.2   0.12 / 2.3   0.16 / 2.6   0.89 / 1.5
                  33 (who)   0.06 / 2.2   0.07 / 2.3   0.09 / 2.4   0.25 / 2.9   0.69 / 2.6   0.74 / 2.6
    greedy, feature 1023 at  0x: ben and lily were twins who liked | to play with their toys . they liked to play with their
    greedy, feature 1023 at 10x: ben and lily were twins who liked | named timmy named timmy named timmy named timmy named timmy named named
    (paper: Golden Gate Bridge at 10x, transit and code features at 5x; typical range -10x to 10x; around
    100x the model degenerates.)

[9] Attribution against ablation: 30 held-out prompts, logit difference (true next token minus the model's
    top other guess) at position 24, every active feature (377 feature-prompt pairs).
    Correlation with the ablation effect: attribution 0.98, activation 0.34.
    About 13 features are active per prompt. Of the top 3 by |ablation effect|, 98% are in the top 3
    by |attribution| and 68% in the top 3 by activation.
    (paper: about 0.81 for attribution and 0.12 for activation; in its multi-step example 8 of the 10 most
    attributed and 3 of the 10 most active features are among the 10 with the largest ablation effect.)

[10] What this small run does and does not reproduce:
    - L0 below 300 and at least 65% variance explained for all three SAEs: reproduced.
    - The dead fraction grows with dictionary size: reproduced (16%, 23%, 45%; paper 2%, 35%, 65%, measured on 10^7 tokens).
    - Optimal F grows faster than optimal S: reproduced. The sweep is small (20 runs, one seed), so the
      exponents are rough; the paper prints none to compare with.
    - Specificity falls as activation weakens: reproduced; features more specific than neurons: reproduced.
    - Most features are not neurons (most-correlated neuron at 0.3 or less for 82%): NOT reproduced (31%).
      In a 4-block model on a 512-word vocabulary many features are single-word detectors, and the earlier
      blocks' neurons often track the same words, so the correlations are higher than in Claude 3 Sonnet.
    - The 50% coverage crossing lies below 1 / alive features: for 2 of 3 SAEs (partly reproduced).
    - Clamping a feature at 10x moves the output toward its concept (mass up by 0.1 or more): for 2 of 3 features, partly reproduced
      (mass change +0.63, +0.06, +0.64). A feature that needs about 100x is outside the range
      the paper found useful; there its model degenerates, here the output collapses onto the concept's successors.
    - Attribution tracks ablation much better than activation does: reproduced (0.98 against 0.34).
    Not attempted: features of a production model (multilingual, multimodal and abstract features, the
    safety-relevant features), language-model explanations and scoring, and probe-versus-feature steering.

[done in 196s]
```
