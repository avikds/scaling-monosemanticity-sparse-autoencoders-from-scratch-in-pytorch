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

---

Built on Deep-ML.
