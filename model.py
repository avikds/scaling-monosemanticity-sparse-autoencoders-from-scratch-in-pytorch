"""
Scaling Monosemanticity: Sparse Autoencoders from Scratch in PyTorch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - cache_activations
import torch

def cache_activations(model, data, layer, batch_size=64):
    """
    Run the model on batches of token sequences and cache:
      1. The residual stream after the first `layer` blocks.
      2. The MLP neuron activations from blocks 0 through layer-1.
      3. The corresponding token IDs, original row indices, and positions.

    Position 0 (the BOS token) is excluded from all returned tensors.

    Args:
        model: TinyGPT model.
        data: int64 tensor of shape (rows, n), containing token IDs.
        layer: Number of model blocks to process (must be >= 1).
        batch_size: Number of rows processed per batch.

    Returns:
        Dictionary containing:
            resid:   Float tensor of shape (rows * (n-1), d_model).
            neurons: Float tensor of shape (rows * (n-1), layer * d_ff).
            tokens:  Int64 tensor of shape (rows * (n-1),).
            row:     Int64 tensor of original row indices.
            pos:     Int64 tensor of original token positions.
    """

    # Validate the input dimensions and parameters.
    if data.ndim != 2:
        raise ValueError("data must be a 2D tensor of shape (rows, n).")

    if layer < 1:
        raise ValueError("layer must be at least 1.")

    if batch_size < 1:
        raise ValueError("batch_size must be at least 1.")

    num_rows, seq_len = data.shape

    if num_rows == 0 or seq_len < 2:
        raise ValueError("data must contain at least one row and two token positions.")

    # Switch the model to evaluation mode.
    model.eval()

    # Store the activation batches and corresponding metadata.
    resid_cache = []
    neurons_cache = []
    tokens_cache = []
    row_cache = []
    pos_cache = []

    # Disable gradient calculations during activation collection.
    with torch.no_grad():

        # Process the input data in consecutive batches.
        for start in range(0, num_rows, batch_size):

            end = min(start + batch_size, num_rows)
            idx = data[start:end]

            # Obtain the residual stream after the first `layer` blocks.
            resid = model.run_to(idx, layer)

            # Collect MLP neuron activations from blocks 0 through layer-1.
            # Concatenate along the feature dimension, preserving block order.
            block_neurons = [
                model.blocks[i].last_neurons
                for i in range(layer)
            ]

            neurons = torch.cat(block_neurons, dim=-1)

            # Exclude position 0 (the BOS token) from all activations.
            resid = resid[:, 1:, :]
            neurons = neurons[:, 1:, :]

            # Convert activations to float32 and flatten batch and sequence
            # dimensions while preserving row-by-row token ordering.
            resid = resid.float().reshape(-1, resid.shape[-1])
            neurons = neurons.float().reshape(-1, neurons.shape[-1])

            # Store token IDs after removing the BOS token.
            tokens = idx[:, 1:].reshape(-1)

            # Generate the original row index for every retained token.
            row_indices = torch.arange(
                start,
                end,
                dtype=torch.long,
                device=data.device
            ).unsqueeze(1).expand(-1, seq_len - 1).reshape(-1)

            # Generate the original position index for every retained token.
            # Positions start at 1 because position 0 (BOS) was removed.
            positions = torch.arange(
                1,
                seq_len,
                dtype=torch.long,
                device=data.device
            ).unsqueeze(0).expand(end - start, -1).reshape(-1)

            # Append the current batch to the respective caches.
            resid_cache.append(resid)
            neurons_cache.append(neurons)
            tokens_cache.append(tokens)
            row_cache.append(row_indices)
            pos_cache.append(positions)

    # Combine all batches into the final activation dataset.
    return {
        "resid": torch.cat(resid_cache, dim=0),
        "neurons": torch.cat(neurons_cache, dim=0),
        "tokens": torch.cat(tokens_cache, dim=0),
        "row": torch.cat(row_cache, dim=0),
        "pos": torch.cat(pos_cache, dim=0),
    }

# Step 2 - activation_scale
import math


def activation_scale(x):
    """
    Compute a single dataset-wide scaling factor for residual-stream activations.

    The scaling factor ensures that the average squared L2 norm of the
    scaled activation vectors equals the residual-stream dimension D.

    Args:
        x: Float tensor of shape (N, D), containing raw residual-stream
           activation vectors.

    Returns:
        c: Python float, the global activation scaling factor.
    """

    # Validate the input tensor dimensions.
    if x.ndim != 2:
        raise ValueError("x must be a 2D tensor of shape (N, D).")

    num_tokens, d_model = x.shape

    if num_tokens == 0 or d_model == 0:
        raise ValueError("x must contain at least one token and one feature.")

    # Calculate the squared L2 norm of each activation vector.
    squared_norms = x.pow(2).sum(dim=1)

    # Calculate the average squared L2 norm across the entire dataset.
    mean_squared_norm = squared_norms.mean().item()

    if mean_squared_norm == 0:
        raise ValueError("Cannot normalize activations with zero average squared norm.")

    # Compute one global scaling factor for the entire dataset.
    # This ensures that E[||c * x||^2] = D.
    c = math.sqrt(d_model / mean_squared_norm)

    # Return the scaling factor as a Python float.
    return float(c)

# Step 3 - SparseAutoencoder
import torch.nn as nn
import torch.nn.functional as F


class SparseAutoencoder(nn.Module):
    """
    Sparse Autoencoder (SAE) with a ReLU encoder and a linear decoder.

    Parameters:
        W_enc: Encoder weights of shape (F, D).
        b_enc: Encoder bias of shape (F,).
        W_dec: Decoder weights of shape (D, F).
        b_dec: Decoder bias of shape (D,).

    Methods:
        encode(x): Encode input vectors into sparse feature activations.
        decode(f): Reconstruct input vectors from feature activations.
        forward(x): Return reconstructed inputs and feature activations.
        decoder_norms(): Return the L2 norm of each decoder column.
        feature_directions(): Return unit-normalized decoder columns.
    """

    def __init__(self, d_model, n_features, init_norm=0.1, seed=0):
        super().__init__()

        # Create a reproducible random number generator.
        generator = torch.Generator().manual_seed(seed)

        # Initialize decoder weights with shape (D, F).
        W = torch.randn(d_model, n_features, generator=generator)

        # Rescale every decoder column to have the specified L2 norm.
        W = W * (init_norm / W.norm(dim=0, keepdim=True))

        # Initialize decoder weights.
        self.W_dec = nn.Parameter(W)

        # Initialize encoder weights as a copy of the transposed decoder.
        self.W_enc = nn.Parameter(W.T.clone())

        # Initialize encoder and decoder biases to zero.
        self.b_enc = nn.Parameter(torch.zeros(n_features))
        self.b_dec = nn.Parameter(torch.zeros(d_model))

    def encode(self, x):
        """
        Encode input vectors into non-negative feature activations.

        Args:
            x: Input tensor of shape (..., D).

        Returns:
            Feature activations of shape (..., F).
        """

        # Apply the linear encoder followed by ReLU.
        return F.relu(x @ self.W_enc.T + self.b_enc)

    def decode(self, f):
        """
        Reconstruct input vectors from feature activations.

        Args:
            f: Feature activation tensor of shape (..., F).

        Returns:
            Reconstructed tensor of shape (..., D).
        """

        # Apply the linear decoder without any activation function.
        return f @ self.W_dec.T + self.b_dec

    def forward(self, x):
        """
        Perform a complete sparse autoencoder forward pass.

        Args:
            x: Input tensor of shape (..., D).

        Returns:
            x_hat: Reconstructed input tensor of shape (..., D).
            f: Non-negative feature activations of shape (..., F).
        """

        # Encode the input into sparse feature activations.
        f = self.encode(x)

        # Decode the feature activations into a reconstruction.
        x_hat = self.decode(f)

        return x_hat, f

    def decoder_norms(self):
        """
        Calculate the L2 norm of every decoder column.

        Returns:
            Tensor of shape (F,), containing the decoder column norms.
        """

        # Each decoder column represents one learned feature direction.
        return torch.linalg.vector_norm(self.W_dec, dim=0)

    def feature_directions(self):
        """
        Return unit-normalized decoder columns without modifying W_dec.

        Returns:
            Tensor of shape (D, F), containing normalized feature directions.
        """

        # Normalize each decoder column independently.
        # Clamp the denominator to avoid division by zero.
        norms = self.decoder_norms().clamp_min(
            torch.finfo(self.W_dec.dtype).tiny
        )

        return self.W_dec / norms.unsqueeze(0)

# Step 4 - sae_loss
def sae_loss(sae, x, lam):
    """
    Calculate the Sparse Autoencoder training loss.

    The total loss consists of:
        1. Mean squared reconstruction error.
        2. Decoder-norm-weighted L1 sparsity penalty.

    Args:
        sae: SparseAutoencoder instance.
        x: Input activation tensor of shape (N, D).
        lam: Scalar coefficient controlling the sparsity penalty.

    Returns:
        loss: Total SAE loss.
        mse: Mean squared reconstruction error.
        sparsity: Mean decoder-norm-weighted L1 penalty.
    """

    # Reconstruct the input and obtain the feature activations.
    x_hat, f = sae(x)

    # Calculate the squared reconstruction error.
    # Sum across the D input dimensions, then average across tokens.
    mse = (x - x_hat).pow(2).sum(dim=-1).mean()

    # Calculate the L2 norm of each decoder column.
    # Shape: (F,).
    decoder_norms = sae.decoder_norms()

    # Weight each feature activation by its corresponding decoder norm.
    # Sum across features, then average across tokens.
    sparsity = (f * decoder_norms).sum(dim=-1).mean()

    # Combine reconstruction and sparsity losses.
    loss = mse + lam * sparsity

    return loss, mse, sparsity

# Step 5 - sae_metrics
def sae_metrics(sae, x, batch_size=4096):
    """
    Evaluate a trained Sparse Autoencoder on a sample of input activations.

    Computes:
        1. L0: Average number of active features per token.
        2. FVE: Fraction of variance explained.
        3. MSE: Mean squared reconstruction error.
        4. Alive: Boolean mask indicating features active at least once.
        5. Dead fraction: Proportion of features that never activate.

    Evaluation is performed in consecutive batches without gradient tracking.

    Args:
        sae: Trained SparseAutoencoder instance.
        x: Input activation tensor of shape (N, D), already scaled.
        batch_size: Number of activation vectors processed per batch.

    Returns:
        Dictionary containing:
            l0: Python float, average active features per token.
            fve: Python float, fraction of variance explained.
            mse: Python float, mean squared reconstruction error.
            alive: Boolean tensor of shape (F,).
            dead_fraction: Python float, proportion of dead features.
    """

    # Validate the input dimensions and batch size.
    if x.ndim != 2:
        raise ValueError("x must be a 2D tensor of shape (N, D).")

    if batch_size < 1:
        raise ValueError("batch_size must be at least 1.")

    num_tokens, d_model = x.shape

    if num_tokens == 0 or d_model == 0:
        raise ValueError("x must contain at least one token and one feature.")

    # Calculate the global mean of the input activations.
    # This mean is used as the baseline for the variance calculation.
    x_mean = x.mean(dim=0)

    # Initialize accumulators for the evaluation metrics.
    total_active_features = 0.0
    total_squared_error = 0.0
    total_variance = 0.0

    # Identify whether each SAE feature has activated at least once.
    num_features = sae.W_enc.shape[0]
    alive = torch.zeros(
        num_features,
        dtype=torch.bool,
        device=x.device
    )

    # Evaluate the SAE without computing gradients.
    with torch.no_grad():

        # Process activation vectors in consecutive batches.
        for start in range(0, num_tokens, batch_size):

            end = min(start + batch_size, num_tokens)
            x_batch = x[start:end]

            # Obtain the reconstructed activations and feature activations.
            x_hat, f = sae(x_batch)

            # Count the number of active features for each token.
            # A feature is active whenever its activation is strictly positive.
            active_counts = (f > 0).sum(dim=-1)

            total_active_features += active_counts.sum().item()

            # Accumulate the total squared reconstruction error.
            # Sum across both tokens and input dimensions.
            total_squared_error += (
                (x_batch - x_hat).pow(2).sum().item()
            )

            # Accumulate the total variance relative to the global mean.
            total_variance += (
                (x_batch - x_mean).pow(2).sum().item()
            )

            # Mark features that activated at least once in this batch.
            alive |= (f > 0).any(dim=0)

    # Calculate the average number of active features per token.
    l0 = total_active_features / num_tokens

    # Calculate the average squared reconstruction error per token.
    mse = total_squared_error / num_tokens

    # Calculate the fraction of variance explained.
    if total_variance > 0:
        fve = 1.0 - total_squared_error / total_variance
    else:
        # Handle a constant input dataset without division by zero.
        fve = 1.0 if total_squared_error == 0 else 0.0

    # Calculate the fraction of features that never activated.
    dead_fraction = (~alive).float().mean().item()

    # Return the evaluation metrics.
    return {
        "l0": float(l0),
        "fve": float(fve),
        "mse": float(mse),
        "alive": alive,
        "dead_fraction": float(dead_fraction),
    }

# Step 6 - train_sae
def train_sae(sae, x, steps, lam=5.0, lr=1e-3, batch_size=256, seed=0):
    """
    Train a Sparse Autoencoder using Adam optimization.

    Each training step samples a mini-batch of activation vectors
    with replacement and optimizes the SAE loss.

    Args:
        sae: SparseAutoencoder instance to train.
        x: Scaled activation tensor of shape (N, D).
        steps: Number of training updates.
        lam: Coefficient controlling the sparsity penalty.
        lr: Learning rate for the Adam optimizer.
        batch_size: Number of activation vectors per training batch.
        seed: Random seed for reproducible mini-batch sampling.

    Returns:
        losses: List of Python floats containing the training loss
                at every optimization step.
    """

    # Create a seeded random number generator for reproducible sampling.
    gen = torch.Generator().manual_seed(seed)

    # Initialize the Adam optimizer.
    opt = torch.optim.Adam(sae.parameters(), lr=lr)

    # Number of activation vectors available for training.
    N = x.shape[0]

    # Store the training loss from each optimization step.
    losses = []

    # Perform the specified number of training updates.
    for _ in range(steps):

        # Randomly sample batch_size indices with replacement.
        idx = torch.randint(
            0,
            N,
            (batch_size,),
            generator=gen
        )

        # Retrieve the corresponding activation vectors.
        batch = x[idx]

        # Compute the total SAE training loss.
        loss = sae_loss(sae, batch, lam)[0]

        # Clear gradients from the previous optimization step.
        opt.zero_grad()

        # Backpropagate the loss through the encoder and decoder.
        loss.backward()

        # Update the SAE parameters using Adam.
        opt.step()

        # Record the scalar training loss.
        losses.append(float(loss))

    return losses

# Step 7 - compute_optimal
import numpy as np


def compute_optimal(runs):
    """
    Identify the compute-optimal frontier and fit power laws
    for loss, dictionary size (F), and training steps (S).

    Compute is defined as:
        C = F * S

    A run belongs to the frontier if its loss is strictly lower
    than the loss of every previously retained run with lower
    or equal compute.

    Args:
        runs: List of dictionaries containing:
              "F": Number of SAE features.
              "S": Number of training steps.
              "loss": Training loss.

    Returns:
        Dictionary containing:
            frontier: Compute-optimal runs in increasing compute order.
            loss: [exponent, intercept] for loss versus compute.
            F: [exponent, intercept] for feature count versus compute.
            S: [exponent, intercept] for training steps versus compute.
    """

    # Sort runs by increasing compute, breaking ties by increasing loss.
    # This also ensures that the best run at a given compute is considered first.
    sorted_runs = sorted(
        runs,
        key=lambda run: (run["F"] * run["S"], run["loss"])
    )

    # Identify the compute-optimal frontier.
    frontier = []
    best_loss = float("inf")

    for run in sorted_runs:

        # Retain a run only if its loss improves upon all previously
        # retained runs with equal or lower compute.
        if run["loss"] < best_loss:
            frontier.append(run)
            best_loss = run["loss"]

    # Extract compute, feature count, training steps, and loss
    # from the retained frontier.
    compute = np.array(
        [run["F"] * run["S"] for run in frontier],
        dtype=float
    )

    losses = np.array(
        [run["loss"] for run in frontier],
        dtype=float
    )

    features = np.array(
        [run["F"] for run in frontier],
        dtype=float
    )

    steps = np.array(
        [run["S"] for run in frontier],
        dtype=float
    )

    # Convert the quantities to base-10 logarithms.
    log_compute = np.log10(compute)
    log_losses = np.log10(losses)
    log_features = np.log10(features)
    log_steps = np.log10(steps)

    # Fit straight lines using least-squares regression.
    # Each result contains [exponent, intercept].
    loss_fit = np.polyfit(log_compute, log_losses, 1)
    feature_fit = np.polyfit(log_compute, log_features, 1)
    step_fit = np.polyfit(log_compute, log_steps, 1)

    # Return the original frontier dictionaries and fitted parameters.
    return {
        "frontier": frontier,
        "loss": [float(loss_fit[0]), float(loss_fit[1])],
        "F": [float(feature_fit[0]), float(feature_fit[1])],
        "S": [float(step_fit[0]), float(step_fit[1])]
    }

# Step 8 - activation_buckets
def bucket_index(acts, n_buckets=5):
    """
    Assign each activation to an equally spaced activation bucket.

    Positive activations are assigned to buckets based on their
    proportion of the maximum activation.

    Non-positive activations receive an index of -1.

    Args:
        acts: 1D float tensor containing feature activations.
        n_buckets: Number of activation buckets.

    Returns:
        Int64 tensor of the same shape as acts containing
        the bucket index for each activation.
    """

    # Validate the input.
    if acts.ndim != 1:
        raise ValueError("acts must be a 1D tensor.")

    if n_buckets < 1:
        raise ValueError("n_buckets must be at least 1.")

    # Handle an empty activation tensor.
    if acts.numel() == 0:
        return torch.empty_like(acts, dtype=torch.long)

    # Find the maximum activation across the sample.
    max_act = acts.max()

    # If no activation is positive, assign -1 to every entry.
    if max_act <= 0:
        return torch.full(
            acts.shape,
            -1,
            dtype=torch.long,
            device=acts.device
        )

    # Calculate bucket indices using:
    # ceil(activation * n_buckets / max_activation) - 1
    indices = torch.ceil(
        acts * n_buckets / max_act
    ).long() - 1

    # Clip positive activation indices to valid bucket boundaries.
    indices = indices.clamp(0, n_buckets - 1)

    # Assign -1 to all zero or negative activations.
    indices = torch.where(
        acts > 0,
        indices,
        torch.full_like(indices, -1)
    )

    return indices


def activation_buckets(acts, n_top=10, n_buckets=5, per_bucket=10, seed=0):
    """
    Select representative activation examples using activation buckets.

    Returns:
        top: Indices of the n_top largest positive activations,
             ordered from largest to smallest.

        buckets: List of n_buckets int64 tensors containing
                 randomly sampled indices from each activation bucket.
                 Bucket 0 contains the weakest positive activations.
    """

    # Validate the input and sampling parameters.
    if acts.ndim != 1:
        raise ValueError("acts must be a 1D tensor.")

    if n_top < 0:
        raise ValueError("n_top cannot be negative.")

    if n_buckets < 1:
        raise ValueError("n_buckets must be at least 1.")

    if per_bucket < 0:
        raise ValueError("per_bucket cannot be negative.")

    # Assign every activation to its corresponding bucket.
    indices = bucket_index(acts, n_buckets)

    # Sort activations in descending order.
    # Stable sorting preserves the original index order when values tie.
    sorted_indices = torch.argsort(
        acts,
        descending=True,
        stable=True
    )

    # Retain only indices with strictly positive activations.
    positive_indices = sorted_indices[acts[sorted_indices] > 0]

    # Select the n_top strongest positive activations.
    top = positive_indices[:n_top]

    # Initialize one seeded generator for reproducible sampling.
    # The same generator is used across all buckets in order.
    gen = torch.Generator().manual_seed(seed)

    # Store the sampled indices for each activation bucket.
    buckets = []

    for k in range(n_buckets):

        # Find indices belonging to the current bucket.
        # nonzero returns indices in increasing order.
        inside = torch.nonzero(
            indices == k,
            as_tuple=True
        )[0]

        # Randomly select up to per_bucket indices without replacement.
        # The CPU-generated permutation is moved to the input device
        # when necessary for device-compatible indexing.
        perm = torch.randperm(
            len(inside),
            generator=gen
        )[:per_bucket]

        selected = inside[perm.to(inside.device)]

        # Store the sampled indices for the current bucket.
        buckets.append(selected)

    return top, buckets

# Step 9 - specificity_by_level
def rubric_scores(data, rows, pos, concept, near=2):
    """
    Calculate programmatic specificity scores for highlighted tokens.

    Scoring rubric:
        3: The highlighted token belongs to the concept.
        2: A concept token appears among the `near` preceding tokens.
        1: A concept token appears somewhere earlier in the context.
        0: No concept token appears in the preceding context.

    Position 0 (BOS) is excluded from the context.

    Args:
        data: Token tensor of shape (rows, n).
        rows: 1D tensor containing original row indices.
        pos: 1D tensor containing highlighted token positions.
        concept: Set of token IDs representing the concept.
        near: Number of preceding positions to inspect.

    Returns:
        Int64 tensor of shape (M,) containing specificity scores.
    """

    if data.ndim != 2:
        raise ValueError("data must be a 2D tensor.")

    if rows.ndim != 1 or pos.ndim != 1:
        raise ValueError("rows and pos must be 1D tensors.")

    if rows.numel() != pos.numel():
        raise ValueError("rows and pos must have the same length.")

    if near < 0:
        raise ValueError("near cannot be negative.")

    num_rows, seq_len = data.shape

    row_idx = rows.to(device=data.device, dtype=torch.long)
    pos_idx = pos.to(device=data.device, dtype=torch.long)

    if row_idx.numel() > 0:
        if torch.any((row_idx < 0) | (row_idx >= num_rows)):
            raise ValueError("Invalid row index.")

        if torch.any((pos_idx < 1) | (pos_idx >= seq_len)):
            raise ValueError("Invalid token position.")

    # Convert concept token IDs into a tensor.
    if isinstance(concept, torch.Tensor):
        concept_ids = concept.to(
            device=data.device,
            dtype=data.dtype
        ).reshape(-1)
    else:
        concept_ids = torch.tensor(
            list(concept),
            dtype=data.dtype,
            device=data.device
        )

    # Initialize all specificity scores to zero.
    scores = torch.zeros(
        row_idx.numel(),
        dtype=torch.long,
        device=data.device
    )

    if concept_ids.numel() == 0:
        return scores

    # Check whether the highlighted token directly belongs to the concept.
    highlighted = data[row_idx, pos_idx]
    current_match = torch.isin(highlighted, concept_ids)

    # Direct concept matches receive the maximum score of 3.
    scores[current_match] = 3

    # Evaluate the preceding context for all remaining entries.
    for i in range(row_idx.numel()):

        if current_match[i]:
            continue

        row = row_idx[i].item()
        position = pos_idx[i].item()

        # Examine the immediately preceding `near` tokens.
        # Position 0 (BOS) is excluded.
        near_start = max(1, position - near)

        near_context = data[row, near_start:position]

        if torch.isin(near_context, concept_ids).any():
            scores[i] = 2

        # Otherwise, examine the entire preceding context.
        elif torch.isin(
            data[row, 1:position],
            concept_ids
        ).any():
            scores[i] = 1

    return scores


def specificity_by_level(acts, scores, n_buckets=5):
    """
    Calculate specificity statistics for each activation bucket.

    Returns a list of dictionaries containing:
        count: Number of tokens in the bucket.
        mean: Average specificity score.
        share3: Fraction of scores equal to 3.

    Empty buckets return a dictionary with count=0 and
    mean=None, share3=None.

    Args:
        acts: 1D tensor of feature activations.
        scores: 1D tensor of specificity scores.
        n_buckets: Number of activation buckets.

    Returns:
        List of n_buckets dictionaries, with bucket 0 first.
    """

    # Validate input dimensions.
    if acts.ndim != 1 or scores.ndim != 1:
        raise ValueError("acts and scores must be 1D tensors.")

    if acts.numel() != scores.numel():
        raise ValueError("acts and scores must have the same length.")

    if n_buckets < 1:
        raise ValueError("n_buckets must be at least 1.")

    # Assign each activation to its corresponding bucket.
    # Zero and negative activations receive index -1.
    indices = bucket_index(acts, n_buckets)

    results = []

    for k in range(n_buckets):

        # Select scores belonging to the current bucket.
        mask = indices == k
        bucket_scores = scores[mask]

        count = bucket_scores.numel()

        # Empty buckets must still return a dictionary.
        if count == 0:
            results.append({
                "count": 0,
                "mean": None,
                "share3": None
            })
            continue

        # Calculate the average specificity score.
        mean_score = bucket_scores.float().mean().item()

        # Calculate the fraction of scores equal to 3.
        share3 = (
            (bucket_scores == 3)
            .float()
            .mean()
            .item()
        )

        results.append({
            "count": int(count),
            "mean": float(mean_score),
            "share3": float(share3)
        })

    return results

# Step 10 - max_neuron_correlation
def max_neuron_correlation(feats, neurons):
    """
    Calculate the maximum absolute Pearson correlation between
    each SAE feature and every neuron.

    Args:
        feats: Float tensor of shape (N, k), containing activations
               of k SAE features across N tokens.
        neurons: Float tensor of shape (N, M), containing activations
                 of M neurons across the same N tokens.

    Returns:
        best: Float tensor of shape (k,), containing the maximum
              absolute correlation for each feature.

        arg: Int64 tensor of shape (k,), containing the index of
             the neuron with the maximum absolute correlation.

    Constant columns are assigned zero correlation.
    """

    # Validate the input dimensions.
    if feats.ndim != 2 or neurons.ndim != 2:
        raise ValueError("feats and neurons must both be 2D tensors.")

    if feats.shape[0] != neurons.shape[0]:
        raise ValueError("feats and neurons must contain the same number of tokens.")

    if feats.shape[0] == 0:
        raise ValueError("At least one token is required.")

    if feats.shape[1] == 0 or neurons.shape[1] == 0:
        raise ValueError("Both inputs must contain at least one feature and neuron.")

    # Use float64 when either input is float64; otherwise use float32
    # for numerically stable correlation calculations.
    dtype = (
        torch.float64
        if feats.dtype == torch.float64 or neurons.dtype == torch.float64
        else torch.float32
    )

    # Move both tensors to the same device and computation dtype.
    feats = feats.to(dtype=dtype)
    neurons = neurons.to(device=feats.device, dtype=dtype)

    # Center each feature and neuron column by subtracting its mean.
    feats_centered = feats - feats.mean(dim=0, keepdim=True)
    neurons_centered = neurons - neurons.mean(dim=0, keepdim=True)

    # Calculate the numerator of every pairwise Pearson correlation.
    # Shape: (k, M).
    numerator = feats_centered.T @ neurons_centered

    # Calculate the L2 norms of all centered feature columns.
    feat_norms = torch.linalg.vector_norm(
        feats_centered,
        dim=0
    )

    # Calculate the L2 norms of all centered neuron columns.
    neuron_norms = torch.linalg.vector_norm(
        neurons_centered,
        dim=0
    )

    # Calculate the denominator for every feature-neuron pair.
    # Shape: (k, M).
    denominator = feat_norms[:, None] * neuron_norms[None, :]

    # Avoid division by zero for constant columns.
    safe_denominator = torch.where(
        denominator > 0,
        denominator,
        torch.ones_like(denominator)
    )

    # Calculate Pearson correlations.
    correlations = numerator / safe_denominator

    # Assign zero correlation whenever either column is constant.
    correlations = torch.where(
        denominator > 0,
        correlations,
        torch.zeros_like(correlations)
    )

    # Remove minor floating-point deviations outside [-1, 1].
    correlations = correlations.clamp(-1.0, 1.0)

    # Find the maximum absolute correlation for each feature.
    # argmax returns the first neuron index in case of a tie.
    best, arg = correlations.abs().max(dim=1)

    return best, arg

# Step 11 - feature_splits
def feature_splits(dirs_small, dirs_large, tau=0.7):
    """
    Match features from a larger SAE dictionary to features
    from a smaller SAE dictionary using cosine similarity.

    Args:
        dirs_small: Tensor of shape (D, F_s), containing unit-normalized
                    feature directions from the smaller SAE.
        dirs_large: Tensor of shape (D, F_l), containing unit-normalized
                    feature directions from the larger SAE.
        tau: Minimum cosine similarity required to establish a match.

    Returns:
        Dictionary containing:
            parent: Int64 tensor of shape (F_l,).
                    Index of the matching small feature, or -1
                    if no match satisfies the threshold.

            best: Float tensor of shape (F_l,).
                  Maximum cosine similarity for each large feature.

            children: Int64 tensor of shape (F_s,).
                      Number of large features assigned to each
                      small feature.
    """

    # Validate input dimensions.
    if dirs_small.ndim != 2 or dirs_large.ndim != 2:
        raise ValueError("Both feature direction tensors must be 2D.")

    if dirs_small.shape[0] != dirs_large.shape[0]:
        raise ValueError("Both dictionaries must have the same model dimension.")

    if dirs_small.shape[1] == 0:
        raise ValueError("The smaller dictionary must contain at least one feature.")

    if not dirs_small.is_floating_point() or not dirs_large.is_floating_point():
        raise TypeError("Feature directions must use floating-point tensors.")

    if dirs_small.device != dirs_large.device:
        raise ValueError("Both dictionaries must be on the same device.")

    # Determine a common computation dtype.
    dtype = torch.promote_types(dirs_small.dtype, dirs_large.dtype)

    # Use at least float32 for stable cosine similarity calculations.
    if dtype in (torch.float16, torch.bfloat16):
        dtype = torch.float32

    small = dirs_small.to(dtype=dtype)
    large = dirs_large.to(dtype=dtype)

    # Calculate the L2 norms of all feature direction columns.
    small_norms = torch.linalg.vector_norm(small, dim=0)
    large_norms = torch.linalg.vector_norm(large, dim=0)

    # Calculate pairwise dot products between small and large features.
    # Shape: (F_s, F_l).
    similarities = small.T @ large

    # Divide by the product of the corresponding column norms
    # to obtain cosine similarities.
    denominators = small_norms[:, None] * large_norms[None, :]

    # Avoid division by zero for any zero-length feature direction.
    similarities = torch.where(
        denominators > 0,
        similarities / denominators.clamp_min(
            torch.finfo(dtype).tiny
        ),
        torch.zeros_like(similarities)
    )

    # Restrict floating-point rounding errors to the valid cosine range.
    similarities = similarities.clamp(-1.0, 1.0)

    # For each large feature, find its best-matching small feature.
    # The resulting tensors have shape (F_l,).
    best, best_idx = similarities.max(dim=0)

    # Assign a parent only when the best cosine similarity
    # meets or exceeds the threshold tau.
    parent = torch.where(
        best >= tau,
        best_idx,
        torch.full_like(best_idx, -1)
    )

    # Count how many large features have each small feature as their parent.
    # Features without a matching parent are excluded.
    n_small = dirs_small.shape[1]

    children = torch.bincount(
        parent[parent >= 0],
        minlength=n_small
    )

    return {
        "parent": parent.long(),
        "best": best,
        "children": children.long()
    }

# Step 12 - coverage_crossing
def coverage_crossing(freqs, covered, n_bins=8):
    """
    Analyze feature coverage as a function of concept frequency.

    Concept frequencies are converted to log10 space and divided
    into equally spaced bins.

    For each non-empty bin, calculate:
        1. The bin center in log10 frequency.
        2. The fraction of concepts covered by a feature.

    Find the first pair of consecutive recorded bins where
    coverage crosses 0.5 upward, and interpolate the crossing
    linearly in log10 frequency.

    Args:
        freqs: One positive frequency value per concept.
        covered: Boolean values indicating whether each concept
                 has an SAE feature.
        n_bins: Number of equally spaced frequency bins.

    Returns:
        centres: List of Python floats containing the centers
                 of non-empty bins in log10 frequency space.

        coverage: List of Python floats containing the fraction
                  of covered concepts in each non-empty bin.

        crossing: Python float containing the frequency at which
                  coverage first crosses 0.5, or None if it never
                  crosses upward.
    """

    # Validate the number of bins.
    if n_bins < 1:
        raise ValueError("n_bins must be at least 1.")

    # Convert frequencies and coverage indicators to tensors.
    # Float64 is used for accurate logarithmic calculations.
    freqs = torch.as_tensor(
        freqs,
        dtype=torch.float64,
        device="cpu"
    )

    covered = torch.as_tensor(
        covered,
        dtype=torch.bool,
        device="cpu"
    )

    # Validate input dimensions.
    if freqs.ndim != 1 or covered.ndim != 1:
        raise ValueError("freqs and covered must be 1D.")

    if freqs.numel() != covered.numel():
        raise ValueError("freqs and covered must have the same length.")

    if freqs.numel() == 0:
        raise ValueError("At least one concept is required.")

    # Concept frequencies must be positive and finite.
    if not torch.isfinite(freqs).all() or (freqs <= 0).any():
        raise ValueError("All frequencies must be positive and finite.")

    # Convert concept frequencies into log10 space.
    log_freqs = torch.log10(freqs)

    # Determine the minimum and maximum log frequencies.
    min_log = log_freqs.min()
    max_log = log_freqs.max()

    # Handle the special case where all concepts have identical frequency.
    if min_log == max_log:
        centres = [float(min_log.item())]
        coverage = [float(covered.float().mean().item())]

        return centres, coverage, None

    # Create n_bins + 1 equally spaced bin boundaries.
    edges = torch.linspace(
        min_log.item(),
        max_log.item(),
        steps=n_bins + 1,
        dtype=torch.float64
    )

    # Assign every concept to a frequency bin.
    # Internal boundaries belong to the bin on their right.
    # The maximum frequency is included in the final bin.
    bin_indices = torch.bucketize(
        log_freqs,
        edges[1:-1],
        right=True
    )

    # Store the centers and coverage values of non-empty bins.
    centres = []
    coverage = []

    for b in range(n_bins):

        # Identify concepts belonging to the current bin.
        mask = bin_indices == b

        # Skip empty bins.
        if not mask.any():
            continue

        # Calculate the center of the current bin in log10 space.
        centre = (edges[b] + edges[b + 1]) / 2

        # Calculate the fraction of covered concepts in this bin.
        bin_coverage = covered[mask].float().mean()

        centres.append(float(centre.item()))
        coverage.append(float(bin_coverage.item()))

    # Find the first upward crossing of the 0.5 coverage threshold.
    crossing = None

    for i in range(len(coverage) - 1):

        c0 = coverage[i]
        c1 = coverage[i + 1]

        # A crossing occurs when the current coverage is below 0.5
        # and the next recorded bin reaches or exceeds 0.5.
        if c0 < 0.5 <= c1:

            # Linearly interpolate the crossing point in log10 space.
            fraction = (0.5 - c0) / (c1 - c0)

            log_crossing = (
                centres[i]
                + fraction * (centres[i + 1] - centres[i])
            )

            # Convert the interpolated log frequency back to
            # the original frequency scale.
            crossing = float(10.0 ** log_crossing)

            break

    return centres, coverage, crossing

# Step 13 - clamp_feature
def clamp_feature(model, sae, idx, layer, scale, j, value):
    """
    Steer a language model by clamping one SAE feature to a fixed
    activation value at every token position.

    The SAE operates in scaled activation space. The original
    reconstruction error is preserved during feature intervention.

    Args:
        model: TinyGPT language model.
        sae: Trained SparseAutoencoder instance.
        idx: Int64 tensor of shape (B, n), containing input token IDs.
        layer: Number of model blocks processed before the SAE intervention.
        scale: Dataset-wide activation scaling factor used during SAE training.
        j: Index of the SAE feature to clamp.
        value: Desired feature activation value.

    Returns:
        logits: Tensor of shape (B, n, vocab_size), containing the
                model logits after feature steering.
    """

    # Validate input parameters.
    if idx.ndim != 2:
        raise ValueError("idx must be a 2D tensor of shape (B, n).")

    if idx.dtype != torch.long:
        raise TypeError("idx must have dtype torch.int64.")

    if scale <= 0:
        raise ValueError("scale must be positive.")

    if not 0 <= j < sae.W_dec.shape[1]:
        raise ValueError("j must be a valid SAE feature index.")

    if sae.W_dec.shape[0] != sae.b_dec.numel():
        raise ValueError("Invalid SAE decoder dimensions.")

    scale = float(scale)

    # Switch the model and SAE to evaluation mode.
    model.eval()
    sae.eval()

    # Perform feature steering without computing gradients.
    with torch.no_grad():

        # Run the model through the first `layer` blocks.
        # Shape: (B, n, D).
        x_raw = model.run_to(idx, layer)

        # Convert the residual stream into the scaled activation space
        # used during SAE training.
        x = x_raw * scale

        # Encode the scaled residual stream into SAE feature activations.
        # Shape: (B, n, F).
        f = sae.encode(x)

        # Calculate the difference between the desired feature activation
        # and its original activation at every token position.
        delta = value - f[..., j]

        # Obtain the decoder direction corresponding to feature j.
        # Shape: (D,).
        decoder_direction = sae.W_dec[:, j]

        # Modify the residual stream in scaled space.
        # The original SAE reconstruction error remains unchanged:
        #
        # x' = x + (value - f_j) * W_dec[:, j]
        #
        # This is equivalent to replacing feature j with `value`
        # while keeping all other feature activations unchanged.
        x_steered = (
            x
            + delta.unsqueeze(-1) * decoder_direction
        )

        # Convert the steered residual stream back to the model's
        # original activation scale.
        x_steered = x_steered / scale

        # Run the remaining model blocks and return the logits.
        logits = model.run_from(x_steered, layer)

    return logits

# Step 14 - attribution_and_ablation
def attribution_and_ablation(model, sae, idx, layer, scale, pos, good, bad):
    """
    Compare gradient-based feature attribution with exact feature ablation.

    For each SAE feature active at the selected token position:

        Attribution:
            f_i * (gradient . W_dec[:, i])

        Ablation:
            Original logit difference - logit difference after
            setting feature i to zero, while preserving the
            original SAE reconstruction error.

    All feature ablations are evaluated together as one batch.

    Args:
        model: TinyGPT language model.
        sae: Trained SparseAutoencoder.
        idx: Int64 input tensor of shape (1, n).
        layer: Number of model blocks processed before intervention.
        scale: Dataset-wide activation scaling factor.
        pos: Token position at which features are analyzed.
        good: Vocabulary token ID whose logit is being favored.
        bad: Vocabulary token ID whose logit is being opposed.

    Returns:
        Dictionary containing:
            features: Active feature indices, increasing, int64.
            activation: Activation of each active feature.
            attribution: Gradient-based attribution.
            ablation: Exact drop in the logit difference.
            metric: Original logit difference as a Python float.
    """

    # Validate the input prompt and parameters.
    if idx.ndim != 2 or idx.shape[0] != 1:
        raise ValueError("idx must have shape (1, n).")

    if idx.dtype != torch.long:
        raise TypeError("idx must have dtype torch.int64.")

    if not 0 <= pos < idx.shape[1]:
        raise ValueError("pos must be a valid token position.")

    scale = float(scale)

    if scale <= 0:
        raise ValueError("scale must be positive.")

    # ---------------------------------------------------------
    # 1. Obtain the scaled residual stream and SAE activations.
    # ---------------------------------------------------------

    # Gradients are not required through the earlier model blocks.
    with torch.no_grad():
        x = scale * model.run_to(idx, layer)

        # Extract SAE feature activations at the selected position.
        f = sae.encode(x[0, pos])

        # Select active features in increasing index order.
        features = torch.nonzero(
            f > 0,
            as_tuple=True
        )[0]

        # Store the activation of each active feature.
        activation = f[features]

    # ---------------------------------------------------------
    # 2. Calculate the original metric and its gradient.
    # ---------------------------------------------------------

    # Enable gradient tracking for the scaled residual stream.
    x_grad = x.detach().requires_grad_(True)

    with torch.enable_grad():

        # Run the remaining model blocks in the original activation scale.
        logits = model.run_from(x_grad / scale, layer)

        # Validate vocabulary indices using the actual logits dimension.
        vocab_size = logits.shape[-1]

        if not (0 <= good < vocab_size):
            raise ValueError("good must be a valid vocabulary token ID.")

        if not (0 <= bad < vocab_size):
            raise ValueError("bad must be a valid vocabulary token ID.")

        # Calculate the original logit difference at the selected position.
        metric_tensor = (
            logits[0, pos, good] - logits[0, pos, bad]
        )

        # Calculate the gradient with respect to the scaled residual stream.
        grad = torch.autograd.grad(
            metric_tensor,
            x_grad
        )[0]

        # Extract the gradient at the intervention position.
        grad_pos = grad[0, pos].detach()

        # Store the original metric as a Python float.
        metric = float(metric_tensor.detach().item())

    # ---------------------------------------------------------
    # 3. Calculate gradient-based feature attribution.
    # ---------------------------------------------------------

    # Retrieve the decoder directions of all active features.
    # Shape: (D, A) -> transpose -> (A, D).
    decoder_directions = sae.W_dec[:, features].T.detach()

    # Calculate attribution:
    # attribution_i = f_i * (gradient . W_dec[:, i]).
    attribution = activation * (
        decoder_directions @ grad_pos
    )

    # ---------------------------------------------------------
    # 4. Perform exact feature ablation.
    # ---------------------------------------------------------

    num_active = features.numel()

    if num_active > 0:

        # Create one independent residual-stream copy for each active feature.
        # Shape: (A, n, D).
        x_ablated = x.detach().expand(
            num_active, -1, -1
        ).clone()

        # Remove each feature's contribution at the selected position only.
        # The original SAE reconstruction error remains unchanged.
        #
        # x_ablated[a, pos] =
        #     x[pos] - activation[a] * W_dec[:, features[a]]
        x_ablated[:, pos, :] -= (
            activation.unsqueeze(1) * decoder_directions
        )

        # Evaluate all ablations together as one batch.
        with torch.no_grad():
            ablated_logits = model.run_from(
                x_ablated / scale,
                layer
            )

            # Calculate the logit difference after each ablation.
            ablated_metrics = (
                ablated_logits[:, pos, good]
                - ablated_logits[:, pos, bad]
            )

            # Calculate the exact drop caused by each feature ablation.
            ablation = metric - ablated_metrics

        # Ensure the returned ablation values have no attached gradients.
        ablation = ablation.detach()

    else:
        # Return empty tensors when no features are active.
        ablation = x.new_empty((0,))

    # ---------------------------------------------------------
    # 5. Return the comparison results.
    # ---------------------------------------------------------

    return {
        "features": features.detach(),
        "activation": activation.detach(),
        "attribution": attribution.detach(),
        "ablation": ablation,
        "metric": metric
    }

