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

