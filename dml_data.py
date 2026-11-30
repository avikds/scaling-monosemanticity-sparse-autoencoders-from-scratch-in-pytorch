"""
Minimal TinyStories loader for the Scaling Monosemanticity project.

Expected by scaffold.py:
    import dml_data
    stories = dml_data.load("tinystories").stories

This module downloads/streams the public TinyStories training split through
Hugging Face Datasets. It keeps a bounded number of stories in memory so the
project does not need a separate local dataset file.

Install the dependency first:
    pip install datasets
"""

from dataclasses import dataclass
from typing import List


@dataclass
class TextDataset:
    """Small text-dataset container matching the scaffold.py interface."""
    stories: List[str]


def load(name: str = "tinystories", max_stories: int = 20000) -> TextDataset:
    """
    Load up to `max_stories` stories from TinyStories.

    Parameters
    ----------
    name:
        Dataset identifier. Currently only "tinystories" is supported.
    max_stories:
        Maximum number of examples to read from the training split.
        20,000 is a practical cap for this CPU-sized project; scaffold.py
        needs at least roughly 4,000 sufficiently long stories.

    Returns
    -------
    TextDataset
        An object whose `.stories` attribute is a list of story strings.
    """
    normalized = str(name).strip().lower().replace("_", "").replace("-", "")
    if normalized not in {"tinystories", "tiny story", "tinystory"}:
        raise ValueError(
            f"Unsupported dataset {name!r}. This module supports 'tinystories'."
        )

    if not isinstance(max_stories, int) or max_stories <= 0:
        raise ValueError("max_stories must be a positive integer.")

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError(
            "The TinyStories loader requires Hugging Face Datasets. "
            "Install it with: pip install datasets"
        ) from exc

    # Streaming avoids downloading the entire multi-million-example corpus.
    try:
        dataset = load_dataset(
            "roneneldan/TinyStories",
            split="train",
            streaming=True,
        )
    except Exception as exc:
        raise RuntimeError(
            "Could not access the TinyStories dataset from Hugging Face. "
            "Check your internet connection and install/update the dependency "
            "with: pip install -U datasets"
        ) from exc

    stories: List[str] = []
    for example in dataset:
        # The published dataset uses the "text" field. Be defensive about
        # alternate row representations without silently accepting bad data.
        story = example.get("text") if isinstance(example, dict) else None
        if isinstance(story, str) and story.strip():
            stories.append(story.strip())

        if len(stories) >= max_stories:
            break

    if not stories:
        raise RuntimeError(
            "TinyStories was reachable, but no non-empty 'text' examples "
            "were returned."
        )

    return TextDataset(stories=stories)
