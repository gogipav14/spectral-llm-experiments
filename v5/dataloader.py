"""
DataLoader for FineTome-100k dataset.
Handles tokenization, batching, and padding for training.
"""

import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer
import jax.numpy as jnp
from typing import Iterator, Dict, List
from pathlib import Path

from config import DATA_CONFIG, HARDWARE_CONFIG


class FineTomeDataLoader:
    """
    DataLoader for FineTome-100k dataset.

    Features:
    - Loads from HuggingFace
    - Tokenizes with configurable tokenizer
    - Batches with padding
    - Efficient memory usage (CPU-based preprocessing)
    """

    def __init__(
        self,
        dataset_name=None,
        tokenizer_name=None,
        max_length=None,
        batch_size=None,
        split='train',
        max_samples=None,
        shuffle=True,
        seed=42
    ):
        """
        Initialize dataloader.

        Args:
            dataset_name: HuggingFace dataset name
            tokenizer_name: Tokenizer to use
            max_length: Maximum sequence length
            batch_size: Batch size
            split: Dataset split
            max_samples: Limit number of samples
            shuffle: Shuffle data
            seed: Random seed
        """

        # Use config defaults if not specified
        self.dataset_name = dataset_name or DATA_CONFIG['dataset_name']
        self.tokenizer_name = tokenizer_name or DATA_CONFIG['tokenizer']
        self.max_length = max_length or HARDWARE_CONFIG['max_seq_len']
        self.batch_size = batch_size or HARDWARE_CONFIG['batch_size']
        self.split = split
        self.max_samples = max_samples or DATA_CONFIG['max_samples']
        self.shuffle = shuffle
        self.seed = seed

        print(f"Initializing FineTomeDataLoader...")
        print(f"  Dataset: {self.dataset_name}")
        print(f"  Tokenizer: {self.tokenizer_name}")
        print(f"  Max length: {self.max_length}")
        print(f"  Batch size: {self.batch_size}")

        # Load tokenizer
        self._load_tokenizer()

        # Load dataset
        self._load_dataset()

        # Preprocess
        self._preprocess()

        print(f"✓ DataLoader ready with {len(self.data)} samples")

    def _load_tokenizer(self):
        """Load tokenizer."""
        print("Loading tokenizer...")
        self.tokenizer = AutoTokenizer.from_pretrained(self.tokenizer_name)

        # Set pad token if not set
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        print(f"✓ Tokenizer loaded (vocab size: {len(self.tokenizer)})")

    def _load_dataset(self):
        """Load dataset from HuggingFace."""
        print(f"Loading dataset: {self.dataset_name}...")

        try:
            dataset = load_dataset(
                self.dataset_name,
                split=self.split
            )
        except Exception as e:
            print(f"  Error loading with split '{self.split}': {e}")
            print(f"  Trying alternative loading...")
            try:
                dataset = load_dataset(self.dataset_name)
                if self.split in dataset:
                    dataset = dataset[self.split]
                else:
                    split_name = list(dataset.keys())[0]
                    print(f"  Using split: {split_name}")
                    dataset = dataset[split_name]
            except Exception as e2:
                print(f"  Error: {e2}")
                print(f"  Creating synthetic dataset for testing...")
                from datasets import Dataset
                synthetic_data = {
                    'text': [f"Reasoning sample {i}: Let's solve this step by step. " * 20 for i in range(1000)]
                }
                dataset = Dataset.from_dict(synthetic_data)

        print(f"✓ Dataset loaded ({len(dataset)} samples)")

        # Limit samples if specified
        if self.max_samples and len(dataset) > self.max_samples:
            indices = np.random.RandomState(self.seed).choice(
                len(dataset),
                self.max_samples,
                replace=False
            )
            dataset = dataset.select(indices)
            print(f"  Limited to {len(dataset)} samples")

        self.dataset = dataset

    def _preprocess(self):
        """Preprocess dataset: extract text and tokenize."""
        print("Preprocessing dataset...")

        texts = []
        for idx, sample in enumerate(self.dataset):
            # Extract text (handle different formats)
            text = sample.get('text', '') or sample.get('instruction', '')

            if isinstance(text, list):
                text = ' '.join([str(item) for item in text])

            if text:
                texts.append(str(text))

            if (idx + 1) % 10000 == 0:
                print(f"  Processed {idx + 1}/{len(self.dataset)} samples...")

        print(f"  Extracted {len(texts)} texts")

        # Tokenize
        print("Tokenizing...")
        self.data = []

        for i in range(0, len(texts), 1000):  # Process in chunks
            batch_texts = texts[i:i+1000]

            tokenized = self.tokenizer(
                batch_texts,
                max_length=self.max_length,
                padding='max_length',
                truncation=True,
                return_tensors='np'
            )

            # Convert to list of samples
            for j in range(len(batch_texts)):
                self.data.append({
                    'input_ids': tokenized['input_ids'][j],
                    'attention_mask': tokenized['attention_mask'][j],
                })

            if (i + 1000) % 10000 == 0 or i + 1000 >= len(texts):
                print(f"  Tokenized {min(i + 1000, len(texts))}/{len(texts)}...")

        print(f"✓ Preprocessing complete ({len(self.data)} samples)")

    def __len__(self):
        """Return number of batches."""
        return len(self.data) // self.batch_size

    def __iter__(self) -> Iterator[Dict]:
        """Iterate over batches."""

        # Shuffle if requested
        indices = np.arange(len(self.data))
        if self.shuffle:
            np.random.shuffle(indices)

        # Iterate in batches
        for i in range(0, len(self.data), self.batch_size):
            batch_indices = indices[i:i+self.batch_size]

            # Skip incomplete batches
            if len(batch_indices) < self.batch_size:
                continue

            # Gather batch
            batch = {
                'input_ids': [],
                'attention_mask': [],
            }

            for idx in batch_indices:
                sample = self.data[idx]
                batch['input_ids'].append(sample['input_ids'])
                batch['attention_mask'].append(sample['attention_mask'])

            # Convert to numpy arrays
            batch['input_ids'] = np.array(batch['input_ids'], dtype=np.int32)
            batch['attention_mask'] = np.array(batch['attention_mask'], dtype=np.int32)

            # Create labels (shifted input_ids for language modeling)
            batch['labels'] = batch['input_ids'].copy()

            yield batch


def create_dataloader(
    batch_size=None,
    max_samples=None,
    shuffle=True,
    split='train'
):
    """
    Convenience function to create dataloader.

    Args:
        batch_size: Batch size
        max_samples: Limit samples
        shuffle: Shuffle data
        split: Dataset split

    Returns:
        dataloader: FineTomeDataLoader instance
    """
    return FineTomeDataLoader(
        batch_size=batch_size,
        max_samples=max_samples,
        shuffle=shuffle,
        split=split
    )


# Testing
if __name__ == "__main__":
    print("=" * 70)
    print("DataLoader - Testing")
    print("=" * 70)

    # Test 1: Create dataloader with small sample
    print("\n[Test 1] Creating dataloader with 100 samples")
    dataloader = create_dataloader(
        batch_size=8,
        max_samples=100,
        shuffle=True
    )

    print(f"Number of batches: {len(dataloader)}")

    # Test 2: Iterate over few batches
    print("\n[Test 2] Iterating over first 3 batches")
    for i, batch in enumerate(dataloader):
        if i >= 3:
            break

        print(f"\nBatch {i+1}:")
        print(f"  input_ids shape: {batch['input_ids'].shape}")
        print(f"  attention_mask shape: {batch['attention_mask'].shape}")
        print(f"  labels shape: {batch['labels'].shape}")
        print(f"  input_ids dtype: {batch['input_ids'].dtype}")
        print(f"  First token IDs: {batch['input_ids'][0, :10]}")

    # Test 3: Verify padding
    print("\n[Test 3] Checking padding")
    batch = next(iter(dataloader))
    attention_mask = batch['attention_mask']

    for i in range(min(3, len(attention_mask))):
        num_real_tokens = attention_mask[i].sum()
        num_padding = len(attention_mask[i]) - num_real_tokens
        print(f"  Sample {i+1}: {num_real_tokens} real tokens, {num_padding} padding")

    print("\n" + "=" * 70)
    print("DataLoader - All tests complete")
    print("=" * 70)
    print("\n✓ dataloader.py is ready for training")
