#!/usr/bin/env python3
"""
Data Loading Utilities for Spectral-LLM Training

Handles:
- TinyStories dataset loading
- GPT-2 tokenization
- Batching and shuffling
"""

import os
import numpy as np
from typing import Iterator, Dict
import jax.numpy as jnp
from transformers import GPT2Tokenizer
from datasets import load_dataset


class TinyStoriesDataLoader:
    """
    Data loader for TinyStories dataset.

    Uses GPT-2 tokenizer (32K vocab) and creates batches for training.
    """

    def __init__(
        self,
        batch_size: int = 4,
        seq_length: int = 512,
        split: str = 'train',
        num_workers: int = 4,
        cache_dir: str = None,
        max_examples: int = None
    ):
        """
        Initialize data loader.

        Args:
            batch_size: Number of sequences per batch
            seq_length: Maximum sequence length
            split: 'train' or 'validation'
            num_workers: Number of workers for data loading
            cache_dir: Cache directory for dataset
            max_examples: Maximum number of examples to use (for quick testing)
        """
        self.batch_size = batch_size
        self.seq_length = seq_length
        self.split = split

        # Initialize tokenizer
        print(f"Loading GPT-2 tokenizer...")
        self.tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
        self.tokenizer.pad_token = self.tokenizer.eos_token

        # Load dataset
        print(f"Loading TinyStories dataset ({split} split)...")
        if cache_dir is None:
            cache_dir = os.path.expanduser('~/.cache/tinystories')

        self.dataset = load_dataset(
            'roneneldan/TinyStories',
            split=split,
            cache_dir=cache_dir
        )

        # Limit dataset size for quick testing
        if max_examples is not None and max_examples < len(self.dataset):
            self.dataset = self.dataset.select(range(max_examples))
            print(f"  ✓ Limited to {len(self.dataset):,} examples (for quick testing)")
        else:
            print(f"  ✓ Loaded {len(self.dataset):,} examples")
        print(f"  ✓ Vocab size: {len(self.tokenizer):,}")

        # Pre-tokenize dataset for faster iteration
        print(f"Tokenizing dataset...")
        self.tokenized_data = self._tokenize_dataset()
        print(f"  ✓ Tokenization complete")

    def _tokenize_dataset(self):
        """Pre-tokenize entire dataset using parallel CPU tokenization."""
        import os

        # Determine number of CPU cores for parallel tokenization
        cpu_count = os.cpu_count() or 4
        num_proc = min(cpu_count, 16) # Use available cores up to 16
        
        print(f"  Using {num_proc} CPU cores for parallel tokenization...")

        # Define tokenization function (will be mapped over dataset)
        def tokenize_function(examples):
            """Tokenize a batch of examples."""
            return self.tokenizer(
                examples['text'],
                add_special_tokens=True,
                truncation=True,
                max_length=self.seq_length,
                return_attention_mask=False,  # We don't need attention masks
                return_token_type_ids=False   # We don't need token type IDs
            )

        # Tokenize in parallel using all CPU cores
        tokenized_dataset = self.dataset.map(
            tokenize_function,
            batched=True,
            batch_size=1000,  # Process 1000 examples at a time
            num_proc=num_proc,  # Parallel processing
            remove_columns=self.dataset.column_names,  # Remove original text
            desc=f"Tokenizing {self.split} split"  # Progress bar description
        )

        # Filter out sequences that are too short
        # Also convert to list format for compatibility with existing code
        print(f"  Filtering sequences (min length: 32 tokens)...")
        tokenized = []
        for item in tokenized_dataset:
            tokens = item['input_ids']
            if len(tokens) >= 32:  # Minimum length
                tokenized.append(tokens)

        print(f"  ✓ Kept {len(tokenized):,} / {len(tokenized_dataset):,} sequences")

        return tokenized

    def __len__(self):
        """Number of batches in dataset."""
        return len(self.tokenized_data) // self.batch_size

    def get_batch_iterator(self, shuffle: bool = True, seed: int = None, prefetch: int = 2, use_gpu_cache: bool = True) -> Iterator[Dict[str, jnp.ndarray]]:
        """
        Create batch iterator with GPU-optimized data loading.

        Args:
            shuffle: Whether to shuffle data
            seed: Random seed for shuffling
            prefetch: Number of batches to prefetch to GPU (default 2)
            use_gpu_cache: Pre-load all batches to GPU memory (faster, uses more VRAM)

        Yields:
            Batches of {'input_ids': array} already on GPU
        """
        import jax

        indices = np.arange(len(self.tokenized_data))

        if shuffle:
            rng = np.random.RandomState(seed)
            rng.shuffle(indices)

        # GPU-cached mode: TRUE GPU caching - pre-load ALL batches to GPU before training
        if use_gpu_cache:
            import sys

            # STEP 1: Create all batches on GPU upfront (eliminates CPU→GPU transfers during training)
            num_batches = (len(indices) // self.batch_size)

            print(f"  Pre-loading {num_batches} batches to GPU memory...", flush=True)
            sys.stdout.flush()

            cached_batches = []

            for batch_idx in range(num_batches):
                start_idx = batch_idx * self.batch_size
                batch_indices = indices[start_idx:start_idx + self.batch_size]

                # Get sequences for this batch
                sequences = [self.tokenized_data[i] for i in batch_indices]

                # Pad to max length in batch
                max_len = min(max(len(s) for s in sequences), self.seq_length)

                # Pad sequences (CPU, once)
                padded = np.zeros((self.batch_size, max_len), dtype=np.int32)
                for i, seq in enumerate(sequences):
                    seq_len = min(len(seq), max_len)
                    padded[i, :seq_len] = seq[:seq_len]

                # Transfer to GPU and cache (happens ONCE, before training starts)
                batch = {'input_ids': jax.device_put(jnp.array(padded))}
                cached_batches.append(batch)

                # Progress indicator every 1000 batches
                if (batch_idx + 1) % 1000 == 0:
                    print(f"    Cached {batch_idx + 1}/{num_batches} batches...", flush=True)
                    sys.stdout.flush()

            print(f"  ✓ All {len(cached_batches)} batches cached on GPU", flush=True)
            sys.stdout.flush()

            # STEP 2: Yield from pre-cached batches (NO CPU→GPU transfers during training!)
            for batch in cached_batches:
                yield batch

        else:
            # Streaming mode with background thread (lower VRAM, slightly slower)
            from threading import Thread
            from queue import Queue

            batch_queue = Queue(maxsize=prefetch)

            def producer():
                for start_idx in range(0, len(indices) - self.batch_size + 1, self.batch_size):
                    batch_indices = indices[start_idx:start_idx + self.batch_size]

                    # Get sequences for this batch
                    sequences = [self.tokenized_data[i] for i in batch_indices]

                    # Pad to max length in batch
                    max_len = min(max(len(s) for s in sequences), self.seq_length)

                    # Pad sequences (CPU)
                    padded = np.zeros((self.batch_size, max_len), dtype=np.int32)
                    for i, seq in enumerate(sequences):
                        seq_len = min(len(seq), max_len)
                        padded[i, :seq_len] = seq[:seq_len]

                    # Convert to JAX array and transfer to GPU
                    batch = {'input_ids': jax.device_put(jnp.array(padded))}
                    batch_queue.put(batch)

                # Signal end
                batch_queue.put(None)

            # Start producer thread
            producer_thread = Thread(target=producer, daemon=True)
            producer_thread.start()

            # Consumer: Yield batches as they become available
            while True:
                batch = batch_queue.get()
                if batch is None:
                    break
                yield batch

            producer_thread.join()


def get_data_stats(dataloader: TinyStoriesDataLoader):
    """
    Compute statistics about the dataset.

    Args:
        dataloader: TinyStoriesDataLoader instance

    Returns:
        Dict of statistics
    """
    total_tokens = sum(len(seq) for seq in dataloader.tokenized_data)
    avg_length = total_tokens / len(dataloader.tokenized_data)

    lengths = [len(seq) for seq in dataloader.tokenized_data]

    return {
        'num_sequences': len(dataloader.tokenized_data),
        'num_batches': len(dataloader),
        'total_tokens': total_tokens,
        'avg_seq_length': avg_length,
        'min_seq_length': min(lengths),
        'max_seq_length': max(lengths),
        'tokens_per_batch': total_tokens / len(dataloader) if len(dataloader) > 0 else 0
    }


if __name__ == "__main__":
    print("="*80)
    print(" TESTING DATA LOADER")
    print("="*80)

    # Create data loader
    print("\n[1/3] Creating data loader...")
    loader = TinyStoriesDataLoader(
        batch_size=4,
        seq_length=512,
        split='train'
    )

    # Get statistics
    print("\n[2/3] Computing dataset statistics...")
    stats = get_data_stats(loader)
    print(f"  Sequences: {stats['num_sequences']:,}")
    print(f"  Batches: {stats['num_batches']:,}")
    print(f"  Total tokens: {stats['total_tokens']:,}")
    print(f"  Avg sequence length: {stats['avg_seq_length']:.1f}")
    print(f"  Min/Max length: {stats['min_seq_length']} / {stats['max_seq_length']}")
    print(f"  Tokens per batch: {stats['tokens_per_batch']:.1f}")

    # Test batch iteration
    print("\n[3/3] Testing batch iteration...")
    iterator = loader.get_batch_iterator(shuffle=True, seed=42)

    batch = next(iterator)
    print(f"  ✓ Batch shape: {batch['input_ids'].shape}")
    print(f"  ✓ Batch dtype: {batch['input_ids'].dtype}")
    print(f"  ✓ First sequence (decoded): {loader.tokenizer.decode(batch['input_ids'][0][:50])}...")

    print("\n" + "="*80)
    print(" DATA LOADER: ALL TESTS PASSED ✓")
    print("="*80)
