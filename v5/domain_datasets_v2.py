"""
Domain-specific dataset loaders for the 6-Mother architecture (V2 - Large Datasets).

This version uses large, high-quality datasets with proper text extraction.
"""

import os
from pathlib import Path
from typing import List, Dict, Optional
import numpy as np
from datasets import load_dataset, concatenate_datasets, Dataset
from transformers import GPT2Tokenizer

from domain_config import DOMAIN_CONFIGS
from synthetic_logic import SyntheticLogicGenerator


def extract_qa_text(example):
    """Extract text from Q&A format datasets."""
    parts = []
    if 'question' in example and example['question']:
        parts.append(f"Q: {example['question']}")
    if 'answer' in example and example['answer']:
        parts.append(f"A: {example['answer']}")
    elif 'answers' in example:
        if isinstance(example['answers'], dict) and 'text' in example['answers']:
            ans_list = example['answers']['text']
            if isinstance(ans_list, list) and len(ans_list) > 0:
                parts.append(f"A: {ans_list[0]}")
    return " ".join(parts) if parts else ""


def extract_nli_text(example):
    """Extract text from NLI (Natural Language Inference) datasets."""
    parts = []
    if 'premise' in example and example['premise']:
        parts.append(f"Premise: {example['premise']}")
    if 'hypothesis' in example and example['hypothesis']:
        parts.append(f"Hypothesis: {example['hypothesis']}")
    return " ".join(parts) if parts else ""


def extract_conversation_text(example):
    """Extract text from conversational datasets."""
    if 'chosen' in example and example['chosen']:
        return str(example['chosen'])
    elif 'text' in example and example['text']:
        return str(example['text'])
    elif 'messages' in example:
        # Handle message lists
        if isinstance(example['messages'], list):
            texts = [msg.get('content', '') if isinstance(msg, dict) else str(msg)
                    for msg in example['messages']]
            return " ".join(texts)
    return ""


def extract_text_classification(example):
    """Extract text from text classification datasets."""
    if 'text' in example and example['text']:
        return str(example['text'])
    elif 'sentence' in example and example['sentence']:
        return str(example['sentence'])
    return ""


class BaseDomainDataset:
    """Base class for domain-specific datasets."""

    def __init__(
        self,
        mother_key: str,
        tokenizer_name: str = 'gpt2',
        max_length: int = 128,
        cache_dir: str = './data/preprocessed',
        use_cache: bool = True,
        target_samples: int = 100000  # Increased from 10K
    ):
        self.mother_key = mother_key
        self.config = DOMAIN_CONFIGS[mother_key]
        self.tokenizer = GPT2Tokenizer.from_pretrained(tokenizer_name)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.max_length = max_length
        self.cache_dir = Path(cache_dir) / mother_key
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.use_cache = use_cache
        self.target_samples = target_samples
        self.dataset = None

    def _tokenize_function(self, examples, extract_fn=None):
        """Tokenize a batch of examples with custom extraction."""
        if extract_fn is None:
            extract_fn = extract_text_classification

        # Extract texts
        if isinstance(examples, dict) and len(examples) > 0:
            first_key = list(examples.keys())[0]
            batch_size = len(examples[first_key])
            texts = []
            for i in range(batch_size):
                example = {k: v[i] for k, v in examples.items()}
                text = extract_fn(example)
                texts.append(text if text else "")
        else:
            texts = [extract_fn(examples) if extract_fn(examples) else ""]

        tokenized = self.tokenizer(
            texts,
            padding='max_length',
            truncation=True,
            max_length=self.max_length,
            return_tensors=None
        )

        tokenized['labels'] = tokenized['input_ids'].copy()
        return tokenized

    def _load_hf_dataset(self, dataset_name: str, config_name: Optional[str] = None,
                        split: Optional[str] = None):
        """Load a HuggingFace dataset."""
        try:
            if config_name:
                ds = load_dataset(dataset_name, config_name)
            else:
                ds = load_dataset(dataset_name)

            if split:
                return ds[split]

            if 'train' in ds:
                return ds['train']
            elif 'validation' in ds:
                print(f"  Warning: No 'train' split for {dataset_name}, using 'validation'")
                return ds['validation']
            else:
                split_name = list(ds.keys())[0]
                print(f"  Warning: No 'train' split for {dataset_name}, using '{split_name}'")
                return ds[split_name]
        except Exception as e:
            print(f"  Error loading {dataset_name}: {e}")
            return None

    def _mix_and_tokenize(self, datasets: List[tuple], weights: List[float],
                         extract_fns: List, num_proc: int = None) -> Dataset:
        """
        Mix multiple datasets with custom extraction functions.

        Args:
            datasets: List of (dataset, name) tuples
            weights: Mixing weights
            extract_fns: List of extraction functions for each dataset
            num_proc: Number of processes for parallel tokenization
        """
        assert len(datasets) == len(weights) == len(extract_fns)
        assert abs(sum(weights) - 1.0) < 1e-6, f"Weights must sum to 1.0, got {sum(weights)}"

        if num_proc is None:
            import multiprocessing as mp
            num_proc = max(1, mp.cpu_count() - 1)

        # Calculate target samples per dataset
        target_samples_per_dataset = [int(self.target_samples * w) for w in weights]

        tokenized_datasets = []

        for i, ((ds, name), n_samples, extract_fn) in enumerate(zip(datasets, target_samples_per_dataset, extract_fns)):
            print(f"  [{i+1}/{len(datasets)}] Processing {name}: {len(ds)} samples")

            # Sample first (before tokenization to save time)
            if len(ds) > n_samples:
                indices = np.random.choice(len(ds), size=n_samples, replace=False)
                ds = ds.select(indices)
                print(f"    Sampled {n_samples:,} from {len(ds):,}")
            else:
                print(f"    Using all {len(ds):,} samples (requested {n_samples:,})")

            # Tokenize with custom extraction
            tokenized_ds = ds.map(
                lambda x: self._tokenize_function(x, extract_fn),
                batched=True,
                remove_columns=ds.column_names,
                num_proc=num_proc,
                desc=f"Tokenizing {name}"
            )

            tokenized_datasets.append(tokenized_ds)

        # Concatenate and shuffle
        mixed_dataset = concatenate_datasets(tokenized_datasets)
        mixed_dataset = mixed_dataset.shuffle(seed=42)

        return mixed_dataset

    def save_to_cache(self):
        """Save preprocessed dataset to disk cache (Arrow format)."""
        cache_path = self.cache_dir / 'dataset_arrow'
        print(f"  Saving to cache: {cache_path}")
        self.dataset.save_to_disk(str(cache_path))

        import os
        cache_size_mb = sum(
            os.path.getsize(os.path.join(dirpath, filename))
            for dirpath, _, filenames in os.walk(cache_path)
            for filename in filenames
        ) / (1024 * 1024)
        print(f"  Cache size: {cache_size_mb:.2f} MB")

    def load_from_cache(self) -> bool:
        """Load preprocessed dataset from disk cache."""
        cache_path = self.cache_dir / 'dataset_arrow'
        if cache_path.exists() and self.use_cache:
            print(f"  Loading from cache: {cache_path}")
            from datasets import load_from_disk
            self.dataset = load_from_disk(str(cache_path))
            print(f"  Loaded {len(self.dataset):,} cached samples")
            return True
        return False


# Continue in next message...
