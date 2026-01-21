"""
Domain-specific dataset loaders for the 6-Mother architecture.

Updated version with large datasets (100K+ samples each) and proper text extraction.
"""

import os
from pathlib import Path
from typing import List, Dict, Optional
from functools import partial
import numpy as np
from datasets import load_dataset, concatenate_datasets, Dataset
from transformers import GPT2Tokenizer

from domain_config import DOMAIN_CONFIGS
from synthetic_logic import SyntheticLogicGenerator


# Text extraction helpers
def extract_qa(example):
    """Extract from Q&A datasets like SQuAD, GSM8K."""
    parts = []
    if 'question' in example:
        parts.append(f"Q: {example['question']}")
    if 'answer' in example:
        parts.append(f"A: {example['answer']}")
    elif 'answers' in example:
        if isinstance(example['answers'], dict) and 'text' in example['answers']:
            ans = example['answers']['text']
            if isinstance(ans, list) and ans:
                parts.append(f"A: {ans[0]}")
    return " ".join(parts)


def extract_nli(example):
    """Extract from NLI datasets like MNLI, SNLI."""
    parts = []
    if 'premise' in example:
        parts.append(f"Premise: {example['premise']}")
    if 'hypothesis' in example:
        parts.append(f"Hypothesis: {example['hypothesis']}")
    return " ".join(parts)


def extract_choice(example):
    """Extract from multiple choice datasets like ARC, HellaSwag."""
    parts = []
    if 'question' in example:
        parts.append(example['question'])
    elif 'ctx' in example:
        parts.append(example['ctx'])
    if 'choices' in example:
        choices = example['choices']
        if isinstance(choices, dict) and 'text' in choices:
            parts.extend(choices['text'])
    elif 'endings' in example:
        parts.extend(example['endings'])
    return " ".join(parts)


def extract_conversation(example):
    """Extract from conversational datasets like HH-RLHF, OpenAssistant."""
    if 'chosen' in example:
        return example['chosen']
    if 'text' in example:
        return example['text']
    if 'messages' in example and isinstance(example['messages'], list):
        return " ".join([m.get('content', '') if isinstance(m, dict) else str(m)
                        for m in example['messages']])
    return ""


def extract_text(example):
    """Extract from text classification datasets."""
    for field in ['text', 'sentence', 'content']:
        if field in example and example[field]:
            return example[field]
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
        target_samples: int = 100000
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

    def _tokenize(self, examples, extract_fn):
        """Tokenize with custom extraction function - returns tokenizer output only."""
        # Handle batched examples
        if isinstance(examples, dict) and len(examples) > 0:
            first_key = list(examples.keys())[0]
            # Check if batched
            if isinstance(examples[first_key], (list, tuple)):
                batch_size = len(examples[first_key])
                texts = []
                for i in range(batch_size):
                    example = {k: v[i] for k, v in examples.items()}
                    text = extract_fn(example)
                    texts.append(text if (text and len(text) > 0) else " ")
            else:
                # Single example
                text = extract_fn(examples)
                texts = [text if (text and len(text) > 0) else " "]
        else:
            text = extract_fn(examples)
            texts = [text if (text and len(text) > 0) else " "]

        # Tokenize and return tokenizer output directly
        return self.tokenizer(
            texts,
            padding='max_length',
            truncation=True,
            max_length=self.max_length
        )

    def _add_labels(self, examples):
        """Add labels column (copy of input_ids) in a separate step."""
        examples['labels'] = examples['input_ids']
        return examples

    def _load_hf(self, name: str, config: str = None, split: str = None):
        """Load HuggingFace dataset."""
        try:
            ds = load_dataset(name, config) if config else load_dataset(name)
            if split:
                return ds[split]
            return ds['train'] if 'train' in ds else ds[list(ds.keys())[0]]
        except Exception as e:
            print(f"  Error loading {name}: {e}")
            return None

    def _process_datasets(self, dataset_specs, num_proc=None):
        """Process multiple datasets with extraction functions."""
        # Disable multiprocessing for now (tokenizer pickling issues)
        num_proc = None

        weights = [w for _, _, _, w in dataset_specs]
        weights = [w / sum(weights) for w in weights]  # Normalize

        all_tokenized = []

        for i, (name, config, extract_fn, weight) in enumerate(dataset_specs):
            n_samples = int(self.target_samples * weights[i])

            print(f"  [{i+1}/{len(dataset_specs)}] {name}")
            ds = self._load_hf(name, config)
            if ds is None:
                continue

            print(f"    Loaded {len(ds):,} samples, sampling {n_samples:,}")

            # Sample before tokenization
            if len(ds) > n_samples:
                indices = np.random.choice(len(ds), n_samples, replace=False)
                ds = ds.select(indices)

            # Tokenize (two-step: tokenize then add labels)
            tokenize_fn = partial(self._tokenize, extract_fn=extract_fn)
            tokenized = ds.map(
                tokenize_fn,
                batched=True,
                remove_columns=ds.column_names,
                num_proc=num_proc,
                desc=f"Tokenizing {name}"
            ).map(self._add_labels, batched=True)
            all_tokenized.append(tokenized)

        mixed = concatenate_datasets(all_tokenized)
        return mixed.shuffle(seed=42)

    def save_to_cache(self):
        cache_path = self.cache_dir / 'dataset_arrow'
        print(f"  Saving {len(self.dataset):,} samples to cache")
        self.dataset.save_to_disk(str(cache_path))

    def load_from_cache(self) -> bool:
        cache_path = self.cache_dir / 'dataset_arrow'
        if cache_path.exists() and self.use_cache:
            from datasets import load_from_disk
            self.dataset = load_from_disk(str(cache_path))
            print(f"  Loaded {len(self.dataset):,} cached samples")
            return True
        return False


class LogicDataset(BaseDomainDataset):
    """M₁ Logic: 100K samples from math/reasoning datasets."""

    def __init__(self, **kwargs):
        super().__init__(mother_key='M1_logic', **kwargs)
        self.synthetic_generator = SyntheticLogicGenerator(seed=42)

    def load_and_preprocess(self):
        if self.load_from_cache():
            return

        print(f"Loading {self.mother_key}...")

        # Generate synthetic (30%)
        n_synthetic = int(self.target_samples * 0.3)
        print(f"  Generating {n_synthetic:,} synthetic samples...")
        samples = self.synthetic_generator.generate_dataset(
            num_samples=n_synthetic,
            tautology_ratio=0.33,
            contradiction_ratio=0.33,
            contingent_ratio=0.34
        )
        synthetic_ds = Dataset.from_dict({
            'text': [s['text'] for s in samples],
            'label': [s['label'] for s in samples]
        })
        tokenize_fn = partial(self._tokenize, extract_fn=extract_text)
        synthetic_tokenized = synthetic_ds.map(
            tokenize_fn,
            batched=True,
            remove_columns=synthetic_ds.column_names,
            num_proc=None,
            desc="Tokenizing synthetic"
        ).map(self._add_labels, batched=True)

        # Real datasets (70%)
        real_specs = [
            ('openai/gsm8k', 'main', extract_qa, 0.25),
            ('allenai/ai2_arc', 'ARC-Challenge', extract_choice, 0.15),
            ('allenai/ai2_arc', 'ARC-Easy', extract_choice, 0.15),
            ('google/boolq', None, extract_qa, 0.15),
        ]

        real_tokenized = self._process_datasets(real_specs)

        # Combine
        self.dataset = concatenate_datasets([synthetic_tokenized, real_tokenized]).shuffle(seed=42)
        self.save_to_cache()
        print(f"✓ Loaded {len(self.dataset):,} samples for {self.mother_key}")


class EpistemicDataset(BaseDomainDataset):
    """M₂ Epistemic: 100K samples from NLI and fact-checking."""

    def __init__(self, **kwargs):
        super().__init__(mother_key='M2_epistemic', **kwargs)

    def load_and_preprocess(self):
        if self.load_from_cache():
            return

        print(f"Loading {self.mother_key}...")

        specs = [
            ('stanfordnlp/snli', None, extract_nli, 0.40),
            ('nyu-mll/multi_nli', None, extract_nli, 0.30),
            ('facebook/anli', None, extract_nli, 0.15),
            ('yelp_review_full', None, extract_text, 0.15),
        ]

        self.dataset = self._process_datasets(specs)
        self.save_to_cache()
        print(f"✓ Loaded {len(self.dataset):,} samples for {self.mother_key}")


class TimeDataset(BaseDomainDataset):
    """M₃ Time: 100K samples from Q&A and reasoning."""

    def __init__(self, **kwargs):
        super().__init__(mother_key='M3_time', **kwargs)

    def load_and_preprocess(self):
        if self.load_from_cache():
            return

        print(f"Loading {self.mother_key}...")

        specs = [
            ('rajpurkar/squad_v2', None, extract_qa, 0.40),
            ('ucinlp/drop', None, extract_qa, 0.30),
            ('rajpurkar/squad', None, extract_qa, 0.30),
        ]

        self.dataset = self._process_datasets(specs)
        self.save_to_cache()
        print(f"✓ Loaded {len(self.dataset):,} samples for {self.mother_key}")


class CausalDataset(BaseDomainDataset):
    """M₄ Causal: 100K samples from commonsense reasoning."""

    def __init__(self, **kwargs):
        super().__init__(mother_key='M4_causal', **kwargs)

    def load_and_preprocess(self):
        if self.load_from_cache():
            return

        print(f"Loading {self.mother_key}...")

        specs = [
            ('winogrande', 'winogrande_xl', extract_choice, 0.50),
            ('Rowan/hellaswag', None, extract_choice, 0.40),
            ('tau/commonsense_qa', None, extract_qa, 0.10),
        ]

        self.dataset = self._process_datasets(specs)
        self.save_to_cache()
        print(f"✓ Loaded {len(self.dataset):,} samples for {self.mother_key}")


class DomainDataset(BaseDomainDataset):
    """M₅ Domain: 100K samples from diverse knowledge domains."""

    def __init__(self, **kwargs):
        super().__init__(mother_key='M5_domain', **kwargs)

    def load_and_preprocess(self):
        if self.load_from_cache():
            return

        print(f"Loading {self.mother_key}...")

        specs = [
            ('ag_news', None, extract_text, 0.40),
            ('allenai/sciq', None, extract_qa, 0.30),
            ('openai/gsm8k', 'main', extract_qa, 0.20),
            ('tau/commonsense_qa', None, extract_qa, 0.10),
        ]

        self.dataset = self._process_datasets(specs)
        self.save_to_cache()
        print(f"✓ Loaded {len(self.dataset):,} samples for {self.mother_key}")


class EthicsDataset(BaseDomainDataset):
    """M₆ Ethics: 100K samples from alignment datasets."""

    def __init__(self, **kwargs):
        super().__init__(mother_key='M6_ethics', **kwargs)

    def load_and_preprocess(self):
        if self.load_from_cache():
            return

        print(f"Loading {self.mother_key}...")

        specs = [
            ('Anthropic/hh-rlhf', None, extract_conversation, 0.50),
            ('OpenAssistant/oasst1', None, extract_conversation, 0.30),
            ('PKU-Alignment/PKU-SafeRLHF', None, extract_conversation, 0.20),
        ]

        self.dataset = self._process_datasets(specs)
        self.save_to_cache()
        print(f"✓ Loaded {len(self.dataset):,} samples for {self.mother_key}")


# Factory function
def load_domain_dataset(mother_key: str, **kwargs):
    """Load the appropriate domain dataset."""
    dataset_classes = {
        'M1_logic': LogicDataset,
        'M2_epistemic': EpistemicDataset,
        'M3_time': TimeDataset,
        'M4_causal': CausalDataset,
        'M5_domain': DomainDataset,
        'M6_ethics': EthicsDataset,
    }

    dataset_class = dataset_classes.get(mother_key)
    if dataset_class is None:
        raise ValueError(f"Unknown mother key: {mother_key}")

    dataset = dataset_class(**kwargs)
    dataset.load_and_preprocess()
    return dataset
