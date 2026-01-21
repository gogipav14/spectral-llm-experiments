"""
Simple domain dataset loaders using HuggingFace standard patterns.
Avoids functools.partial which causes issues with datasets.map().
"""

import os
from pathlib import Path
import numpy as np
from datasets import load_dataset, concatenate_datasets, Dataset
from transformers import GPT2Tokenizer

from domain_config import DOMAIN_CONFIGS
from synthetic_logic import SyntheticLogicGenerator

# Global tokenizer (avoids pickling issues)
_tokenizer = None

def get_tokenizer(max_length=128):
    """Get or create global tokenizer."""
    global _tokenizer
    if _tokenizer is None:
        _tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
        _tokenizer.pad_token = _tokenizer.eos_token
    return _tokenizer


def safe_get_field(example, fields, default=""):
    """
    Safely get first available field from example.

    Args:
        example: Dictionary containing dataset fields
        fields: String or list of field names to try
        default: Default value if no fields found

    Returns:
        Value of first available field, or default
    """
    if isinstance(fields, str):
        fields = [fields]
    for field in fields:
        if field in example and example[field]:
            return example[field]
    return default


def safe_join_list(items, default=""):
    """
    Safely join list items into string.

    Args:
        items: List to join, or single item
        default: Default if items is None or empty

    Returns:
        Joined string
    """
    if items is None:
        return default
    if isinstance(items, str):
        return items
    if isinstance(items, (list, tuple)):
        if len(items) == 0:
            return default
        return " ".join(str(item) for item in items)
    return str(items)


class BaseDomainDataset:
    """Base class for domain-specific datasets."""

    def __init__(
        self,
        mother_key: str,
        max_length: int = 128,
        cache_dir: str = './data/preprocessed',
        use_cache: bool = True,
        target_samples: int = 100000
    ):
        self.mother_key = mother_key
        self.config = DOMAIN_CONFIGS[mother_key]
        self.max_length = max_length
        self.cache_dir = Path(cache_dir) / mother_key
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.use_cache = use_cache
        self.target_samples = target_samples
        self.dataset = None

    def _load_and_sample(self, name: str, config: str, n_samples: int):
        """Load dataset and sample n_samples from it."""
        try:
            ds = load_dataset(name, config) if config else load_dataset(name)

            # Get train split
            if 'train' in ds:
                ds = ds['train']
            elif 'validation' in ds:
                print(f"    No train split, using validation")
                ds = ds['validation']
            else:
                ds = ds[list(ds.keys())[0]]

            # Sample
            if len(ds) > n_samples:
                indices = np.random.choice(len(ds), n_samples, replace=False)
                ds = ds.select(indices)

            return ds
        except Exception as e:
            print(f"    Error loading {name}: {str(e)[:100]}")
            return None

    def _tokenize_and_add_labels(self, ds, tokenize_fn):
        """Tokenize dataset and add labels in two steps."""
        # Step 1: Tokenize
        ds = ds.map(tokenize_fn, batched=True, remove_columns=ds.column_names)

        # Step 2: Add labels
        def add_labels(examples):
            examples['labels'] = examples['input_ids']
            return examples

        ds = ds.map(add_labels, batched=True)
        return ds

    def save_to_cache(self):
        """Save to Arrow cache."""
        cache_path = self.cache_dir / 'dataset_arrow'
        print(f"  Saving {len(self.dataset):,} samples to cache")
        self.dataset.save_to_disk(str(cache_path))

    def load_from_cache(self) -> bool:
        """Load from Arrow cache."""
        cache_path = self.cache_dir / 'dataset_arrow'
        if cache_path.exists() and self.use_cache:
            from datasets import load_from_disk
            self.dataset = load_from_disk(str(cache_path))
            print(f"  Loaded {len(self.dataset):,} cached samples")
            return True
        return False


class LogicDataset(BaseDomainDataset):
    """M₁ Logic: Math and reasoning datasets."""

    def __init__(self, **kwargs):
        super().__init__(mother_key='M1_logic', **kwargs)
        self.synthetic_generator = SyntheticLogicGenerator(seed=42)

    def load_and_preprocess(self):
        if self.load_from_cache():
            return

        print(f"Loading {self.mother_key}...")
        all_datasets = []

        # Synthetic (30%)
        n_synthetic = int(self.target_samples * 0.3)
        print(f"  Generating {n_synthetic:,} synthetic samples...")
        samples = self.synthetic_generator.generate_dataset(
            num_samples=n_synthetic,
            tautology_ratio=0.33,
            contradiction_ratio=0.33,
            contingent_ratio=0.34
        )
        synthetic_ds = Dataset.from_dict({
            'text': [s['text'] for s in samples]
        })

        def tokenize_text(examples):
            tokenizer = get_tokenizer(self.max_length)
            return tokenizer(examples['text'], max_length=self.max_length,
                           padding='max_length', truncation=True)

        synthetic_tok = self._tokenize_and_add_labels(synthetic_ds, tokenize_text)
        all_datasets.append(synthetic_tok)

        # Real datasets (70%)
        real_configs = [
            ('openai/gsm8k', 'main', 0.25),
            ('allenai/ai2_arc', 'ARC-Challenge', 0.15),
            ('allenai/ai2_arc', 'ARC-Easy', 0.15),
            ('google/boolq', None, 0.15),
        ]

        for name, config, weight in real_configs:
            n = int(self.target_samples * 0.7 * weight / sum(w for _, _, w in real_configs))
            print(f"  Loading {name} ({n:,} samples)...")
            ds = self._load_and_sample(name, config, n)
            if ds is None:
                continue

            # Define tokenization based on dataset
            if 'gsm8k' in name:
                def tokenize_fn(examples):
                    tokenizer = get_tokenizer(self.max_length)
                    texts = [f"Q: {q} A: {a}" for q, a in zip(examples['question'], examples['answer'])]
                    return tokenizer(texts, max_length=self.max_length, padding='max_length', truncation=True)
            elif 'arc' in name.lower():
                def tokenize_fn(examples):
                    tokenizer = get_tokenizer(self.max_length)
                    texts = []
                    for i in range(len(examples['question'])):
                        q = examples['question'][i]
                        choices = ' '.join(examples['choices'][i]['text'])
                        texts.append(f"{q} {choices}")
                    return tokenizer(texts, max_length=self.max_length, padding='max_length', truncation=True)
            else:  # boolq
                def tokenize_fn(examples):
                    tokenizer = get_tokenizer(self.max_length)
                    texts = [f"Q: {q} Passage: {p}" for q, p in zip(examples['question'], examples['passage'])]
                    return tokenizer(texts, max_length=self.max_length, padding='max_length', truncation=True)

            ds_tok = self._tokenize_and_add_labels(ds, tokenize_fn)
            all_datasets.append(ds_tok)

        # Combine and shuffle
        self.dataset = concatenate_datasets(all_datasets).shuffle(seed=42)
        self.save_to_cache()
        print(f"✓ Loaded {len(self.dataset):,} samples for {self.mother_key}")


class EpistemicDataset(BaseDomainDataset):
    """M₂ Epistemic: NLI and fact-checking datasets."""

    def __init__(self, **kwargs):
        super().__init__(mother_key='M2_epistemic', **kwargs)

    def load_and_preprocess(self):
        if self.load_from_cache():
            return

        print(f"Loading {self.mother_key}...")
        all_datasets = []

        configs = [
            ('stanfordnlp/snli', None, 0.40),
            ('nyu-mll/multi_nli', None, 0.30),
            ('facebook/anli', None, 0.15),
            ('yelp_review_full', None, 0.15),
        ]

        for name, config, weight in configs:
            n = int(self.target_samples * weight)
            print(f"  Loading {name} ({n:,} samples)...")
            ds = self._load_and_sample(name, config, n)
            if ds is None:
                continue

            # Tokenize based on dataset type
            if 'nli' in name.lower() or 'snli' in name.lower() or 'anli' in name.lower():
                def tokenize_fn(examples):
                    tokenizer = get_tokenizer(self.max_length)
                    texts = [f"Premise: {p} Hypothesis: {h}"
                            for p, h in zip(examples['premise'], examples['hypothesis'])]
                    return tokenizer(texts, max_length=self.max_length, padding='max_length', truncation=True)
            else:  # yelp
                def tokenize_fn(examples):
                    tokenizer = get_tokenizer(self.max_length)
                    return tokenizer(examples['text'], max_length=self.max_length,
                                   padding='max_length', truncation=True)

            ds_tok = self._tokenize_and_add_labels(ds, tokenize_fn)
            all_datasets.append(ds_tok)

        self.dataset = concatenate_datasets(all_datasets).shuffle(seed=42)
        self.save_to_cache()
        print(f"✓ Loaded {len(self.dataset):,} samples for {self.mother_key}")


class TimeDataset(BaseDomainDataset):
    """M₃ Time: QA and reading comprehension."""

    def __init__(self, **kwargs):
        super().__init__(mother_key='M3_time', **kwargs)

    def load_and_preprocess(self):
        if self.load_from_cache():
            return

        print(f"Loading {self.mother_key}...")
        all_datasets = []

        configs = [
            ('rajpurkar/squad_v2', None, 0.40),
            ('ucinlp/drop', None, 0.30),
            ('rajpurkar/squad', None, 0.30),
        ]

        for name, config, weight in configs:
            n = int(self.target_samples * weight)
            print(f"  Loading {name} ({n:,} samples)...")
            ds = self._load_and_sample(name, config, n)
            if ds is None:
                continue

            def tokenize_fn(examples):
                tokenizer = get_tokenizer(self.max_length)
                texts = []
                for i in range(len(examples['question'])):
                    q = examples['question'][i]
                    ctx = examples['context'][i] if 'context' in examples else examples.get('passage', [''])[i]
                    texts.append(f"Context: {ctx[:200]} Q: {q}")
                return tokenizer(texts, max_length=self.max_length, padding='max_length', truncation=True)

            ds_tok = self._tokenize_and_add_labels(ds, tokenize_fn)
            all_datasets.append(ds_tok)

        self.dataset = concatenate_datasets(all_datasets).shuffle(seed=42)
        self.save_to_cache()
        print(f"✓ Loaded {len(self.dataset):,} samples for {self.mother_key}")


class CausalDataset(BaseDomainDataset):
    """M₄ Causal: Commonsense reasoning."""

    def __init__(self, **kwargs):
        super().__init__(mother_key='M4_causal', **kwargs)

    def load_and_preprocess(self):
        if self.load_from_cache():
            return

        print(f"Loading {self.mother_key}...")
        all_datasets = []

        configs = [
            ('winogrande', 'winogrande_xl', 0.50),
            ('Rowan/hellaswag', None, 0.40),
            ('tau/commonsense_qa', None, 0.10),
        ]

        for name, config, weight in configs:
            n = int(self.target_samples * weight)
            print(f"  Loading {name} ({n:,} samples)...")
            ds = self._load_and_sample(name, config, n)
            if ds is None:
                continue

            if 'winogrande' in name:
                def tokenize_fn(examples):
                    tokenizer = get_tokenizer(self.max_length)
                    texts = []
                    batch_size = len(examples.get('sentence', []))
                    for i in range(batch_size):
                        s = safe_get_field({k: v[i] for k, v in examples.items()}, 'sentence', '')
                        o1 = safe_get_field({k: v[i] for k, v in examples.items()}, 'option1', '')
                        o2 = safe_get_field({k: v[i] for k, v in examples.items()}, 'option2', '')
                        texts.append(f"{s} Option1: {o1} Option2: {o2}")
                    return tokenizer(texts, max_length=self.max_length, padding='max_length', truncation=True)
            elif 'hellaswag' in name:
                def tokenize_fn(examples):
                    tokenizer = get_tokenizer(self.max_length)
                    texts = []
                    batch_size = len(examples.get('ctx', examples.get('context', [])))
                    for i in range(batch_size):
                        example = {k: v[i] for k, v in examples.items()}
                        ctx = safe_get_field(example, ['ctx', 'context'], '')
                        endings = safe_get_field(example, ['endings', 'choices'], [])
                        endings_str = safe_join_list(endings, '')
                        texts.append(f"{ctx} {endings_str}")
                    return tokenizer(texts, max_length=self.max_length, padding='max_length', truncation=True)
            else:  # commonsense_qa
                def tokenize_fn(examples):
                    tokenizer = get_tokenizer(self.max_length)
                    texts = []
                    batch_size = len(examples.get('question', []))
                    for i in range(batch_size):
                        example = {k: v[i] for k, v in examples.items()}
                        q = safe_get_field(example, 'question', '')
                        choices = safe_get_field(example, 'choices', {})
                        # choices might be a dict with 'text' key or a list
                        if isinstance(choices, dict) and 'text' in choices:
                            choices_str = safe_join_list(choices['text'], '')
                        else:
                            choices_str = safe_join_list(choices, '')
                        texts.append(f"Q: {q} Choices: {choices_str}")
                    return tokenizer(texts, max_length=self.max_length, padding='max_length', truncation=True)

            try:
                ds_tok = self._tokenize_and_add_labels(ds, tokenize_fn)
                all_datasets.append(ds_tok)
            except Exception as e:
                print(f"    ✗ Error tokenizing {name}: {e}")
                continue

        self.dataset = concatenate_datasets(all_datasets).shuffle(seed=42)
        self.save_to_cache()
        print(f"✓ Loaded {len(self.dataset):,} samples for {self.mother_key}")


class DomainDataset(BaseDomainDataset):
    """M₅ Domain: Cross-domain knowledge."""

    def __init__(self, **kwargs):
        super().__init__(mother_key='M5_domain', **kwargs)

    def load_and_preprocess(self):
        if self.load_from_cache():
            return

        print(f"Loading {self.mother_key}...")
        all_datasets = []

        configs = [
            ('ag_news', None, 0.40),
            ('allenai/sciq', None, 0.30),
            ('openai/gsm8k', 'main', 0.20),
            ('tau/commonsense_qa', None, 0.10),
        ]

        for name, config, weight in configs:
            n = int(self.target_samples * weight)
            print(f"  Loading {name} ({n:,} samples)...")
            ds = self._load_and_sample(name, config, n)
            if ds is None:
                continue

            if 'ag_news' in name:
                def tokenize_fn(examples):
                    tokenizer = get_tokenizer(self.max_length)
                    texts = []
                    batch_size = len(examples.get('text', []))
                    for i in range(batch_size):
                        text = safe_get_field({k: v[i] for k, v in examples.items()}, 'text', '')
                        texts.append(text)
                    return tokenizer(texts, max_length=self.max_length,
                                   padding='max_length', truncation=True)
            elif 'sciq' in name:
                def tokenize_fn(examples):
                    tokenizer = get_tokenizer(self.max_length)
                    texts = []
                    batch_size = len(examples.get('question', []))
                    for i in range(batch_size):
                        example = {k: v[i] for k, v in examples.items()}
                        q = safe_get_field(example, 'question', '')
                        a = safe_get_field(example, 'correct_answer', '')
                        texts.append(f"Q: {q} A: {a}")
                    return tokenizer(texts, max_length=self.max_length, padding='max_length', truncation=True)
            elif 'gsm8k' in name:
                def tokenize_fn(examples):
                    tokenizer = get_tokenizer(self.max_length)
                    texts = []
                    batch_size = len(examples.get('question', []))
                    for i in range(batch_size):
                        example = {k: v[i] for k, v in examples.items()}
                        q = safe_get_field(example, 'question', '')
                        a = safe_get_field(example, 'answer', '')
                        texts.append(f"Q: {q} A: {a}")
                    return tokenizer(texts, max_length=self.max_length, padding='max_length', truncation=True)
            else:  # commonsense_qa
                def tokenize_fn(examples):
                    tokenizer = get_tokenizer(self.max_length)
                    texts = []
                    batch_size = len(examples.get('question', []))
                    for i in range(batch_size):
                        example = {k: v[i] for k, v in examples.items()}
                        q = safe_get_field(example, 'question', '')
                        choices = safe_get_field(example, 'choices', {})
                        # choices might be a dict with 'text' key or a list
                        if isinstance(choices, dict) and 'text' in choices:
                            choices_str = safe_join_list(choices['text'], '')
                        else:
                            choices_str = safe_join_list(choices, '')
                        texts.append(f"Q: {q} Choices: {choices_str}")
                    return tokenizer(texts, max_length=self.max_length, padding='max_length', truncation=True)

            try:
                ds_tok = self._tokenize_and_add_labels(ds, tokenize_fn)
                all_datasets.append(ds_tok)
            except Exception as e:
                print(f"    ✗ Error tokenizing {name}: {e}")
                continue

        self.dataset = concatenate_datasets(all_datasets).shuffle(seed=42)
        self.save_to_cache()
        print(f"✓ Loaded {len(self.dataset):,} samples for {self.mother_key}")


class EthicsDataset(BaseDomainDataset):
    """M₆ Ethics: Value alignment and moral reasoning."""

    def __init__(self, **kwargs):
        super().__init__(mother_key='M6_ethics', **kwargs)

    def load_and_preprocess(self):
        if self.load_from_cache():
            return

        print(f"Loading {self.mother_key}...")
        all_datasets = []

        configs = [
            ('Anthropic/hh-rlhf', None, 0.50),
            ('OpenAssistant/oasst1', None, 0.30),
            ('PKU-Alignment/PKU-SafeRLHF', None, 0.20),
        ]

        for name, config, weight in configs:
            n = int(self.target_samples * weight)
            print(f"  Loading {name} ({n:,} samples)...")
            ds = self._load_and_sample(name, config, n)
            if ds is None:
                continue

            if 'hh-rlhf' in name or 'SafeRLHF' in name:
                def tokenize_fn(examples):
                    tokenizer = get_tokenizer(self.max_length)
                    texts = []
                    batch_size = len(examples.get('chosen', examples.get('text', [])))
                    for i in range(batch_size):
                        example = {k: v[i] for k, v in examples.items()}
                        text = safe_get_field(example, ['chosen', 'rejected', 'text'], '')
                        texts.append(str(text))
                    return tokenizer(texts, max_length=self.max_length, padding='max_length', truncation=True)
            else:  # oasst1
                def tokenize_fn(examples):
                    tokenizer = get_tokenizer(self.max_length)
                    texts = []
                    batch_size = len(examples.get('text', examples.get('content', [])))
                    for i in range(batch_size):
                        example = {k: v[i] for k, v in examples.items()}
                        text = safe_get_field(example, ['text', 'content', 'message'], '')
                        texts.append(str(text))
                    return tokenizer(texts, max_length=self.max_length,
                                   padding='max_length', truncation=True)

            try:
                ds_tok = self._tokenize_and_add_labels(ds, tokenize_fn)
                all_datasets.append(ds_tok)
            except Exception as e:
                print(f"    ✗ Error tokenizing {name}: {e}")
                continue

        self.dataset = concatenate_datasets(all_datasets).shuffle(seed=42)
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
