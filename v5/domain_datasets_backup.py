"""
Domain-Specific Dataset Loaders for 6 Mother Layers

Provides dataset classes for each mother layer with:
- HuggingFace datasets integration
- GPT-2 tokenization (max_length=128)
- Disk caching for fast loading
- Weighted dataset mixing
- Synthetic logic generation for M₁
"""

import os
from pathlib import Path
from typing import List, Dict, Optional, Tuple
import numpy as np
from datasets import load_dataset, concatenate_datasets, Dataset
from transformers import GPT2Tokenizer

from domain_config import DOMAIN_CONFIGS
from synthetic_logic import SyntheticLogicGenerator


class BaseDomainDataset:
    """Base class for domain-specific datasets."""

    def __init__(
        self,
        mother_key: str,
        tokenizer_name: str = 'gpt2',
        max_length: int = 128,
        cache_dir: str = './data/preprocessed',
        use_cache: bool = True,
        target_samples: int = 10000
    ):
        """
        Initialize domain dataset.

        Args:
            mother_key: Key in DOMAIN_CONFIGS (e.g., 'M1_logic')
            tokenizer_name: HuggingFace tokenizer name
            max_length: Maximum sequence length
            cache_dir: Directory for cached preprocessed data
            use_cache: Whether to use cached data if available
        """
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

    def _extract_text(self, example):
        """Extract text from a dataset example. Override in subclasses for custom extraction."""
        # Try common text fields
        if 'text' in example and example['text']:
            return str(example['text'])
        elif 'sentence' in example and example['sentence']:
            return str(example['sentence'])
        elif 'question' in example and example['question']:
            return str(example['question'])
        elif 'premise' in example and example['premise']:
            return str(example['premise'])
        else:
            # Try to find any text field
            for key, value in example.items():
                if isinstance(value, str) and value:
                    return value
        return ""

    def _tokenize_function(self, examples):
        """Tokenize a batch of examples."""
        # Extract texts - handle batched input
        if isinstance(examples, dict) and len(examples) > 0:
            # Batched input
            first_key = list(examples.keys())[0]
            batch_size = len(examples[first_key])
            texts = []
            for i in range(batch_size):
                example = {k: v[i] for k, v in examples.items()}
                text = self._extract_text(example)
                texts.append(text)
        else:
            # Single example
            texts = [self._extract_text(examples)]

        tokenized = self.tokenizer(
            texts,
            padding='max_length',
            truncation=True,
            max_length=self.max_length,
            return_tensors=None
        )

        # Add labels (shifted input_ids for language modeling)
        tokenized['labels'] = tokenized['input_ids'].copy()

        return tokenized

    def load_and_preprocess(self):
        """Load and preprocess all datasets for this mother layer."""
        raise NotImplementedError("Subclasses must implement load_and_preprocess()")

    def _load_hf_dataset(self, dataset_name: str, config_name: Optional[str] = None, split: Optional[str] = None):
        """
        Load a HuggingFace dataset with error handling.

        Args:
            dataset_name: Name of the dataset on HuggingFace
            config_name: Optional config name
            split: Optional specific split. If None, tries 'train', 'validation', 'auxiliary_train', then first available
        """
        try:
            # Load dataset WITHOUT trust_remote_code (deprecated)
            if config_name:
                ds = load_dataset(dataset_name, config_name)
            else:
                ds = load_dataset(dataset_name)

            # If specific split requested, use it
            if split:
                return ds[split]

            # Otherwise try train, then validation, then auxiliary_train, then first available
            if 'train' in ds:
                return ds['train']
            elif 'validation' in ds:
                print(f"  Warning: No 'train' split for {dataset_name}, using 'validation'")
                return ds['validation']
            elif 'auxiliary_train' in ds:
                print(f"  Warning: No 'train' split for {dataset_name}, using 'auxiliary_train'")
                return ds['auxiliary_train']
            else:
                split_name = list(ds.keys())[0]
                print(f"  Warning: No 'train' split for {dataset_name}, using '{split_name}'")
                return ds[split_name]
        except Exception as e:
            print(f"  Error loading {dataset_name}: {e}")
            return None

    def _mix_datasets(self, datasets: List[Dataset], weights: List[float], num_proc: int = None) -> Dataset:
        """
        Mix multiple datasets according to weights.

        Tokenizes each dataset individually first to ensure schema compatibility.

        Args:
            datasets: List of HuggingFace datasets to mix
            weights: Mixing weights (must sum to 1.0)
            num_proc: Number of processes for parallel tokenization (None = auto)
        """
        assert len(datasets) == len(weights)
        assert abs(sum(weights) - 1.0) < 1e-6, f"Weights must sum to 1.0, got {sum(weights)}"

        # Auto-detect CPU count if not specified
        if num_proc is None:
            import multiprocessing as mp
            num_proc = max(1, mp.cpu_count() - 1)  # Leave 1 core free

        # Tokenize each dataset separately to ensure same schema
        tokenized_datasets = []
        for i, ds in enumerate(datasets):
            print(f"  Tokenizing dataset {i+1}/{len(datasets)} ({len(ds)} samples) with {num_proc} processes...")
            tokenized_ds = ds.map(
                self._tokenize_function,
                batched=True,
                remove_columns=ds.column_names,
                num_proc=num_proc,
                desc=f"Tokenizing {self.mother_key} dataset {i+1}"
            )
            tokenized_datasets.append(tokenized_ds)

        # Calculate target sample counts
        target_samples_per_dataset = [int(self.target_samples * w) for w in weights]

        # Sample from each tokenized dataset
        sampled_datasets = []
        for ds, n_samples in zip(tokenized_datasets, target_samples_per_dataset):
            if len(ds) >= n_samples:
                # Randomly sample
                indices = np.random.choice(len(ds), size=n_samples, replace=False)
                sampled_datasets.append(ds.select(indices))
            else:
                # Use entire dataset if smaller than target
                print(f"    Warning: Dataset has only {len(ds)} samples, using all (requested {n_samples})")
                sampled_datasets.append(ds)

        # Concatenate all sampled tokenized datasets
        mixed_dataset = concatenate_datasets(sampled_datasets)

        # Shuffle
        mixed_dataset = mixed_dataset.shuffle(seed=42)

        return mixed_dataset

    def save_to_cache(self):
        """
        Save preprocessed dataset to disk cache using Arrow format.

        Arrow format is memory-mapped, allowing instant zero-copy loading.
        Much faster than pickle for large datasets.
        """
        cache_path = self.cache_dir / 'dataset_arrow'
        print(f"  Saving to cache (Arrow format): {cache_path}")
        # HuggingFace datasets use Arrow format - memory-mapped, zero-copy
        self.dataset.save_to_disk(str(cache_path))

        # Get cache size
        import os
        cache_size_mb = sum(
            os.path.getsize(os.path.join(dirpath, filename))
            for dirpath, _, filenames in os.walk(cache_path)
            for filename in filenames
        ) / (1024 * 1024)
        print(f"  Cache size: {cache_size_mb:.2f} MB")

    def load_from_cache(self) -> bool:
        """
        Load preprocessed dataset from disk cache (Arrow format).

        Arrow format uses memory-mapping for instant zero-copy loading.
        """
        cache_path = self.cache_dir / 'dataset_arrow'
        if cache_path.exists() and self.use_cache:
            print(f"  Loading from cache (Arrow format): {cache_path}")
            from datasets import load_from_disk
            self.dataset = load_from_disk(str(cache_path))
            print(f"  Loaded {len(self.dataset)} cached samples")
            return True
        return False


class LogicDataset(BaseDomainDataset):
    """
    M₁ (Logic) Dataset Loader

    Datasets:
    - 50% Synthetic logic (tautologies, contradictions, contingencies)
    - 30% ProofWriter (HF: tasksource/proofwriter)
    - 15% FOLIO (HF: tasksource/folio)
    - 5% BoolQ (HF: google/boolq)
    """

    def __init__(self, **kwargs):
        super().__init__(mother_key='M1_logic', **kwargs)
        self.synthetic_generator = SyntheticLogicGenerator(seed=42)

    def _generate_synthetic_logic(self, num_samples: int = 10000) -> Dataset:
        """Generate synthetic logic dataset."""
        print(f"  Generating {num_samples} synthetic logic samples...")

        samples = self.synthetic_generator.generate_dataset(
            num_samples=num_samples,
            tautology_ratio=0.33,
            contradiction_ratio=0.33,
            contingent_ratio=0.34
        )

        # Convert to HuggingFace Dataset format
        texts = [s['text'] for s in samples]
        labels_text = [s['label'] for s in samples]

        return Dataset.from_dict({
            'text': texts,
            'label': labels_text
        })

    def load_and_preprocess(self):
        """Load and preprocess logic datasets."""
        if self.load_from_cache():
            print(f"✓ Loaded {len(self.dataset)} cached samples for {self.mother_key}")
            return

        print(f"Loading datasets for {self.mother_key}...")
        datasets = []

        # 1. Synthetic logic (50%)
        synthetic_ds = self._generate_synthetic_logic(num_samples=10000)
        datasets.append(synthetic_ds)
        print(f"  ✓ Synthetic logic: {len(synthetic_ds)} samples")

        # 2. ProofWriter (30%)
        proofwriter_ds = self._load_hf_dataset('tasksource/proofwriter')
        if proofwriter_ds:
            datasets.append(proofwriter_ds)
            print(f"  ✓ ProofWriter: {len(proofwriter_ds)} samples")

        # 3. FOLIO (15%)
        folio_ds = self._load_hf_dataset('tasksource/folio')
        if folio_ds:
            datasets.append(folio_ds)
            print(f"  ✓ FOLIO: {len(folio_ds)} samples")

        # 4. BoolQ (5%)
        boolq_ds = self._load_hf_dataset('google/boolq')
        if boolq_ds:
            datasets.append(boolq_ds)
            print(f"  ✓ BoolQ: {len(boolq_ds)} samples")

        # Mix according to weights (this also tokenizes)
        weights = self.config['weights'][:len(datasets)]
        weights = [w / sum(weights) for w in weights]  # Normalize

        print(f"  Mixing datasets with weights: {weights}")
        self.dataset = self._mix_datasets(datasets, weights)

        self.save_to_cache()
        print(f"✓ Loaded {len(self.dataset)} samples for {self.mother_key}")


class EpistemicDataset(BaseDomainDataset):
    """
    M₂ (Epistemic) Dataset Loader

    Datasets:
    - 40% FEVER (HF: fever/fever)
    - 30% SciFact (HF: allenai/scifact)
    - 15% MNLI (HF: nyu-mll/glue, config='mnli')
    - 10% SNLI (HF: stanfordnlp/snli)
    - 5% TruthfulQA (HF: truthfulqa/truthful_qa)
    """

    def __init__(self, **kwargs):
        super().__init__(mother_key='M2_epistemic', **kwargs)

    def load_and_preprocess(self):
        """Load and preprocess epistemic datasets."""
        if self.load_from_cache():
            print(f"✓ Loaded {len(self.dataset)} cached samples for {self.mother_key}")
            return

        print(f"Loading datasets for {self.mother_key}...")
        datasets = []

        # 1. FEVER (40%)
        fever_ds = self._load_hf_dataset('fever/fever', config_name='v1.0')
        if fever_ds:
            datasets.append(fever_ds)
            print(f"  ✓ FEVER: {len(fever_ds)} samples")

        # 2. SciFact (30%)
        scifact_ds = self._load_hf_dataset('allenai/scifact', config_name='claims')
        if scifact_ds:
            datasets.append(scifact_ds)
            print(f"  ✓ SciFact: {len(scifact_ds)} samples")

        # 3. MNLI (15%)
        mnli_ds = self._load_hf_dataset('nyu-mll/glue', config_name='mnli')
        if mnli_ds:
            datasets.append(mnli_ds)
            print(f"  ✓ MNLI: {len(mnli_ds)} samples")

        # 4. SNLI (10%)
        snli_ds = self._load_hf_dataset('stanfordnlp/snli')
        if snli_ds:
            datasets.append(snli_ds)
            print(f"  ✓ SNLI: {len(snli_ds)} samples")

        # 5. TruthfulQA (5%)
        truthfulqa_ds = self._load_hf_dataset('truthfulqa/truthful_qa', config_name='generation')
        if truthfulqa_ds:
            datasets.append(truthfulqa_ds)
            print(f"  ✓ TruthfulQA: {len(truthfulqa_ds)} samples")

        # Mix according to weights (this also tokenizes)
        weights = self.config['weights'][:len(datasets)]
        weights = [w / sum(weights) for w in weights]  # Normalize

        print(f"  Mixing datasets with weights: {weights}")
        self.dataset = self._mix_datasets(datasets, weights)

        self.save_to_cache()
        print(f"✓ Loaded {len(self.dataset)} samples for {self.mother_key}")


class TimeDataset(BaseDomainDataset):
    """
    M₃ (Time) Dataset Loader

    Datasets:
    - 60% DROP (HF: ucinlp/drop) - Discrete reasoning with temporal elements
    - 40% SQuAD (HF: SQuAD, config: plain_text) - Reading comprehension with sequence/event ordering
    """

    def __init__(self, **kwargs):
        super().__init__(mother_key='M3_time', **kwargs)

    def load_and_preprocess(self):
        """Load and preprocess temporal datasets."""
        if self.load_from_cache():
            print(f"✓ Loaded {len(self.dataset)} cached samples for {self.mother_key}")
            return

        print(f"Loading datasets for {self.mother_key}...")
        datasets = []

        # 1. DROP (60%) - has temporal reasoning components
        drop_ds = self._load_hf_dataset('ucinlp/drop')
        if drop_ds:
            datasets.append(drop_ds)
            print(f"  ✓ DROP: {len(drop_ds)} samples")

        # 2. SQuAD (40%) - sequence and event understanding
        squad_ds = self._load_hf_dataset('SQuAD', config_name='plain_text')
        if squad_ds:
            datasets.append(squad_ds)
            print(f"  ✓ SQuAD: {len(squad_ds)} samples")

        # Mix according to weights
        weights = self.config['weights'][:len(datasets)]
        weights = [w / sum(weights) for w in weights]  # Normalize

        print(f"  Mixing datasets with weights: {weights}")
        mixed_dataset = self._mix_datasets(datasets, weights)

        # Tokenize
        print(f"  Tokenizing {len(mixed_dataset)} samples...")
        self.dataset = mixed_dataset.map(
            self._tokenize_function,
            batched=True,
            remove_columns=mixed_dataset.column_names
        )

        self.save_to_cache()
        print(f"✓ Loaded {len(self.dataset)} samples for {self.mother_key}")


class CausalDataset(BaseDomainDataset):
    """
    M₄ (Causal) Dataset Loader

    Datasets:
    - 30% COPA (HF: super_glue, config='copa')
    - 20% e-CARE (HF: 12ml/e-CARE)
    - 20% CLadder (HF: causal-nlp/CLadder)
    - 30% Causal3D (HF: LLDDSS/Causal3D_Dataset)
    """

    def __init__(self, **kwargs):
        super().__init__(mother_key='M4_causal', **kwargs)

    def load_and_preprocess(self):
        """Load and preprocess causal datasets."""
        if self.load_from_cache():
            print(f"✓ Loaded {len(self.dataset)} cached samples for {self.mother_key}")
            return

        print(f"Loading datasets for {self.mother_key}...")
        datasets = []

        # 1. COPA (30%)
        copa_ds = self._load_hf_dataset('super_glue', config_name='copa')
        if copa_ds:
            datasets.append(copa_ds)
            print(f"  ✓ COPA: {len(copa_ds)} samples")

        # 2. e-CARE (20%)
        ecare_ds = self._load_hf_dataset('12ml/e-CARE')
        if ecare_ds:
            datasets.append(ecare_ds)
            print(f"  ✓ e-CARE: {len(ecare_ds)} samples")

        # 3. CLadder (20%) - use specific split 'full_v1.5_default'
        cladder_ds = self._load_hf_dataset('causal-nlp/CLadder', split='full_v1.5_default')
        if cladder_ds:
            datasets.append(cladder_ds)
            print(f"  ✓ CLadder: {len(cladder_ds)} samples")

        # 4. Causal3D (30%)
        causal3d_ds = self._load_hf_dataset('LLDDSS/Causal3D_Dataset')
        if causal3d_ds:
            datasets.append(causal3d_ds)
            print(f"  ✓ Causal3D: {len(causal3d_ds)} samples")

        # Mix according to weights (this also tokenizes)
        weights = self.config['weights'][:len(datasets)]
        weights = [w / sum(weights) for w in weights]  # Normalize

        print(f"  Mixing datasets with weights: {weights}")
        self.dataset = self._mix_datasets(datasets, weights)

        self.save_to_cache()
        print(f"✓ Loaded {len(self.dataset)} samples for {self.mother_key}")


class DomainDataset(BaseDomainDataset):
    """
    M₅ (Domain) Dataset Loader

    Datasets:
    - 25% ScienceQA (HF: derek-thomas/ScienceQA)
    - 20% BookSum (HF: kmfoda/booksum)
    - 20% ArXiv (HF: arxiv-community/arxiv_dataset, use abstracts)
    - 20% MMLU (HF: cais/mmlu)
    - 15% CrossNER (HF: DFKI-SLT/cross_ner)
    """

    def __init__(self, **kwargs):
        super().__init__(mother_key='M5_domain', **kwargs)

    def load_and_preprocess(self):
        """Load and preprocess domain-specific datasets."""
        if self.load_from_cache():
            print(f"✓ Loaded {len(self.dataset)} cached samples for {self.mother_key}")
            return

        print(f"Loading datasets for {self.mother_key}...")
        datasets = []

        # 1. ScienceQA (25%)
        scienceqa_ds = self._load_hf_dataset('derek-thomas/ScienceQA')
        if scienceqa_ds:
            datasets.append(scienceqa_ds)
            print(f"  ✓ ScienceQA: {len(scienceqa_ds)} samples")

        # 2. BookSum (20%)
        booksum_ds = self._load_hf_dataset('kmfoda/booksum')
        if booksum_ds:
            datasets.append(booksum_ds)
            print(f"  ✓ BookSum: {len(booksum_ds)} samples")

        # 3. ArXiv (20%) - Use abstracts only to keep manageable
        try:
            arxiv_ds = self._load_hf_dataset('arxiv-community/arxiv_dataset')
            if arxiv_ds:
                # Sample subset (full dataset is 1.7M papers)
                arxiv_subset = arxiv_ds.shuffle(seed=42).select(range(min(10000, len(arxiv_ds))))
                datasets.append(arxiv_subset)
                print(f"  ✓ ArXiv: {len(arxiv_subset)} samples (sampled)")
        except Exception as e:
            print(f"  Warning: Could not load ArXiv dataset: {e}")

        # 4. MMLU (20%)
        mmlu_ds = self._load_hf_dataset('cais/mmlu', config_name='all')
        if mmlu_ds:
            datasets.append(mmlu_ds)
            print(f"  ✓ MMLU: {len(mmlu_ds)} samples")

        # 5. CrossNER (15%)
        crossner_ds = self._load_hf_dataset('DFKI-SLT/cross_ner', config_name='conll2003')
        if crossner_ds:
            datasets.append(crossner_ds)
            print(f"  ✓ CrossNER: {len(crossner_ds)} samples")

        # Mix according to weights (this also tokenizes)
        weights = self.config['weights'][:len(datasets)]
        weights = [w / sum(weights) for w in weights]  # Normalize

        print(f"  Mixing datasets with weights: {weights}")
        self.dataset = self._mix_datasets(datasets, weights)

        self.save_to_cache()
        print(f"✓ Loaded {len(self.dataset)} samples for {self.mother_key}")


class EthicsDataset(BaseDomainDataset):
    """
    M₆ (Ethics) Dataset Loader

    Datasets:
    - 50% Anthropic HH-RLHF (HF: Anthropic/hh-rlhf) - Helpful/Harmless human feedback
    - 25% PKU-SafeRLHF (HF: PKU-Alignment/PKU-SafeRLHF) - Safety-focused RLHF
    - 15% OpenAssistant (HF: OpenAssistant/oasst1) - Conversational value alignment
    - 10% PRISM (HF: HannahRoseKirk/prism-alignment, config: survey) - Alignment perspectives
    """

    def __init__(self, **kwargs):
        super().__init__(mother_key='M6_ethics', **kwargs)

    def load_and_preprocess(self):
        """Load and preprocess ethics datasets."""
        if self.load_from_cache():
            print(f"✓ Loaded {len(self.dataset)} cached samples for {self.mother_key}")
            return

        print(f"Loading datasets for {self.mother_key}...")
        datasets = []

        # 1. Anthropic HH-RLHF (50%)
        hh_rlhf_ds = self._load_hf_dataset('Anthropic/hh-rlhf')
        if hh_rlhf_ds:
            datasets.append(hh_rlhf_ds)
            print(f"  ✓ Anthropic HH-RLHF: {len(hh_rlhf_ds)} samples")

        # 2. PKU-SafeRLHF (25%)
        pku_safe_ds = self._load_hf_dataset('PKU-Alignment/PKU-SafeRLHF')
        if pku_safe_ds:
            datasets.append(pku_safe_ds)
            print(f"  ✓ PKU-SafeRLHF: {len(pku_safe_ds)} samples")

        # 3. OpenAssistant (15%)
        oasst_ds = self._load_hf_dataset('OpenAssistant/oasst1')
        if oasst_ds:
            datasets.append(oasst_ds)
            print(f"  ✓ OpenAssistant: {len(oasst_ds)} samples")

        # 4. PRISM (10%)
        prism_ds = self._load_hf_dataset('HannahRoseKirk/prism-alignment', config_name='survey')
        if prism_ds:
            datasets.append(prism_ds)
            print(f"  ✓ PRISM: {len(prism_ds)} samples")

        # Mix according to weights (this also tokenizes)
        weights = self.config['weights'][:len(datasets)]
        weights = [w / sum(weights) for w in weights]  # Normalize

        print(f"  Mixing datasets with weights: {weights}")
        self.dataset = self._mix_datasets(datasets, weights)

        self.save_to_cache()
        print(f"✓ Loaded {len(self.dataset)} samples for {self.mother_key}")


# Factory function for convenience
def load_domain_dataset(mother_key: str, **kwargs) -> BaseDomainDataset:
    """
    Factory function to load the appropriate domain dataset.

    Args:
        mother_key: One of 'M1_logic', 'M2_epistemic', 'M3_time',
                    'M4_causal', 'M5_domain', 'M6_ethics'
        **kwargs: Additional arguments passed to dataset constructor

    Returns:
        Loaded and preprocessed domain dataset
    """
    dataset_classes = {
        'M1_logic': LogicDataset,
        'M2_epistemic': EpistemicDataset,
        'M3_time': TimeDataset,
        'M4_causal': CausalDataset,
        'M5_domain': DomainDataset,
        'M6_ethics': EthicsDataset,
    }

    if mother_key not in dataset_classes:
        raise ValueError(f"Unknown mother_key: {mother_key}. "
                        f"Available: {list(dataset_classes.keys())}")

    dataset_class = dataset_classes[mother_key]
    dataset = dataset_class(**kwargs)
    dataset.load_and_preprocess()

    return dataset


if __name__ == "__main__":
    print("=" * 70)
    print("DOMAIN DATASET LOADER TEST")
    print("=" * 70)
    print()

    # Test loading each domain dataset (with small cache for quick testing)
    mother_keys = ['M1_logic', 'M2_epistemic', 'M3_time', 'M4_causal', 'M5_domain', 'M6_ethics']

    for mother_key in mother_keys:
        print(f"\n{'=' * 70}")
        print(f"Testing {mother_key}")
        print('-' * 70)

        try:
            dataset = load_domain_dataset(mother_key, use_cache=True)
            print(f"✓ Successfully loaded {len(dataset.dataset)} samples")

            # Show a sample
            if len(dataset.dataset) > 0:
                sample = dataset.dataset[0]
                print(f"\nSample (first few tokens):")
                print(f"  input_ids: {sample['input_ids'][:20]}...")
                print(f"  attention_mask: {sample['attention_mask'][:20]}...")
        except Exception as e:
            print(f"✗ Error loading {mother_key}: {e}")
            import traceback
            traceback.print_exc()

    print()
    print("=" * 70)
    print("TEST COMPLETE")
    print("=" * 70)
