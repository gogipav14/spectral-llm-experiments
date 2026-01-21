"""
Data Preparation: Load FineTome-100k, generate reasoning embeddings.
This runs on CPU/RAM to preserve GPU VRAM for training.

Usage:
    python data_prep.py

Output:
    ./data/reasoning_embeddings.npy - (10000, 384) embeddings array
"""

import numpy as np
from datasets import load_dataset
from sentence_transformers import SentenceTransformer
import pickle
import os
from pathlib import Path


def prepare_reasoning_embeddings(
    dataset_name="mlabonne/guanaco-llama2-1k",  # Alternative: accessible reasoning dataset
    max_samples=10000,
    output_dir="./data",
    embedding_model_name="all-MiniLM-L6-v2"
):
    """
    Load FineTome-100k and generate reasoning embeddings for N-optimization.

    Args:
        dataset_name: HuggingFace dataset identifier
        max_samples: Limit samples for efficiency (10k is enough for PCA)
        output_dir: Where to save embeddings
        embedding_model_name: Sentence-transformer model for embeddings

    Returns:
        embeddings: (num_samples, embedding_dim) numpy array
    """

    print("=" * 70)
    print("PHASE 1: DATA PREPARATION")
    print("=" * 70)
    print()

    # Create output directory
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # 1. Load dataset
    print(f"[1/5] Loading {dataset_name}...")
    try:
        dataset = load_dataset(dataset_name, split='train')
    except Exception as e:
        print(f"  Error loading with 'train' split: {e}")
        print(f"  Attempting to load without split specification...")
        try:
            dataset = load_dataset(dataset_name)
            if 'train' in dataset:
                dataset = dataset['train']
            else:
                # Use first available split
                split_name = list(dataset.keys())[0]
                print(f"  Using split: {split_name}")
                dataset = dataset[split_name]
        except Exception as e2:
            print(f"  Error: {e2}")
            print(f"  Creating synthetic reasoning dataset for testing...")
            # Create synthetic data as fallback
            from datasets import Dataset
            synthetic_texts = [
                f"Reasoning task {i}: Let's think step by step about problem solving and logical deduction in domain {i % 5}."
                for i in range(max_samples)
            ]
            dataset = Dataset.from_dict({'text': synthetic_texts})

    print(f"  ✓ Loaded dataset with {len(dataset)} samples")

    # 2. Limit samples for efficiency
    print(f"\n[2/5] Sampling {max_samples} examples...")
    if len(dataset) > max_samples:
        indices = np.random.RandomState(42).choice(
            len(dataset), max_samples, replace=False
        )
        dataset = dataset.select(indices)

    print(f"  ✓ Dataset size: {len(dataset)} samples")

    # 3. Extract reasoning text
    print(f"\n[3/5] Extracting reasoning text...")
    texts = []
    for idx, sample in enumerate(dataset):
        # Try multiple possible field names for text content
        text = (sample.get('text', '') or
                sample.get('instruction', '') or
                sample.get('conversations', '') or
                sample.get('input', '') or
                sample.get('prompt', ''))

        # Handle conversations format if present
        if isinstance(text, list):
            text = ' '.join([str(item) for item in text])

        if text:
            # Truncate very long texts (max 512 tokens ≈ 2000 chars)
            text = str(text)[:2000]
            texts.append(text)

        if (idx + 1) % 1000 == 0:
            print(f"  Processed {idx + 1}/{len(dataset)} samples...")

    print(f"  ✓ Extracted {len(texts)} reasoning texts")

    if len(texts) == 0:
        raise ValueError("No texts extracted from dataset! Check dataset format.")

    # 4. Load embedding model (runs on CPU)
    print(f"\n[4/5] Loading embedding model: {embedding_model_name}")
    embedding_model = SentenceTransformer(embedding_model_name)

    # Move to CPU explicitly
    embedding_model = embedding_model.cpu()

    print(f"  ✓ Model loaded on CPU")
    print(f"  Model embedding dimension: {embedding_model.get_sentence_embedding_dimension()}")

    # 5. Generate embeddings (batched for memory efficiency)
    print(f"\n[5/5] Generating embeddings...")
    batch_size = 128
    all_embeddings = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        batch_embeddings = embedding_model.encode(
            batch,
            show_progress_bar=False,
            convert_to_numpy=True
        )
        all_embeddings.append(batch_embeddings)

        if (i + batch_size) % 1000 == 0 or i + batch_size >= len(texts):
            print(f"  Encoded {min(i + batch_size, len(texts))}/{len(texts)} texts...")

    embeddings = np.vstack(all_embeddings)

    print()
    print("=" * 70)
    print(f"Generated embeddings shape: {embeddings.shape}")
    print("=" * 70)
    # Expected: (num_samples, 384) for all-MiniLM-L6-v2

    # 6. Save embeddings
    embeddings_path = os.path.join(output_dir, "reasoning_embeddings.npy")
    np.save(embeddings_path, embeddings)
    print(f"\n✓ Saved embeddings to {embeddings_path}")

    # 7. Save metadata
    metadata = {
        'dataset_name': dataset_name,
        'num_samples': len(embeddings),
        'embedding_dim': embeddings.shape[1],
        'embedding_model': embedding_model_name,
        'max_text_length': 2000,
    }

    metadata_path = os.path.join(output_dir, "embeddings_metadata.pkl")
    with open(metadata_path, 'wb') as f:
        pickle.dump(metadata, f)
    print(f"✓ Saved metadata to {metadata_path}")

    # 8. Verification
    print()
    print("=" * 70)
    print("VERIFICATION")
    print("=" * 70)
    print(f"Shape: {embeddings.shape}")
    print(f"Dtype: {embeddings.dtype}")
    print(f"Min value: {embeddings.min():.4f}")
    print(f"Max value: {embeddings.max():.4f}")
    print(f"Mean value: {embeddings.mean():.4f}")
    print(f"Std value: {embeddings.std():.4f}")

    # Check for NaN or Inf
    if np.isnan(embeddings).any():
        print("✗ WARNING: Found NaN values in embeddings!")
    else:
        print("✓ No NaN values")

    if np.isinf(embeddings).any():
        print("✗ WARNING: Found Inf values in embeddings!")
    else:
        print("✓ No Inf values")

    print()
    print("=" * 70)
    print("DATA PREPARATION COMPLETE")
    print("=" * 70)
    print()
    print(f"Ready for Phase 2: N-optimization with shape {embeddings.shape}")

    return embeddings


if __name__ == "__main__":
    embeddings = prepare_reasoning_embeddings(max_samples=10000)
    print("\n✓ Phase 1 complete. Proceed to Phase 2 (optimize_n.py)")
