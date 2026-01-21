"""
Test preprocessing with completely standalone functions (no self).
"""

from datasets import Dataset
from transformers import GPT2Tokenizer
from functools import partial

# Global tokenizer
tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
tokenizer.pad_token = tokenizer.eos_token

def extract_text(example):
    """Extract text field."""
    for field in ['text', 'sentence', 'content']:
        if field in example and example[field]:
            return example[field]
    return ""

def tokenize_batch(examples, extract_fn):
    """Standalone tokenization function."""
    # Extract texts
    if isinstance(examples, dict) and len(examples) > 0:
        first_key = list(examples.keys())[0]
        if isinstance(examples[first_key], (list, tuple)):
            batch_size = len(examples[first_key])
            texts = [extract_fn({k: v[i] for k, v in examples.items()})
                    for i in range(batch_size)]
        else:
            texts = [extract_fn(examples)]
    else:
        texts = [extract_fn(examples)]

    # Ensure no empty strings
    texts = [t if (t and len(t) > 0) else " " for t in texts]

    # Tokenize
    return tokenizer(texts, max_length=128, padding='max_length', truncation=True)

def add_labels(examples):
    """Add labels."""
    examples['labels'] = examples['input_ids']
    return examples

# Test with synthetic-like data
data = {
    'text': ['p AND q', 'p OR q', 'NOT p', 'p IMPLIES q', '(p AND q) OR r'],
    'label': ['tautology', 'contingent', 'contingent', 'tautology', 'contingent']
}

print(f"Creating dataset with {len(data['text'])} samples...")
ds = Dataset.from_dict(data)

print("Step 1: Tokenizing...")
tokenize_fn = partial(tokenize_batch, extract_fn=extract_text)
ds_tok = ds.map(tokenize_fn, batched=True, remove_columns=ds.column_names)
print(f"  ✓ Tokenized {len(ds_tok)} samples")

print("Step 2: Adding labels...")
ds_final = ds_tok.map(add_labels, batched=True)
print(f"  ✓ Final {len(ds_final)} samples")
print(f"  Features: {list(ds_final.features.keys())}")
print(f"  First input_ids shape: {len(ds_final[0]['input_ids'])}")
print(f"  First labels shape: {len(ds_final[0]['labels'])}")

print("\n✓✓✓ SUCCESS! Standalone preprocessing works!")
