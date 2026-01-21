"""Test tokenization within datasets.map() to reproduce the error."""

from datasets import Dataset
from transformers import GPT2Tokenizer

# Create tokenizer
tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
tokenizer.pad_token = tokenizer.eos_token

# Create a simple dataset
data = {
    'text': ["This is test one", "This is test two", "This is test three"],
    'label': ['a', 'b', 'c']
}
ds = Dataset.from_dict(data)

print(f"Created dataset with {len(ds)} samples")
print(f"Dataset features: {ds.features}")

# Define tokenization function
def tokenize_function(examples):
    """Tokenize examples."""
    # Extract texts
    texts = examples['text']

    # Tokenize
    result = tokenizer(
        texts,
        padding='max_length',
        truncation=True,
        max_length=128
    )

    # Add labels
    result['labels'] = [ids[:] for ids in result['input_ids']]
    return result

print("\nTest 1: map with batched=False")
try:
    tokenized = ds.map(tokenize_function, batched=False, remove_columns=ds.column_names)
    print(f"✓ Success: {len(tokenized)} samples")
    print(f"  Features: {tokenized.features}")
except Exception as e:
    print(f"✗ Error: {e}")

print("\nTest 2: map with batched=True")
try:
    tokenized = ds.map(tokenize_function, batched=True, remove_columns=ds.column_names)
    print(f"✓ Success: {len(tokenized)} samples")
    print(f"  Features: {tokenized.features}")
except Exception as e:
    print(f"✗ Error: {type(e).__name__}: {e}")
    import traceback
    traceback.print_exc()
