"""Test very simple tokenization."""

from transformers import GPT2Tokenizer

tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
tokenizer.pad_token = tokenizer.eos_token

texts = ["Test text one", "Test text two"]

print("Test with minimal parameters:")
try:
    result = tokenizer(texts, max_length=128, padding='max_length', truncation=True)
    print(f"✓ Success: {len(result['input_ids'])} sequences")
except Exception as e:
    print(f"✗ Error: {e}")

print("\nTest with explicit parameters:")
try:
    result = tokenizer(
        texts,
        max_length=128,
        padding='max_length',
        truncation=True,
        return_attention_mask=True,
        return_token_type_ids=False,
        add_special_tokens=True
    )
    print(f"✓ Success: {len(result['input_ids'])} sequences")
    print(f"  Keys: {list(result.keys())}")
except Exception as e:
    print(f"✗ Error: {e}")

print("\nTest in a lambda (simulating map):")
def tokenize_fn(examples):
    if isinstance(examples, dict):
        texts = examples.get('text', [])
    else:
        texts = [examples]

    return tokenizer(
        texts,
        max_length=128,
        padding='max_length',
        truncation=True
    )

try:
    batch = {'text': ["Test one", "Test two"]}
    result = tokenize_fn(batch)
    print(f"✓ Success: {len(result['input_ids'])} sequences")
except Exception as e:
    print(f"✗ Error: {e}")
