"""Test tokenization to debug the issue."""

from transformers import GPT2Tokenizer

tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
tokenizer.pad_token = tokenizer.eos_token

# Test different ways of tokenizing
texts = ["This is a test.", "Another test sentence."]

print("Test 1: Basic tokenization")
try:
    result = tokenizer(
        texts,
        padding='max_length',
        truncation=True,
        max_length=128,
        return_tensors=None
    )
    print(f"  Keys: {result.keys()}")
    print(f"  input_ids type: {type(result['input_ids'])}")
    print(f"  input_ids length: {len(result['input_ids'])}")
    print(f"  First input_ids: {result['input_ids'][0][:10]}")

    # Try copy
    labels = [ids[:] for ids in result['input_ids']]
    print(f"  Labels created successfully: {len(labels)} sequences")
except Exception as e:
    print(f"  Error: {e}")

print("\nTest 2: Single text")
try:
    result = tokenizer(
        "Single text",
        padding='max_length',
        truncation=True,
        max_length=128,
        return_tensors=None
    )
    print(f"  Keys: {result.keys()}")
    print(f"  input_ids type: {type(result['input_ids'])}")
except Exception as e:
    print(f"  Error: {e}")
