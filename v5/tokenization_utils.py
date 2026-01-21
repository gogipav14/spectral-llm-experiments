"""
Standalone tokenization utilities to avoid pickling issues.
"""

from transformers import GPT2Tokenizer

# Global tokenizer instance
_tokenizer = None

def get_tokenizer(max_length=128):
    """Get or create tokenizer."""
    global _tokenizer
    if _tokenizer is None:
        _tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
        _tokenizer.pad_token = _tokenizer.eos_token
    return _tokenizer


def tokenize_batch(examples, extract_fn, max_length=128):
    """Tokenize a batch of examples."""
    tokenizer = get_tokenizer(max_length)

    # Extract texts from examples
    if isinstance(examples, dict) and len(examples) > 0:
        first_key = list(examples.keys())[0]
        if isinstance(examples[first_key], (list, tuple)):
            # Batched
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

    # Tokenize
    encoded = tokenizer(
        texts,
        padding='max_length',
        truncation=True,
        max_length=max_length
    )

    # Return as dict
    return {
        'input_ids': encoded['input_ids'],
        'attention_mask': encoded['attention_mask'],
        'labels': [ids[:] for ids in encoded['input_ids']]
    }
