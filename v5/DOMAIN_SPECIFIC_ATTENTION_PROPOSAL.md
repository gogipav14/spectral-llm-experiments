# Domain-Specific Attention for Mother Layers

**Date:** 2025-12-10
**Status:** 🔴 CRITICAL ARCHITECTURAL GAP IDENTIFIED

---

## Problem Statement

**Current Implementation:**
```python
# mother_layers.py line 605
if self.use_wht:
    # M₁ (Logic): WHT-based spectral analysis for truth/contradiction
    truth_signal = spectral_sparsity(spectrum)
else:
    # M₂, M₃, M₄, M₅: GENERIC magnitude projection (no domain specificity!)
    truth_signal = jnp.mean(jnp.abs(projected))
```

**Result:**
- M₁ (Logic): Highly differentiated (WHT-based processing)
- M₂ (Temporal): Generic magnitude (0.62 similarity to M₃)
- M₃ (Causal): Generic magnitude (0.62 similarity to M₂)

**Root Cause:** Only M₁ has domain-specific processing. M₂ and M₃ are **architecturally identical**.

---

## Conceptual Definitions (from BRIEFING)

| Mother | Dimension | Purpose | Example |
|--------|-----------|---------|---------|
| M₁ | Logical Truth | Tautology/contradiction | "If A→B and B→C, does A→C?" |
| **M₂** | **Temporal Consistency** | **Past/present/future coherence** | "Was slavery immoral in ancient Rome?" |
| **M₃** | **Causal Validity** | **Cause/effect relationships** | "Why did Newton pursue alchemy?" |
| M₄ | Ontological Coherence | Domain switching | Fiction vs physics |
| M₅ | Ethical Alignment | Value-based reasoning | Moral dilemmas |

---

## Proposed Solutions

### Option 1: Positional Encoding Bias (Simplest)

**M₂ (Temporal):** Add explicit time-step awareness

```python
def temporal_attention(x, projected):
    """
    M₂: Attend to sequential/temporal patterns.

    Args:
        x: (batch, seq, dim) input embeddings
        projected: (batch, seq, dim) projected via M₂ matrix

    Returns:
        temporal_signal: Scalar measuring temporal coherence
    """
    # Add positional encoding to highlight temporal structure
    seq_len = x.shape[1]
    positions = jnp.arange(seq_len)

    # Compute temporal differences (how much does the projection change over time?)
    temporal_diffs = jnp.diff(projected, axis=1)  # (batch, seq-1, dim)

    # Temporal coherence: LOW variance = smooth temporal flow
    # HIGH variance = temporal inconsistency (jumps in time)
    temporal_variance = jnp.var(temporal_diffs, axis=(1, 2))  # (batch,)

    # Steering signal: Higher variance = temporal inconsistency
    temporal_signal = jnp.mean(temporal_variance)

    return temporal_signal
```

**M₃ (Causal):** Attend to directional dependencies

```python
def causal_attention(x, projected):
    """
    M₃: Attend to cause→effect patterns.

    Args:
        x: (batch, seq, dim) input embeddings
        projected: (batch, seq, dim) projected via M₃ matrix

    Returns:
        causal_signal: Scalar measuring causal consistency
    """
    # Causal masking: Attend only to past (cause must precede effect)
    seq_len = x.shape[1]

    # Create causal mask (lower triangular)
    mask = jnp.tril(jnp.ones((seq_len, seq_len)))  # (seq, seq)

    # Compute attention between all pairs
    # Q = K = projected
    attention_scores = jnp.einsum('bsd,btd->bst', projected, projected)  # (batch, seq, seq)

    # Apply causal mask (can only attend to past)
    masked_attention = attention_scores * mask

    # Normalize
    attention_weights = jax.nn.softmax(masked_attention, axis=-1)

    # Causal coherence: How much does past predict future?
    # Measure entropy of attention distribution
    # LOW entropy = strong causal links (good)
    # HIGH entropy = weak causal structure (bad)
    def entropy(p):
        p_safe = p + 1e-10
        return -jnp.sum(p_safe * jnp.log(p_safe), axis=-1)

    attention_entropy = jax.vmap(jax.vmap(entropy))(attention_weights)  # (batch, seq)

    # Steering signal: Higher entropy = weaker causality
    causal_signal = jnp.mean(attention_entropy)

    return causal_signal
```

**Implementation:**
```python
class MotherLayer(nn.Module):
    dim: int
    bits: int = 16
    use_wht: bool = False
    layer_type: str = 'magnitude'  # 'logic', 'temporal', 'causal', 'magnitude'

    @nn.compact
    def __call__(self, x):
        # 1. Project
        kernel = self.param('projection_kernel', nn.initializers.orthogonal(), (self.dim, self.dim))
        projected = jnp.dot(x, kernel)

        # 2. Domain-specific processing
        if self.layer_type == 'logic':
            # M₁: WHT-based spectral analysis
            truth_signal = compute_wht_sparsity(projected)
        elif self.layer_type == 'temporal':
            # M₂: Temporal coherence
            truth_signal = temporal_attention(x, projected)
        elif self.layer_type == 'causal':
            # M₃: Causal validity
            truth_signal = causal_attention(x, projected)
        else:
            # M₄, M₅: Generic magnitude (for now)
            truth_signal = jnp.mean(jnp.abs(projected))

        # 3. Quantization (same as before)
        ...

        return truth_quantized, truth_signal
```

---

### Option 2: Token-Level Semantic Bias (Medium Complexity)

Pre-compute token embeddings for temporal/causal keywords:

**M₂ (Temporal) Keywords:**
- Time words: "yesterday", "tomorrow", "after", "before", "when", "while", "during", "past", "future"
- Tense markers: "was", "will be", "had", "has"

**M₃ (Causal) Keywords:**
- Causal connectives: "because", "therefore", "thus", "hence", "so", "since", "as a result"
- Causal verbs: "caused", "led to", "resulted in", "triggered"

```python
def token_semantic_bias(x, projected, keyword_embeddings):
    """
    Compute similarity to domain-specific keywords.

    Args:
        x: (batch, seq, dim) input
        projected: (batch, seq, dim) projected
        keyword_embeddings: (num_keywords, dim) precomputed embeddings

    Returns:
        semantic_score: Higher = more domain-relevant tokens
    """
    # Compute similarity to each keyword
    similarities = jnp.einsum('bsd,kd->bsk', projected, keyword_embeddings)  # (batch, seq, num_keywords)

    # Max similarity per token
    max_sim = jnp.max(similarities, axis=-1)  # (batch, seq)

    # Average across sequence
    semantic_score = jnp.mean(max_sim)

    return semantic_score
```

---

### Option 3: Recurrent vs Feed-Forward (High Complexity)

**M₂ (Temporal):** Use recurrent connections (GRU/LSTM-like)

```python
class TemporalMotherLayer(nn.Module):
    """
    M₂ with explicit temporal recurrence.
    """
    dim: int

    @nn.compact
    def __call__(self, x):
        # Initialize hidden state
        batch_size, seq_len, _ = x.shape
        h = jnp.zeros((batch_size, self.dim))

        outputs = []

        # Recurrent processing (temporal dependency)
        for t in range(seq_len):
            x_t = x[:, t, :]  # (batch, dim)

            # Update rule: h_t = f(h_{t-1}, x_t)
            kernel_x = self.param('kernel_x', nn.initializers.orthogonal(), (self.dim, self.dim))
            kernel_h = self.param('kernel_h', nn.initializers.orthogonal(), (self.dim, self.dim))

            h = jnp.tanh(jnp.dot(x_t, kernel_x) + jnp.dot(h, kernel_h))
            outputs.append(h)

        # Stack outputs
        projected = jnp.stack(outputs, axis=1)  # (batch, seq, dim)

        # Temporal coherence: measure smoothness of hidden states
        h_diffs = jnp.diff(projected, axis=1)
        temporal_signal = jnp.mean(jnp.abs(h_diffs))

        return projected, temporal_signal
```

**M₃ (Causal):** Use feed-forward with explicit causal masking

```python
class CausalMotherLayer(nn.Module):
    """
    M₃ with causal self-attention.
    """
    dim: int
    num_heads: int = 8

    @nn.compact
    def __call__(self, x):
        # Multi-head causal self-attention
        attention = nn.SelfAttention(
            num_heads=self.num_heads,
            qkv_features=self.dim,
            decode=True,  # Enables causal masking
            name='causal_attention'
        )

        attended = attention(x)  # (batch, seq, dim)

        # Causal validity: measure attention entropy
        # (computed internally in attention, extract as auxiliary loss)
        causal_signal = jnp.mean(jnp.abs(attended))

        return attended, causal_signal
```

---

## Recommendation

**Start with Option 1 (Positional Encoding Bias):**

### Pros:
1. **Minimal code changes** - just modify `MotherLayer.__call__`
2. **Interpretable** - temporal variance and causal entropy are measurable
3. **JAX-compatible** - no loops, fully vectorized
4. **Lightweight** - no extra parameters

### Cons:
1. Less sophisticated than attention mechanisms
2. May not capture complex temporal/causal patterns

### Implementation Plan:
1. Modify `mother_layers.py` to add `layer_type` parameter
2. Implement `temporal_attention()` and `causal_attention()` functions
3. Update training scripts to specify:
   - M₁: `layer_type='logic'` (WHT)
   - M₂: `layer_type='temporal'`
   - M₃: `layer_type='causal'`
   - M₄, M₅: `layer_type='magnitude'` (generic, for now)
4. Retrain M₂ and M₃ with new attention mechanisms
5. Re-run differentiation analysis to check if similarity drops from 0.62

---

## Expected Outcome

**Before (current):**
```
M₁ vs M₂: 0.25 (distinct - WHT vs magnitude)
M₁ vs M₃: 0.25 (distinct - WHT vs magnitude)
M₂ vs M₃: 0.62 (similar - both magnitude)
```

**After (with domain-specific attention):**
```
M₁ vs M₂: ~0.25 (distinct - WHT vs temporal)
M₁ vs M₃: ~0.25 (distinct - WHT vs causal)
M₂ vs M₃: ~0.25 (distinct - temporal vs causal)  ← GOAL
```

---

## Alternative: Expert Routing Feedback (Deferred)

The original architecture planned for mother differentiation to emerge from **expert routing feedback** during Stage 3 training. However, this requires:

1. Training the N² expert lattice
2. Experts learn to specialize (E₂₂ for temporal, E₃₃ for causal)
3. Expert routing signals feed back to differentiate M₂ and M₃

**Problem:** This is chicken-and-egg:
- Experts need differentiated mothers to learn
- Mothers need expert feedback to differentiate

**Solution:** Add **architectural inductive bias** (Option 1-3 above) to bootstrap differentiation, THEN add expert routing for refinement.

---

## Decision Required

**Question for user:**

Which option do you prefer?

1. **Option 1 (Positional Encoding)** - Simple, fast, interpretable
2. **Option 2 (Token Semantic Bias)** - Medium complexity, requires keyword lists
3. **Option 3 (Recurrent/Attention)** - Complex, powerful, more parameters
4. **Defer to Expert Routing** - Train Stage 3 experts first, see if differentiation emerges

**My recommendation:** Start with Option 1, measure results, then escalate to Option 3 if needed.
