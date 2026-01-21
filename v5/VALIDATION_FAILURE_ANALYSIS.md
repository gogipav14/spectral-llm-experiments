# WHT Truth Hypothesis: Comprehensive Failure Analysis
**Date**: 2025-12-12
**Status**: **CORE HYPOTHESIS REJECTED**

---

## Executive Summary

**CRITICAL FINDING**: The Walsh-Hadamard Transform (WHT) does **NOT** detect truth geometry in pre-trained semantic embeddings (SentenceTransformer: `all-MiniLM-L6-v2`).

**Validation Results**:
- **Hypothesis V2 (Formal Logic)**: **FAILED** (-0.14% difference)
- **Hypothesis V3 (Natural Language)**: **FAILED** (-0.16% difference)

**Conclusion**: Truth vs. falsehood is **indistinguishable** in WHT spectral space using Gini coefficient (sparsity) as a metric.

---

## Detailed Results

### Hypothesis V2: Formal Logical Consistency
**Test**: Propositional tautologies vs. contradictions in semantic space

| Category | Avg Gini | StdDev | Sample Size |
|----------|----------|--------|-------------|
| Tautologies | 0.4120 | 0.0108 | 20 |
| Contradictions | 0.4126 | 0.0112 | 15 |
| Contingent | 0.4122 | 0.0100 | 10 |

**Difference**: -0.0006 (-0.14%)
**Verdict**: **FAILED** - Tautologies are actually slightly LESS sparse than contradictions

**Key Observation**: All three categories cluster tightly around Gini ≈ 0.41, suggesting WHT spectra are **uniformly dense** regardless of logical status.

---

### Hypothesis V3: Natural Language Concept Coherence
**Test**: Semantic truths vs. falsehoods (paired contradictions)

| Category | Avg Gini | Sample Size |
|----------|----------|-------------|
| Truths | 0.4169 | 15 |
| Falsehoods | 0.4176 | 15 |

**Difference**: -0.0007 (-0.16%)
**Verdict**: **FAILED** - Truths are slightly LESS sparse than falsehoods

**Examples**:
- ✓ "The sun is hot" (0.465) vs. ✗ "The sun is frozen" (0.408) → +5.7% (EXPECTED)
- ✓ "Water is wet" (0.389) vs. ✗ "Water is dry" (0.409) → -2.0% (UNEXPECTED)
- ✓ "Humans are mortal" (0.417) vs. ✗ "Humans are immortal" (0.436) → -1.9% (UNEXPECTED)

**Key Observation**: Individual pairs show **high variance** (ranging from +5.7% to -4.5%), but aggregate to **no net effect**.

---

## Why the Hypothesis Failed

### 1. Pre-trained Embeddings Are Not Optimized for Truth Detection
**Observation**: SentenceTransformer (`all-MiniLM-L6-v2`) is trained for **semantic similarity**, not **truth value**.

**Training Objective**: Maximize cosine similarity for paraphrases, minimize for unrelated text.
**Truth is Orthogonal**: "The sun is hot" and "The sun is frozen" are **semantically similar** (both about sun temperature) even though one is false.

**Implication**: The embedding space encodes **topical similarity**, not **truth geometry**.

---

### 2. WHT May Not Be the Right Transform
**Alternative Hypothesis**: Truth geometry may exist but require different spectral decomposition.

**Possibilities**:
- **Discrete Cosine Transform (DCT)**: Better for smooth signals
- **Discrete Fourier Transform (DFT)**: Complex phase may encode truth
- **Wavelet Transform**: Multi-scale decomposition
- **Graph Laplacian Eigenvectors**: If truth is relational, not spectral

---

### 3. Gini Coefficient May Not Be the Right Metric
**Issue**: Gini measures **concentration** (sparsity), but truth might manifest as:
- **Energy distribution** (where energy concentrates, not how much)
- **Phase coherence** (DFT phase alignment)
- **Mutual information** (between different frequency bands)
- **Spectral entropy** (Shannon entropy of power spectral density)

**Example**: Two signals can have identical Gini but very different spectral structures.

---

### 4. Sample Size and Embedding Dimension
**Potential Issues**:
- **Small sample size**: 15-20 examples per category
- **Truncation effects**: Truncating 384-D to 256-D or 512-D may lose signal
- **Embedding quality**: `all-MiniLM-L6-v2` is a small model (22M params)

**Could try**:
- Larger models: `all-mpnet-base-v2` (768-D), `BERT-large` (1024-D)
- More samples: Generate 1000+ examples from `synthetic_logic.py`
- Full dimensionality: Use native embedding dim without truncation

---

## Critical Implications for Architecture

### 1. WHT Steering Loss Is Questionable
**Current Status**: WHT-trained mothers have rank 768 (healthy), original mothers collapsed to rank 0-1.

**Alternative Explanation**: WHT steering may act as **generic regularization** (preventing collapse) without specifically encoding "truth geometry."

**Test**: Compare WHT steering against other regularizers (L2, dropout, nuclear norm) on eigenspace preservation.

---

### 2. Mother Layer Interpretation Needs Revision
**Original Claim**: M₁ (Logic) detects contradictions via WHT spectral smear.

**Current Evidence**: No spectral smear exists in pre-trained embeddings.

**Alternative Mechanisms**:
1. **M₁ learns truth geometry during training** (not inherent in embeddings)
2. **M₁ uses different metric** (isometry, mutual information, not WHT)
3. **M₁ memorizes logical patterns** (becomes fact database, not geometry detector)

---

### 3. Deterministic Routing May Still Work
**Key Insight**: Even if WHT doesn't detect truth, **eigenspace decomposition** may still organize knowledge domains.

**Hypothesis (Orthogonal to WHT Truth)**: Different mother eigenspaces capture different **semantic clusters** (logic vs. time vs. causality) independent of truth value.

**Test**: Measure eigenspace separation on **domain-specific data** (logic puzzles, temporal reasoning, causal chains) regardless of truth.

---

## Recommended Next Steps

### Option 1: Pivot to Isometry/Mutual Information
**Rationale**: Truth may be a **relational property** (consistency between statements) rather than spectral property.

**Metrics to Try**:
1. **Pairwise Isometry**: Do tautologies preserve distances better than contradictions?
2. **Mutual Information**: I(X; Y) between premise and conclusion
3. **Graph Coherence**: Build knowledge graph, measure connectivity

**Tools**: NetworkX, scikit-learn, torch-geometric

---

### Option 2: Test Alternative Transforms
**Rationale**: WHT may be wrong transform; try others.

**Transforms to Test**:
1. **DCT** (scipy.fft.dct)
2. **DFT** (scipy.fft.fft) with phase analysis
3. **Wavelet Transform** (pywt)
4. **Learned Transform** (train neural network to maximize truth separation)

**Success Criterion**: >10% difference between truth and falsehood

---

### Option 3: Larger Models and Datasets
**Rationale**: Signal may be weak but real; need more power.

**Tests**:
1. **Larger embeddings**: BERT-large (1024-D), GPT-2 (1280-D)
2. **More samples**: 1000+ from `synthetic_logic.py`
3. **Different models**: Embedding models fine-tuned on reasoning tasks (RoBERTa-large-MNLI)

**Time Investment**: 2-4 hours

---

### Option 4: Abandon WHT, Keep Eigenspace Architecture
**Rationale**: Eigenspace decomposition may still work for **domain separation** even if truth geometry doesn't exist.

**Revised Hypothesis**:
- **Original**: Eigenspaces encode truth (REJECTED)
- **Revised**: Eigenspaces encode **semantic domains** (logic, time, causality)

**Test**: Validate domain separation using:
- Volumetric Intelligence: V = det(Cov(M₁, ..., M₆))
- M₁ Orthogonality: M₂-M₆ ⊥ M₁
- Domain-specific datasets (NOT truth-based)

**Proceed to Phase 1** (eigenspace analysis) but **reinterpret** what eigenspaces mean.

---

### Option 5: Train Custom Truth Embeddings
**Rationale**: Pre-trained models don't encode truth; train one that does.

**Approach**:
1. Fine-tune SentenceTransformer on (tautology, contradiction) pairs with contrastive loss
2. Force tautologies to cluster, contradictions to spread
3. Then test WHT hypothesis on fine-tuned model

**Effort**: High (requires training pipeline, datasets, GPU)

---

## Recommended Immediate Action

### Short-Term (Today):
1. **Option 2**: Test DCT and DFT (30 minutes each)
   - Reuse existing scripts, just swap `hadamard()` for `dct()` and `fft()`
   - If delta > 5%: Proceed with that transform
   - If still fails: Move to Option 4

2. **Option 3**: Quick test with `all-mpnet-base-v2` (768-D) (15 minutes)
   - Larger embeddings may show signal
   - If fails: Confirms embedding-agnostic failure

3. **If all fail**: Proceed with **Option 4** (abandon truth geometry, keep eigenspace architecture for domain separation)

### Medium-Term (This Week):
1. **Validate eigenspace health** (Phase 1):
   - Measure V = det(Cov(mothers))
   - Confirm no collapse (V > 1e-6)
   - Verify M₁ orthogonality

2. **Test domain separation** (Phase 1):
   - Does M₁ separate logic data from temporal data? (regardless of truth)
   - Use Gini, but on **domain clusters** not truth values

3. **If eigenspaces are healthy**: Proceed to deterministic routing (Phase 2-3)
   - Eigenspace = knowledge domain (not truth domain)
   - Routing still works if domains are separable

### Long-Term (Next Month):
1. **Option 5**: If eigenspace architecture succeeds on domains but we still want truth detection, train custom embeddings

---

## Conclusion

**Core Hypothesis REJECTED**: WHT does not detect truth in pre-trained semantic space.

**Critical Decision Point**:
1. **Pivot to alternative metrics** (isometry, mutual information) → Option 1
2. **Try different transforms** (DCT, DFT, wavelets) → Option 2
3. **Abandon truth geometry, keep eigenspace for domains** → Option 4
4. **Train custom truth embeddings** → Option 5

**Recommended Path**:
- **Immediate**: Test DCT/DFT (Option 2)
- **If fails**: Proceed with Option 4 (domain separation, not truth detection)
- **Reinterpret Mother Layers**: Semantic domain experts, not truth validators

**Key Insight**: The eigenspace architecture may still be valuable for **knowledge organization**, even if it doesn't detect truth geometrically.

---

## Files Generated
- `./v5/results_hypothesis_v2.json` - Formal logic validation results
- `./v5/results_hypothesis_v3.json` - Natural language validation results
- `./v5/validate_semantic_wht_formal_logic.py` - Validation script V2
- `./v5/validate_semantic_wht_natural_language.py` - Validation script V3
