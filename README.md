# Spectral-LLM Experiments (Archived)

> ⚠️ **This repository is archived and maintained for historical reference only.**
>
> For current research code, see [spectral-llm](https://github.com/YOUR_USERNAME/spectral-llm)

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Status: Archived](https://img.shields.io/badge/status-archived-inactive)](https://github.com/YOUR_USERNAME/spectral-llm-experiments)

This repository contains historical development iterations (v2-v6) of the Spectral-LLM project. These experiments led to the final methods published in our paper.

## What's Here

This repository preserves the evolution of our research:

- **v2/**: Variance scaling experiments
- **v3/**: Spectral binary experiments
- **v4_spectral_weaver/**: Weaver architecture explorations
- **v5/**: JAX implementation with 6-domain expertise system
- **v6/**: Inference optimization and deployment focus
- **phase1_foundation/**: Foundation phase experiments

## Timeline

```
2024-01  │  v2: Variance scaling and binary dense layers
2024-03  │  v3: Spectral binary operations
2024-05  │  v4: Spectral Weaver architecture
2024-07  │  v5: Full JAX rewrite with 6 reasoning domains
2024-09  │  v6: Inference optimization, NPU deployment
2024-11  │  → Consolidated into boolean_fourier/ (spectral-llm repo)
```

## Key Learnings

### v2: Variance Scaling
- **Contribution**: Stable initialization for spectral layers
- **Finding**: Proper variance scaling critical for deep spectral networks
- **Files**: [v2/binary_dense.py](v2/binary_dense.py), [v2/variance_scaled_dense.py](v2/variance_scaled_dense.py)

### v3: Spectral Binary
- **Contribution**: Binary operations in spectral domain
- **Finding**: Walsh basis enables efficient binary arithmetic
- **Files**: [v3/core/spectral_binary.py](v3/core/spectral_binary.py)

### v4: Spectral Weaver
- **Contribution**: Hierarchical routing architecture
- **Finding**: Routing can compose primitive operations
- **Files**: [v4_spectral_weaver/model/](v4_spectral_weaver/model/)

### v5: Multi-Domain Expertise
- **Contribution**: 6 specialized reasoning domains
- **Finding**: Domain-specific routing improves performance
- **Files**: [v5/config.py](v5/config.py), [v5/domain_datasets.py](v5/domain_datasets.py)

### v6: Inference Optimization
- **Contribution**: NPU deployment, ONNX export
- **Finding**: Ternary quantization enables efficient hardware deployment
- **Files**: [v6/npu_inference.py](v6/npu_inference.py), [v6/spectral_synthesis.py](v6/spectral_synthesis.py)

## What Changed

The final **boolean_fourier/** implementation (in [spectral-llm](https://github.com/YOUR_USERNAME/spectral-llm)) differs from these experiments in several ways:

| Aspect | Experiments (v2-v6) | Final (boolean_fourier/) |
|--------|---------------------|--------------------------|
| **Focus** | Exploration | Publication-quality |
| **Architecture** | Varied (layers, routing, domains) | Boolean Fourier basis |
| **Code Quality** | Experimental | Production-ready |
| **Documentation** | Sparse | Comprehensive |
| **Testing** | Ad-hoc | Systematic |

## Using This Code

⚠️ **Not recommended for production or research use.**

These experiments are preserved for:
- Understanding our research process
- Reproducing early experiments
- Historical reference

For current methods, use [spectral-llm](https://github.com/YOUR_USERNAME/spectral-llm) instead.

### If You Really Want to Run These

```bash
# Clone this repository
git clone https://github.com/YOUR_USERNAME/spectral-llm-experiments.git
cd spectral-llm-experiments

# Each version has its own requirements
cd v5  # For example
pip install -r requirements.txt

# See individual READMEs in each version directory
cat README.md
```

## Structure

```
spectral-llm-experiments/
├── v2/                     # Variance scaling
│   ├── train.py
│   ├── binary_dense.py
│   └── variance_scaled_dense.py
├── v3/                     # Spectral binary
│   ├── core/
│   └── tests/
├── v4_spectral_weaver/     # Weaver architecture
│   ├── model/
│   └── core/
├── v5/                     # Multi-domain system
│   ├── train.py
│   ├── config.py
│   ├── domain_datasets.py
│   ├── data/preprocessed/  # Includes datasets
│   └── outputs/
├── v6/                     # Inference optimization
│   ├── npu_inference.py
│   └── spectral_synthesis.py
└── phase*_foundation/      # Foundation phases
```

## Related Repositories

- **[spectral-llm](https://github.com/YOUR_USERNAME/spectral-llm)** - Current research code (Boolean Fourier Logic paper)
- **[spectralbit](https://github.com/YOUR_USERNAME/spectralbit)** - Production Python package

## Citation

If you reference these experiments in academic work:

```bibtex
@misc{yourname2025spectralexp,
  title={Spectral-LLM Development Experiments},
  author={[Your Name]},
  year={2025},
  howpublished={\url{https://github.com/YOUR_USERNAME/spectral-llm-experiments}},
  note={Archived repository - see spectral-llm for current methods}
}
```

For the main paper, cite:

```bibtex
@article{yourname2025spectral,
  title={[Paper Title]},
  author={[Author Names]},
  journal={arXiv preprint arXiv:XXXX.XXXXX},
  year={2025}
}
```

## License

MIT License - see [LICENSE](LICENSE) file for details.

---

📦 **Archived**: This repository is no longer actively maintained.

For questions about current methods, please see [spectral-llm](https://github.com/YOUR_USERNAME/spectral-llm).
