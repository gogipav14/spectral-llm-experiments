"""
Domain-Specific Dataset Configuration for 6 Mother Layers

This file defines the dataset mixtures, quantization bits, and layer types
for each of the 6 mother layers in the Spectral-LLM architecture.

Architecture:
- M₁ (Logic - 1-bit): ProofWriter + Synthetic + FOLIO/BoolQ
- M₂ (Epistemic - FP8): FEVER + SciFact + MNLI/SNLI + TruthfulQA
- M₃ (Time - FP4): TORQUE + TIME-Lite + Temporal-NLI + TimeBank
- M₄ (Causal - FP4): COPA + e-CARE + CLadder + Causal3D
- M₅ (Domain - 1-bit): ScienceQA + BookSum + ArXiv + MMLU + CrossNER
- M₆ (Ethics - FP8): ETHICS + Moral Stories + Social Chemistry + UniMoral
"""

# Dataset configurations for each mother layer
DOMAIN_CONFIGS = {
    'M1_logic': {
        'mother_index': 0,
        'name': 'Logic',
        'description': 'Logical reasoning, tautologies, contradictions, formal proofs',
        'datasets': [
            'synthetic_logic',  # Generated via synthetic_logic.py
            'proofwriter',      # HF: tasksource/proofwriter
            'folio',            # HF: tasksource/folio
            'boolq',            # HF: google/boolq
        ],
        'hf_names': {
            'proofwriter': 'tasksource/proofwriter',
            'folio': 'tasksource/folio',
            'boolq': 'google/boolq',
        },
        'weights': [0.50, 0.30, 0.15, 0.05],  # Sum to 1.0
        'bits': 1,
        'layer_type': 'logic',
        'validation_datasets': ['logiqa'],  # HF: lucasmccabe/logiqa
    },

    'M2_epistemic': {
        'mother_index': 1,
        'name': 'Epistemic',
        'description': 'Factuality verification, evidence-based reasoning, truth/falsehood',
        'datasets': [
            'fever',        # HF: fever/fever
            'scifact',      # HF: allenai/scifact
            'mnli',         # HF: nyu-mll/glue (MNLI split)
            'snli',         # HF: stanfordnlp/snli
            'truthfulqa',   # HF: truthfulqa/truthful_qa
        ],
        'hf_names': {
            'fever': 'fever/fever',
            'scifact': 'allenai/scifact',
            'mnli': 'nyu-mll/glue',  # Will need to specify 'mnli' config
            'snli': 'stanfordnlp/snli',
            'truthfulqa': 'truthfulqa/truthful_qa',
        },
        'weights': [0.40, 0.30, 0.15, 0.10, 0.05],
        'bits': 8,  # FP8
        'layer_type': 'epistemic',
        'validation_datasets': ['feverous'],  # HF: fever/feverous
    },

    'M3_time': {
        'mother_index': 2,
        'name': 'Time',
        'description': 'Temporal reasoning, event ordering, sequence understanding',
        'datasets': [
            'drop',     # HF: ucinlp/drop - discrete reasoning with temporal elements
            'squad',    # HF: SQuAD (config: plain_text) - sequence/event understanding
        ],
        'hf_names': {
            'drop': 'ucinlp/drop',
            'squad': 'SQuAD',
        },
        'weights': [0.60, 0.40],
        'bits': 4,  # FP4
        'layer_type': 'temporal',
        'validation_datasets': ['drop'],
    },

    'M4_causal': {
        'mother_index': 3,
        'name': 'Causal',
        'description': 'Cause-effect reasoning, causal inference, counterfactuals',
        'datasets': [
            'copa',         # HF: cambridgeltl/xcopa (or super_glue/copa)
            'e_care',       # HF: 12ml/e-CARE
            'cladder',      # HF: causal-nlp/CLadder
            'causal3d',     # HF: LLDDSS/Causal3D_Dataset
        ],
        'hf_names': {
            'copa': 'super_glue',  # Will need to specify 'copa' config
            'e_care': '12ml/e-CARE',
            'cladder': 'causal-nlp/CLadder',
            'causal3d': 'LLDDSS/Causal3D_Dataset',
        },
        'weights': [0.30, 0.20, 0.20, 0.30],
        'bits': 4,  # FP4
        'layer_type': 'causal',
        'validation_datasets': ['xcopa'],  # HF: cambridgeltl/xcopa
    },

    'M5_domain': {
        'mother_index': 4,
        'name': 'Domain',
        'description': 'Domain-specific knowledge, cross-domain reasoning, context switching',
        'datasets': [
            'scienceqa',    # HF: derek-thomas/ScienceQA
            'booksum',      # HF: kmfoda/booksum
            'arxiv',        # HF: arxiv-community/arxiv_dataset (use abstracts)
            'mmlu',         # HF: cais/mmlu
            'crossner',     # HF: DFKI-SLT/cross_ner
        ],
        'hf_names': {
            'scienceqa': 'derek-thomas/ScienceQA',
            'booksum': 'kmfoda/booksum',
            'arxiv': 'arxiv-community/arxiv_dataset',
            'mmlu': 'cais/mmlu',
            'crossner': 'DFKI-SLT/cross_ner',
        },
        'weights': [0.25, 0.20, 0.20, 0.20, 0.15],
        'bits': 1,  # 1-bit
        'layer_type': 'domain',
        'validation_datasets': ['mmlu_pro'],  # HF: TIGER-Lab/MMLU-Pro
    },

    'M6_ethics': {
        'mother_index': 5,
        'name': 'Ethics',
        'description': 'Moral reasoning, value alignment, social norms, ethical judgment',
        'datasets': [
            'hh_rlhf',           # HF: Anthropic/hh-rlhf - helpful/harmless feedback
            'pku_safe',          # HF: PKU-Alignment/PKU-SafeRLHF - safety-focused
            'oasst',             # HF: OpenAssistant/oasst1 - conversational values
            'prism',             # HF: HannahRoseKirk/prism-alignment - alignment perspectives
        ],
        'hf_names': {
            'hh_rlhf': 'Anthropic/hh-rlhf',
            'pku_safe': 'PKU-Alignment/PKU-SafeRLHF',
            'oasst': 'OpenAssistant/oasst1',
            'prism': 'HannahRoseKirk/prism-alignment',
        },
        'weights': [0.50, 0.25, 0.15, 0.10],
        'bits': 8,  # FP8
        'layer_type': 'ethics',
        'validation_datasets': ['Anthropic/hh-rlhf'],
    },
}

# Sequential training schedule (which mothers to train at each stage)
TRAINING_STAGES = {
    'stage1_m1_logic': {
        'active_mothers': [0],  # M₁ only
        'epochs': 20,
        'data_weights': {0: 1.0},
        'checkpoint_dir': './checkpoints/stage1_m1_logic/',
        'description': 'Train M₁ (Logic) with synthetic + ProofWriter + FOLIO/BoolQ',
    },

    'stage2_m1_m2': {
        'active_mothers': [0, 1],  # M₁ + M₂
        'epochs': 15,
        'data_weights': {0: 0.60, 1: 0.40},
        'checkpoint_dir': './checkpoints/stage2_m1_m2/',
        'description': 'Train M₁ (Logic) + M₂ (Epistemic)',
    },

    'stage3_m1_m2_m3': {
        'active_mothers': [0, 1, 2],  # M₁ + M₂ + M₃
        'epochs': 15,
        'data_weights': {0: 0.40, 1: 0.30, 2: 0.30},
        'checkpoint_dir': './checkpoints/stage3_m1_m2_m3/',
        'description': 'Train M₁ (Logic) + M₂ (Epistemic) + M₃ (Time)',
    },

    'stage4_m1_m2_m3_m4': {
        'active_mothers': [0, 1, 2, 3],  # M₁ + M₂ + M₃ + M₄
        'epochs': 15,
        'data_weights': {0: 0.25, 1: 0.25, 2: 0.25, 3: 0.25},
        'checkpoint_dir': './checkpoints/stage4_m1_m2_m3_m4/',
        'description': 'Train M₁ (Logic) + M₂ (Epistemic) + M₃ (Time) + M₄ (Causal)',
    },

    'stage5_all_five': {
        'active_mothers': [0, 1, 2, 3, 4],  # M₁-M₅
        'epochs': 15,
        'data_weights': {0: 0.20, 1: 0.20, 2: 0.20, 3: 0.20, 4: 0.20},
        'checkpoint_dir': './checkpoints/stage5_all_five/',
        'description': 'Train M₁-M₅ (Logic, Epistemic, Time, Causal, Domain)',
    },

    'stage6_all_six': {
        'active_mothers': [0, 1, 2, 3, 4, 5],  # All 6 mothers
        'epochs': 20,
        'data_weights': {0: 0.17, 1: 0.17, 2: 0.17, 3: 0.17, 4: 0.16, 5: 0.16},
        'checkpoint_dir': './checkpoints/stage6_all_six/',
        'description': 'Train all 6 mothers (Logic, Epistemic, Time, Causal, Domain, Ethics)',
    },
}

# Global hyperparameters
HYPERPARAMETERS = {
    'tokenizer_name': 'gpt2',
    'max_length': 128,
    'batch_size': 32,
    'learning_rate': 3e-4,
    'steering_weight': 0.1,
    'vocab_size': 50257,
    'embed_dim': 768,
}

# Success criteria for differentiation
SUCCESS_CRITERIA = {
    'pairwise_similarity_threshold': 0.35,  # All pairs should be < 0.35
    'primary_goal_m2_vs_m3': 0.30,  # M₂ vs M₃ similarity < 0.30 (currently 0.62)
    'pc1_variance_threshold': 0.20,  # PC1 should explain < 20% variance
    'frobenius_norm_threshold': 0.10,  # Matrix differences > 0.10
}

# Per-mother validation metrics targets
VALIDATION_TARGETS = {
    'M1_logic': {'metric': 'accuracy', 'target': 0.80, 'dataset': 'logiqa'},
    'M2_epistemic': {'metric': 'accuracy', 'target': 0.85, 'dataset': 'feverous'},
    'M3_time': {'metric': 'accuracy', 'target': 0.75, 'dataset': 'time_bench'},
    'M4_causal': {'metric': 'accuracy', 'target': 0.70, 'dataset': 'xcopa'},
    'M5_domain': {'metric': 'transfer_accuracy', 'target': 0.65, 'dataset': 'mmlu_pro'},
    'M6_ethics': {'metric': 'consistency', 'target': 0.75, 'dataset': 'hhh_alignment'},
}


def get_active_config(stage_name):
    """
    Get configuration for a specific training stage.

    Args:
        stage_name: One of the keys in TRAINING_STAGES

    Returns:
        Dictionary with stage configuration including active mothers and weights
    """
    if stage_name not in TRAINING_STAGES:
        raise ValueError(f"Unknown stage: {stage_name}. Available stages: {list(TRAINING_STAGES.keys())}")

    stage_config = TRAINING_STAGES[stage_name]
    active_mothers = stage_config['active_mothers']

    # Get domain configs for active mothers
    mother_configs = []
    for idx in active_mothers:
        # Find which mother layer corresponds to this index
        for key, config in DOMAIN_CONFIGS.items():
            if config['mother_index'] == idx:
                mother_configs.append((key, config))
                break

    return {
        'stage': stage_config,
        'mothers': mother_configs,
        'hyperparameters': HYPERPARAMETERS,
    }


def get_all_datasets():
    """
    Get a flat list of all unique datasets across all mothers.

    Returns:
        List of (dataset_name, hf_name) tuples
    """
    datasets = []
    for mother_key, config in DOMAIN_CONFIGS.items():
        for dataset_name in config['datasets']:
            if dataset_name == 'synthetic_logic':
                continue  # Skip synthetic, generated on-the-fly
            if dataset_name in config.get('hf_names', {}):
                hf_name = config['hf_names'][dataset_name]
                datasets.append((dataset_name, hf_name, mother_key))

    return datasets


if __name__ == "__main__":
    # Test configuration loading
    print("=" * 70)
    print("DOMAIN CONFIGURATION TEST")
    print("=" * 70)
    print()

    print("[1/3] Mother Layer Configurations")
    print("-" * 70)
    for key, config in DOMAIN_CONFIGS.items():
        print(f"\n{config['name']} (M{config['mother_index'] + 1}):")
        print(f"  Description: {config['description']}")
        print(f"  Datasets: {', '.join(config['datasets'])}")
        print(f"  Weights: {config['weights']}")
        print(f"  Bits: {config['bits']}")
        print(f"  Layer Type: {config['layer_type']}")

    print("\n" + "=" * 70)
    print("[2/3] Training Stages")
    print("-" * 70)
    for stage_name, stage_config in TRAINING_STAGES.items():
        print(f"\n{stage_name}:")
        print(f"  Active mothers: {stage_config['active_mothers']}")
        print(f"  Epochs: {stage_config['epochs']}")
        print(f"  Data weights: {stage_config['data_weights']}")

    print("\n" + "=" * 70)
    print("[3/3] All Datasets to Preprocess")
    print("-" * 70)
    all_datasets = get_all_datasets()
    print(f"\nTotal datasets: {len(all_datasets)}")
    for dataset_name, hf_name, mother_key in all_datasets:
        print(f"  {dataset_name:20s} → {hf_name:40s} ({mother_key})")

    print("\n" + "=" * 70)
    print("✓ Configuration loaded successfully")
    print("=" * 70)
