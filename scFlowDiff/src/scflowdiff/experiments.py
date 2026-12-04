"""Training, evaluation and input settings for the three scFlowDiff experiments."""

import os
from typing import Any

CIMA_DATASET = "data/cima/cima_paired_max2000_per_donor_seed42.h5mu"
AGE_DATA = "data/cima/downstream/immune_age/seed42"
TRAIN_STEPS = 30_000
BATCH_SIZE = 32


def _rna_counts_path() -> str:
    return os.environ.get(
        "SCFLOW_RNA_COUNTS_H5AD", "data/cima/CIMA_RNA_6484974cells_36326genes_compressed.h5ad"
    )


def _flow_settings() -> dict[str, Any]:
    return {
        "task_probabilities": {"rna_to_atac": 0.4, "atac_to_rna": 0.4, "joint": 0.2},
        "checkpoint_selection": {
            "rna_to_atac_weight": 0.5,
            "atac_to_rna_weight": 0.5,
            "mmd_cells": 256,
            "mmd_steps": 5,
            "mmd_weight": 1.0,
            "selected_weight_kind": "best_ema",
        },
    }


def translation_config(dataset: str) -> dict[str, Any]:
    datasets = {
        "cima": (CIMA_DATASET, "seed42_cell_split_80_10_10_counts", 14534, 338036),
        "openproblem": (
            "data/openproblem/openproblem_filtered.h5mu",
            "seed42_cell_split_80_10_10",
            13431,
            36553,
        ),
    }
    path, run, n_genes, n_peaks = datasets[dataset]
    flow = _flow_settings()
    flow["checkpoint_selection"]["compare_raw_and_ema"] = True
    config = {
        "task": "translation",
        "dataset": dataset,
        "dataset_path": path,
        "output_root": f"outputs/translation/{dataset}/{run}",
        "seed": 42,
        "split": {"strategy": "random_cell", "train": 0.8, "validation": 0.1, "test": 0.1},
        "stage1": {
            "max_steps": TRAIN_STEPS,
            "batch_size": BATCH_SIZE,
            "precision": "bf16_mixed",
            "validation_every": 5000,
            "validation_max_batches": 0,
        },
        "stage2": {
            "max_steps": TRAIN_STEPS,
            "batch_size": BATCH_SIZE,
            "validation_every": 1000,
            "validation_max_batches": 0,
            **flow,
        },
        "directions": ["rna_to_atac", "atac_to_rna"],
        "feature_contract": {
            "rna_features": n_genes,
            "atac_features": n_peaks,
            "feature_sampling": False,
            "cell_sampling": False,
        },
        "evaluation": {
            "batch_size": 32,
            "split": "test",
            "cell_sampling": False,
            "feature_sampling": False,
            "distribution_projection": {
                "method": "countsketch_joint_pca",
                "sketch_components": 512,
                "pca_components": 50,
                "seed": 123,
            },
            "atac_accuracy": "bernoulli_sample",
            "cell_type_min_cells": 30,
            "summary_schema": "cima_translation_full_feature_v1",
        },
    }
    if dataset == "cima":
        config["rna_counts_path"] = _rna_counts_path()
    return config


def immune_age_config() -> dict[str, Any]:
    sexes = {
        "female": {"development": 178, "train": 160, "validation": 18, "sealed_test": 46},
        "male": {"development": 138, "train": 124, "validation": 14, "sealed_test": 32},
    }
    for sex, spec in sexes.items():
        spec["split_csv"] = f"{AGE_DATA}/splits/{sex}_split.csv"
        spec["feature_contract"] = f"{AGE_DATA}/{sex}/feature_contract.json"
    directions = {}
    for source, target, cohort in (("rna", "atac", "rna_only27"), ("atac", "rna", "atac_only7")):
        directions[f"{source}_to_{target}"] = {
            "source_modality": source,
            "target_modality": target,
            "target_contract": f"target_{target}_feature_order.csv",
            "external_cohort": cohort,
            "baseline_clock": source.upper(),
            "final_clock": "Fusion",
        }
    return {
        "task": "immune_age",
        "dataset": "cima",
        "dataset_path": CIMA_DATASET,
        "rna_counts_path": _rna_counts_path(),
        "data_root": AGE_DATA,
        "output_root": "outputs/downstream/immune_age/cima/seed42_donor_split_316_78_endpoint",
        "clock_root": "pretrained/downstream/immune_age/seed42/clocks",
        "seed": 42,
        "scflowdiff": {
            "stage1_steps": TRAIN_STEPS,
            "stage2_steps": TRAIN_STEPS,
            "sex_specific": True,
            "batch_size": BATCH_SIZE,
            "precision": "bf16_mixed",
            "stage1_validation_every": 5000,
            "stage1_validation_max_batches": 0,
            "stage2_validation_every": 1000,
            "stage2_validation_max_batches": 0,
            **_flow_settings(),
        },
        "split": {
            "strategy": "frozen_donor",
            "split_column": "benchmark_split",
            "development": 316,
            "sealed_test": 78,
        },
        "sexes": sexes,
        "directions": directions,
        "external_cohorts": {
            "rna_only27": {
                "path": "data/rna_only/cima_rna_only_27_donors.h5ad",
                "donor_key": "sample_id",
                "sex_key": "sex_standardized",
                "age_key": "age_numeric",
                "cell_type_key": "cell_type_L3",
                "expected_donors": 27,
                "transform_contract": f"{AGE_DATA}/rna_external_transform.csv.gz",
            },
            "atac_only7": {
                "path": "data/atac_only/cima_atac_only_7_donors.h5ad",
                "donor_key": "sample_id",
                "sex_key": "sex",
                "age_key": "age",
                "cell_type_key": "transfer_L3",
                "expected_donors": 7,
            },
        },
        "flow_latent": {
            "euler_steps": 50,
            "min_cells_per_donor_cell_type": 20,
            "max_cells_per_donor_cell_type": 32,
            "batch_size": BATCH_SIZE,
        },
        "datp": {
            "folds": 5,
            "flow_pca_components": 32,
            "global_pca_components": 16,
            "local_pca_components": 8,
            "ridge_alpha": 10.0,
            "pls_components": [1, 2, 4, 8, 12],
        },
    }
