# scFlowDiff

scFlowDiff translates single-cell RNA profiles into ATAC accessibility profiles
and ATAC profiles into RNA expression. For CIMA immune-age prediction, DATP
uses the final Flow latents and measured source features to infer the missing
modality's clock features for each donor. A frozen XAge-Multiomics clock
combines the measured and inferred features to predict immune age.

![scFlowDiff framework](data/scFlowDiff.png)

## Installation and data preparation

From the repository root, create and activate the environment:

```bash
conda env create -f environment.yml
conda activate scflowdiff
```

| Experiment | Input files and locations |
|---|---|
| CIMA translation | Download the [paired CIMA dataset](data/cima/DOWNLOAD.txt) to `data/cima/`. |
| OpenProblem translation | Download the [paired OpenProblem dataset](data/openproblem/DOWNLOAD.txt) to `data/openproblem/`. |
| CIMA immune age | Use the paired CIMA dataset and the [RNA-only](data/rna_only/DOWNLOAD.txt) and [ATAC-only](data/atac_only/DOWNLOAD.txt) cohorts. The donor splits and clock feature panels are in `data/cima/downstream/immune_age/seed42/`. |

Both CIMA workflows read the original RNA count matrix from
`data/cima/CIMA_RNA_6484974cells_36326genes_compressed.h5ad`. If the file is
stored elsewhere, set its path before running a CIMA experiment:

```bash
export SCFLOW_RNA_COUNTS_H5AD=/absolute/path/to/CIMA_RNA_6484974cells_36326genes_compressed.h5ad
```

The AE reads `layers/counts` by original cell ID and gene name.

## Training and evaluation

Choose a GPU with `CUDA_VISIBLE_DEVICES` and run the command for your experiment:

```bash
# CIMA bidirectional translation
CUDA_VISIBLE_DEVICES=0 bash scripts/run_translation_cima.sh

# OpenProblem bidirectional translation
CUDA_VISIBLE_DEVICES=0 bash scripts/run_translation_openproblem.sh

# CIMA immune-age prediction
CUDA_VISIBLE_DEVICES=0 bash scripts/run_immune_age_cima.sh
```

Each command trains the AE and Flow for 30,000 steps each with batch size 32,
then evaluates the trained models. For full-spectrum translation, the evaluation
batch size is set separately with `evaluation.batch_size`. The immune-age
workflow trains sex-specific AE and Flow models and fits DATP in both
directions. Donor–cell-state groups with fewer than 20 measured source cells
are marked as missing before subsampling. The three experiments use the defaults in
[experiments.py](src/scflowdiff/experiments.py).

## Outputs

| Experiment | Evaluation directory |
|---|---|
| CIMA translation | `outputs/translation/cima/seed42_cell_split_80_10_10_counts/evaluation/` |
| OpenProblem translation | `outputs/translation/openproblem/seed42_cell_split_80_10_10/evaluation/` |
| CIMA immune age | `outputs/downstream/immune_age/cima/seed42_donor_split_316_78_endpoint/<direction>/evaluation/` |

For translation, open `translation_full_feature_summary.md` for the bidirectional
metrics. For immune age, `<direction>` is `rna_to_atac` or `atac_to_rna`.
Each directory contains `<cohort>_age_predictions.tsv` for individual donors
and `<cohort>_age_metrics.tsv` for the cohort. Both directions evaluate
`cima78`. RNA→ATAC also evaluates `rna_only27`, and ATAC→RNA evaluates
`atac_only7`.

## Model weights

| Path under `pretrained/` | Use |
|---|---|
| `translation/cima/seed42/` | AE, bidirectional Flow and latent normalization statistics for full-spectrum CIMA translation. |
| `downstream/immune_age/seed42/shared/scflowdiff/{female,male}/` | Sex-specific AE, Flow and latent normalization statistics for the CIMA immune-age feature panels. |
| `downstream/immune_age/seed42/{rna_to_atac,atac_to_rna}/{female,male}/datp/` | DATP models that map pooled target latents and measured source features to target clock features. |
| `downstream/immune_age/seed42/clocks/{female,male}/{RNA,ATAC,Fusion}/` | Frozen XAge clocks, ordered feature lists and medians for single-modality and combined age prediction. |

## Reference server

| Component | Configuration |
|---|---|
| GPU | 2 × NVIDIA H100 PCIe, 80 GB each |
| CPU | 2 × AMD EPYC 9554, 128 physical cores and 256 threads in total |
| System memory | 755 GiB usable RAM |
| Software | Python 3.10.20, PyTorch 2.5.1, CUDA 12.1 (PyTorch build) |
