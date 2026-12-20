# Data

`data/splits/` is part of the repository. Every other folder below is built from public files by the
scripts in `data_preparation/`. All commands run from the root of the repository and write to `data/`.
The experiments read the same folders. Set `TRANSFER_AUDIT_DATA` to read them from another place.

| Folder | Files | Content |
|---|---|---|
| `splits/` | perturbation lists, DrugMatrix samples and compound splits | fixed lists used by the experiments |
| `crispri/<line>/` | `targets.txt`, `genes.txt`, `delta_mean_log_cell_weighted_control_a.npy`, `delta_mean_log_cell_weighted_control_b.npy` | responses to CRISPRi knockdown |
| `sciplex3/` | `responses.npy`, `contexts.json`, `drugs.json` | responses to drugs in three cancer lines |
| `drugmatrix/` | `liver_a.f64`, `liver_b.f64`, `kidney_a.f64`, `kidney_b.f64` | responses to compounds in two rat tissues |
| `encoders/state/`, `encoders/tahoe/` | `<line>.npz` | mean embeddings of the CRISPRi cells |

`<line>` is `k562`, `rpe1`, `hepg2` or `jurkat`.

## CRISPRi (Replogle and Nadig)

- Source: [arcinstitute/State-Replogle-Filtered](https://huggingface.co/datasets/arcinstitute/State-Replogle-Filtered)
  on Hugging Face, revision `d790193bb2c93726541a75ca3fa873a92ed44da5`, file `replogle_concat.h5ad`
  (30 GB). It holds log-normalized expression of 643,413 cells and 6,546 genes.
- License: none was listed with the dataset. Download the file from the source.

```bash
hf download arcinstitute/State-Replogle-Filtered replogle_concat.h5ad --repo-type dataset \
    --revision d790193bb2c93726541a75ca3fa873a92ed44da5 --local-dir raw
python data_preparation/crispri_responses.py raw/replogle_concat.h5ad
```

Each response matrix holds perturbations by genes in float32, in the order of `targets.txt` and
`genes.txt`. The files `a` and `b` use one half of the control cells each. The matrices have 1,383
(K562), 1,499 (RPE1), 1,340 (HepG2) and 1,537 (Jurkat) perturbations. The experiments use the 1,018
(K562 and RPE1) and 967 (HepG2 and Jurkat) perturbations listed in `splits/`.

## sci-Plex 3

- Source: scPerturb version 1.4, [Zenodo record 13350497](https://zenodo.org/records/13350497), file
  `SrivatsanTrapnell2020_sciplex3.h5ad` (2.5 GB). The original study is Srivatsan et al. (2020).
- License: CC BY 4.0.

```bash
wget -P raw https://zenodo.org/records/13350497/files/SrivatsanTrapnell2020_sciplex3.h5ad
python data_preparation/sciplex3_responses.py raw/SrivatsanTrapnell2020_sciplex3.h5ad
```

`responses.npy` holds 3 cell lines by 177 drugs by 110,983 genes in float64.

## DrugMatrix

- Source: [Zenodo record 21433031](https://zenodo.org/records/21433031), files `liver.rds` (489 MB)
  and `kidney.rds` (309 MB), derived from [DrugMatrix](https://ntp.niehs.nih.gov/data/drugmatrix).
- License: CC BY 4.0.

```bash
wget -P raw https://zenodo.org/records/21433031/files/liver.rds https://zenodo.org/records/21433031/files/kidney.rds
Rscript data_preparation/drugmatrix_responses.R raw data/splits/drugmatrix_samples.csv data/drugmatrix
```

Each file holds 47 compounds by 31,099 probes as little-endian float64. `drugmatrix_samples.csv` lists
the treated samples and the two halves of the control samples for each compound and tissue.

## Encoder embeddings

Both encoders read `replogle_concat.h5ad`. For each line they encode 24 cells of every perturbation
in `splits/` and all control cells of the two control halves. `crispri_cells.py` draws these cells
from fixed seeds. Each `<line>.npz` holds `target_names`, `target_mean_view0` (perturbations by 2,048)
and `control_mean_view0` (the two control halves by 2,048).

| | STATE | Tahoe-x1 |
|---|---|---|
| Weights | [arcinstitute/SE-600M](https://huggingface.co/arcinstitute/SE-600M), revision `5a9a80f44f7ce32ce57059933ef0d735d7c10ce5` | [tahoebio/Tahoe-x1](https://huggingface.co/tahoebio/Tahoe-x1), revision `d218a580b9c2500ae9dfc8367a398545e6f017a8`, folder `1b-model` |
| Code | [arcinstitute/state](https://github.com/arcinstitute/state), commit `4fbfbecd1e6f0e2d151e06fdbf08549d9fbf3ecf` | [tahoebio/tahoe-x1](https://github.com/tahoebio/tahoe-x1), commit `7dfe74fef44c926ec8b32965da729525d6f3b545` |
| License of the weights | Arc Research Institute State Model Non-Commercial License | Apache 2.0 |
| License of the code | CC BY-NC-SA 4.0 | Apache 2.0 |

The STATE model license requires that shared embeddings come with a citation of Adduri et al. (2025),
"Predicting cellular responses to perturbation across diverse contexts with State".

```bash
hf download arcinstitute/SE-600M config.yaml model.safetensors protein_embeddings.pt \
    --revision 5a9a80f44f7ce32ce57059933ef0d735d7c10ce5 --local-dir raw/SE-600M
hf download tahoebio/Tahoe-x1 --include "1b-model/*" --exclude "*.pt" \
    --revision d218a580b9c2500ae9dfc8367a398545e6f017a8 --local-dir raw/Tahoe-x1
git clone https://github.com/tahoebio/tahoe-x1 raw/tahoe-x1-code
git -C raw/tahoe-x1-code checkout 7dfe74fef44c926ec8b32965da729525d6f3b545

for line in k562 rpe1 hepg2 jurkat; do
    python data_preparation/encode_state.py $line raw/replogle_concat.h5ad --model-dir raw/SE-600M
    PYTHONPATH=raw/tahoe-x1-code python data_preparation/encode_tahoe.py $line raw/replogle_concat.h5ad \
        --model-dir raw/Tahoe-x1/1b-model
done
```

The two scripts need different environments, listed below. Each needs one GPU.

`data_preparation/tahoe_genes.csv` maps 6,522 of the 6,546 genes to the Ensembl IDs in the Tahoe-x1
vocabulary. It comes from the
[HGNC complete set of 2026-06-02](https://storage.googleapis.com/public-download-files/hgnc/archive/archive/monthly/tsv/hgnc_complete_set_2026-06-02.txt),
by approved symbol or, for 165 genes, by a unique previous symbol.

## Software

| Step | Versions |
|---|---|
| `crispri_responses.py` | Python 3.12.2, NumPy 1.26.4, h5py 3.14.0 |
| `sciplex3_responses.py` | Python 3.10.19, NumPy 2.2.6, pandas 2.3.3, SciPy 1.15.3, anndata 0.11.4, h5py 3.15.1 |
| `drugmatrix_responses.R` | R 4.4.3 or 4.5.3, no additional packages |
| `encode_state.py` | Python 3.12.13, PyTorch 2.11.0 (CUDA 13.0), arc-state 0.10.4, NumPy 2.4.4, pandas 2.3.3, anndata 0.12.10, h5py 3.16.0, safetensors 0.7.0, omegaconf 2.3.0 |
| `encode_tahoe.py` | container `ghcr.io/tahoebio/tahoe-x1:1.0.0` with Python 3.11.10, PyTorch 2.5.1 (CUDA 12.4), flash-attn 2.6.3 |

The three preparation scripts ran with `OMP_NUM_THREADS=1` and `OPENBLAS_NUM_THREADS=1`.
