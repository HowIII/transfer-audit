# Published methods

The scripts in this directory run TabICL, PRESAGE and STATE with correct and with shuffled anchors. They
import the released code of each method, which has to be installed separately. Each `losses` command
writes one row per test perturbation with the columns of `results/published_methods/losses.csv.gz`, and
`experiments/published_methods.py` computes the results of the paper from that file. All commands run
from the root of the repository.

| Script | Content |
|---|---|
| `tabicl_prepare.py` | responses, features, anchors, shuffles and DE genes for TabICL on the Nadig data |
| `tabicl_run.py` | TabICL fits and losses on the Nadig data |
| `frangieh_tabicl.py` | preparation, fits and losses for TabICL on the data of Frangieh et al. |
| `presage_run.py` | cell selection, label permutations, training and losses for PRESAGE |
| `state_retraining.py` | cell labels, training and losses for STATE |
| `assignments/` | folds, anchors, cells and shuffles that were used |

## TabICL

| | Source | License |
|---|---|---|
| Workflow | [royerlab/tfm-perturbation](https://github.com/royerlab/tfm-perturbation), commit `c7b2786c2aee946db1da442c39ad1d9bdb303d14` | MIT |
| Model | `tabicl` 2.0.1 from PyPI | BSD 3-Clause |
| Checkpoint | `tabicl-regressor-v2-20260212.ckpt` from [jingang/TabICL](https://huggingface.co/jingang/TabICL) | BSD 3-Clause |
| HepG2 and Jurkat | [GEO GSE264667](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE264667), the two `raw_singlecell_01.h5ad` files | see GEO |
| K562 and RPE1 | [Zenodo record 7041849](https://zenodo.org/records/7041849), files `ReplogleWeissman2022_K562_essential.h5ad`, `ReplogleWeissman2022_K562_gwps.h5ad` and `ReplogleWeissman2022_rpe1.h5ad` | CC BY 4.0 |
| Melanoma cells | [Zenodo record 13350497](https://zenodo.org/records/13350497), file `FrangiehIzar2021_RNA.h5ad` | CC BY 4.0 |
| Gene priors and splits | PRESAGE data archive, see below | CC BY-NC 4.0 (priors), CC BY 4.0 (splits) |

The versions used were Python 3.12.13, torch 2.11.0, numpy 2.4.4, scikit-learn 1.8.0, scanpy 1.12.1 and
anndata 0.12.10.

Features. Each perturbation is described by ten blocks: its responses in the four other screens and six
gene priors, which are CellProfiler features of the optical screen of Funk et al., BioGPT and ESM2
embeddings, DepMap 24Q2 gene effects, and STRING at medium and at highest confidence. For the data of
Frangieh et al. the blocks are the response of the untreated cells and the same six priors.

Settings. Each block is standardized and reduced to at most 64 principal components, and the responses
of the anchors to at most 128. With 32 anchors, both have at most 32. Blocks that lack a perturbation
get zeros. The regressor uses 16 estimators, robust normalization, an outlier threshold of 3.5 and seed
42. All other settings are in `tabicl()` in `tabicl_run.py`.

Folds and anchors. The folds are the five released PRESAGE splits of each line. The anchors are 32, or
a quarter (312 or 313), of the training perturbations that have at least one feature block. Each fold
has 128 global shuffles.

```bash
python published/tabicl_prepare.py responses --line hepg2 --raw raw --work work/tabicl
# also for jurkat, k562_essential, k562_genome_wide and rpe1
python published/tabicl_prepare.py inputs --recipient hepg2 --presage PRESAGE --work work/tabicl
python published/tabicl_run.py fit --recipient hepg2 --fold 1 --anchors 32 \
    --checkpoint tabicl-regressor-v2-20260212.ckpt --work work/tabicl
# also for jurkat, folds 2 to 5 and --anchors quarter
python published/tabicl_run.py losses --work work/tabicl --out tabicl.csv
```

`responses` took about 1 hour for the genome-wide screen and up to 10 minutes for the others. The ranking
of the DE genes took another 17 minutes for HepG2 and 51 minutes for Jurkat with 8 threads.

```bash
python published/frangieh_tabicl.py prepare --h5ad raw/FrangiehIzar2021_RNA.h5ad --presage PRESAGE --work work/frangieh
python published/frangieh_tabicl.py fit --checkpoint tabicl-regressor-v2-20260212.ckpt --work work/frangieh
python published/frangieh_tabicl.py losses --work work/frangieh --out frangieh.csv
```

This dataset uses cells with one detected guide, knockouts with at least 30 cells in each condition, and
guides without a genomic site as controls. Of 223 such knockouts, the 210 that have at least one prior
are used: 32 anchors and 178 test perturbations.

## PRESAGE

| | Source | License |
|---|---|---|
| Code | [Genentech/PRESAGE](https://github.com/Genentech/PRESAGE), commit `2c7b231c60cf110c4aab0acf8ecd2c2b3268fffb` | Genentech Non-Commercial Software License 1.0 |
| Priors, settings and splits | `cache.tar.gz` from [Zenodo record 15587986](https://doi.org/10.5281/zenodo.15587986) | CC BY-NC 4.0 (priors), CC BY 4.0 (data and splits) |
| Cells | `replogle_concat.h5ad`, see `data/README.md` | none listed |

The PRESAGE license permits non-commercial use only. This repository contains no PRESAGE code or priors.
`PRESAGE` in the commands is a copy of the code in which the archive was unpacked with
`src/prep_dataset_utils/unpack_cache.sh`.

The versions used were Python 3.12.13, torch 2.11.0, pytorch-lightning 2.6.1, torch-geometric 2.5.2,
numpy 2.4.4, scipy 1.17.1, scikit-learn 1.8.0, scanpy 1.12.1 and anndata 0.12.10.

Priors. The model uses the 40 files listed in `sample_files/prior_files/sample.knowledge_experimental.txt`
of the PRESAGE code. They derive from MSigDB, STRING, the Periscope screens, BioGPT, DepMap 24Q2, ESM2,
Funk et al. and GenePT. The README of the Zenodo record gives the reference and license of each.

Settings. The released settings of the source line are used: learning rate 0.00082 from HepG2 to Jurkat
and 0.00146 from Jurkat to HepG2, weight decay 1e-15 and batch size 16. Training runs for at most 1,000
epochs and stops after 10 epochs without a lower validation loss. The seed is 42.

Anchors and cells. The folds and the 32 anchors are those of the ridge adapters. The weights are fitted
on 28 anchors, and 4 anchors are used for early stopping. Each anchor has 29 cells, and the model also
receives all control cells of the new line. The model is scored on 2,000 variable genes. A shuffle
permutes the labels of the 928 anchor cells within each batch, so that no cell keeps the label of its
own perturbation.

```bash
python published/presage_run.py fit --cells raw/replogle_concat.h5ad --presage PRESAGE \
    --destination jurkat --fold 1 --arm correct --work work/presage
# also for --arm 0 to 63, folds 2 to 5 and --destination hepg2
python published/presage_run.py losses --cells raw/replogle_concat.h5ad --work work/presage --out presage.csv
```

One fit took between 36 and 102 seconds on one GPU.

## STATE

| | Source | License |
|---|---|---|
| Code | [arcinstitute/state](https://github.com/arcinstitute/state), commit `4fbfbecd1e6f0e2d151e06fdbf08549d9fbf3ecf` (arc-state 0.10.4) | CC BY-NC-SA 4.0 |
| Cells and STATE embeddings | `replogle_concat.h5ad`, see `data/README.md` | none listed |

The transition model of STATE is trained on all perturbations of the source line and on the cells of the
32 anchors in the new line. The inputs are the STATE embeddings in the released file, and the output is the
expression of 2,000 variable genes. The evaluated fold is the first fold of the ridge adapters (210
perturbations), and the perturbations of the second fold that are not anchors (192) are the validation
set. The anchors are those of the ridge adapters, and the ten shuffles are their first ten stratified
shuffles. A shuffle changes the perturbation labels of the anchor cells in the new line.

Settings. Training runs for 100,000 steps with learning rate 0.001, batch size 64, sets of 64 cells and
seed 42. The checkpoint with the lowest validation loss is used. All settings are in `SETTINGS` in
`state_retraining.py`.

```bash
python published/state_retraining.py split --concat raw/replogle_concat.h5ad --cells work/cells
python published/state_retraining.py prepare --cells work/cells
python published/state_retraining.py train --direction k562_to_rpe1 --run correct
# also for --run shuffle_00 to shuffle_09 and --direction rpe1_to_k562
python published/state_retraining.py score --cells work/cells
```

The commands need the response matrices of `data_preparation/crispri_responses.py`. The output of `score`
is `work/state/losses.csv`.

## Assignments

| File | Keys |
|---|---|
| `tabicl.npz` | `<line>_fold<f>_test`, `<line>_fold<f>_<budget>_anchors` and `<line>_fold<f>_<budget>_shuffles`, where budget is `32` or `quarter` |
| `frangieh.npz` | `anchors`, `test` and `shuffles` |
| `presage.npz` | `fold<f>_anchors`, `fold<f>_validation`, `fold<f>_test`, `fold<f>_<line>_cells` and `fold<f>_<line>_shuffles` |

In a shuffle `s`, anchor `i` receives the response of anchor `s[i]`. For PRESAGE, the cell `cells[i]`
receives the expression of `cells[s[i]]`. Cells are numbered from 0 within their line, in the order of
`replogle_concat.h5ad`.

`tabicl_prepare.py inputs`, `frangieh_tabicl.py prepare` and `presage_run.py assign` regenerate the
content of these files exactly. The files give the assignments without the raw data. `presage_run.py`
reads `presage.npz` by default.
