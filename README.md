# Physics-informed GEP for deep-beam shear: data and analysis

Data, run records and analysis scripts for

> Murphy, J. D., and S. German Paal. "Interpretable Physics Informed Machine Learning for Deep Concrete Beam Shear Feature Interaction Discovery." *Journal of Structural Engineering* (under review, manuscript STENG-17333).

The genetic expression programming (GEP) software used for every run, **OpenFormula v1.0.1**, is published separately on DesignSafe (project PRJ-6562, <https://doi.org/10.17603/ds2-5qmh-2f34>), with source code at <https://github.com/JacobDylan/OpenFormula/releases/tag/v1.0.1>. This repository holds everything else needed to check or reproduce the results in the paper, together with the paper's Supplemental Materials (`supplemental/Supplemental_Materials.pdf`: Tables S1–S9 and Fig. S1) and Supplemental Data S1 (`results/Supplemental_Data_S1_GEP_term_tallies.xlsx`), which are hosted here in accordance with ASCE's policy on supplemental materials.

## Contents

```
data/
  source/collins_database.xlsx      source database (Collins et al. 2008; 1,849 beams without stirrups)
  deep_beam_dataset.xlsx            cleaned deep-beam dataset (604 beams, a/d < 2.5) with study, load type,
                                    failure mode, development/test assignment, filtering counts,
                                    per-study summary and Table 1 statistics
  test_split.json                   the 22 held-out test studies and how they were chosen
  model_files/                      single-sheet files used for model development and evaluation
    dev_shear.xlsx                  development pool, shear failures (438 specimens, 37 studies)
    dev_shear_flexural.xlsx         development pool incl. flexural failures (495)
    test_shear.xlsx                 held-out test studies, shear failures (108 specimens, 22 studies)
    test_shear_flexural.xlsx        held-out test studies incl. flexural failures (109)
  permutation/                      development pool with Vu randomly permuted (permutation benchmark)
runs/<config>/
  report.html                       OpenFormula report of the 77 runs (hyperparameters, data levels, seeds,
                                    every equation and its metrics)
  final_equations.csv               best equation of each run, extracted from the report
scripts/                            numbered in the order they are run (see run_all.sh)
results/                            outputs of the scripts, as reported in the paper
                                    (includes Supplemental Data S1)
supplemental/
  Supplemental_Materials.pdf        Supplemental Materials of the paper (Tables S1–S9, Fig. S1)
  supplement.tex, FigS1.pdf         LaTeX source of the Supplemental Materials
run_all.sh                          reproduces data/, results/ and the figures
```

### Run configurations

Each configuration is 77 runs: 7 data-availability levels (2.5, 5, 10, 20, 40, 60 and 80% of the development pool) × 11 random seeds (0–10). All runs use 750 generations, a population of 100, tournament size 5, 3 elites, operators + − × ÷ (protected division) and unscaled inputs; the remaining settings are recorded in each report.

| Folder | Model | Head length / genes | Development data | Injected physics |
|---|---|---|---|---|
| `S22`, `S33` | PIML-GEP | 2/2, 3/3 | `dev_shear.xlsx` | ACI 318-19 V_c |
| `SF22`, `SF33` | PIML-GEP | 2/2, 3/3 | `dev_shear_flexural.xlsx` | ACI 318-19 V_c |
| `B22`, `B33` | Baseline GEP | 2/2, 3/3 | `dev_shear.xlsx` | none |
| `BF22`, `BF33` | Baseline GEP | 2/2, 3/3 | `dev_shear_flexural.xlsx` | none |
| `P1`, `P2`, `P3` | PIML-GEP (permutation benchmark) | 2/2 | `dev_shear_perm1`, `perm2`, `perm4.xlsx` | ACI 318-19 V_c |

The injected term is V_c = 0.17 √f'c b_w d (N, MPa, mm), and the fitness is the mean absolute error of V_c + GEP expression against the measured V_u. The permuted copies use seeds 20261123, 20261124 and 20261126 (`scripts/04_make_permutations.py`); test-set metrics in the permutation reports are not meaningful and are not used.

## Where each result comes from

| Paper | Source |
|---|---|
| Table 1, Fig. 1 | `data/deep_beam_dataset.xlsx` (sheets `table1`, `filtering`); `scripts/01_build_dataset.py` |
| Supplemental Tables S1 and S3 (studies and split balance) | `data/deep_beam_dataset.xlsx` (sheets `studies`, `split_balance`); `scripts/02_make_split.py` |
| Table 2, Supplemental Table S2 (GEP settings and genetic operators) | `runs/*/report.html` |
| Figs. 1–8, Supplemental Fig. S1 | `scripts/figures/make_figures.py` (all figures, at print size; Figs. 2–3 are schematic diagrams) |
| Fig. 4 | `results/tallies/{piml,baseline}/performance_per_run.csv` |
| Tables 3 and 4; Supplemental Tables S6 and S9; Fig. 6; Supplemental Data S1 | `results/tallies/`; `scripts/06_tally_terms.py`, `scripts/10_supplemental_data.py` |
| Fig. 5, Supplemental Table S8 (aggregate size and sensitivity of the aggregate-size term) | `results/aggregate_sensitivity/`; `scripts/11_aggregate_sensitivity.py`; `scripts/figures/make_figures.py` |
| Table 5, Fig. 7 (calibration) | `results/calibration/`; `scripts/07_fit_equation.py` |
| Table 6; Supplemental Tables S4 and S5 (benchmarks) | `results/benchmarks/`; `scripts/08_benchmarks.py` |
| Table 7, Fig. 8 (held-out test studies) | `results/test_evaluation/`; `scripts/09_test_evaluation.py` |

Figures 2 and 3 are schematic diagrams; `make_figures.py` draws them but they contain no data.

## Reproducing

```bash
pip install -r requirements.txt
bash run_all.sh                    # about 40 minutes; add --skip-benchmarks to skip step 8 (about 30 of them)
```

`run_all.sh` rebuilds the dataset, split, modeling files and permuted copies into `rebuild/` so that they can be compared with the committed files in `data/`; they match, except that `data/deep_beam_dataset.xlsx` also carries a `Split` column (Development/Test) taken from `test_split.json`. It then extracts the equations from the reports and regenerates everything in `results/` and the figures in `figures/`. The GEP runs themselves are not repeated; to repeat them, run OpenFormula v1.0.1 with the settings in each report.

The scripts were run with Python 3.13 and the package versions in `requirements.txt`. Random seeds are fixed throughout, so the results are identical with these versions; other versions of scikit-learn may give slightly different benchmark values.

## Variables

| Column | Meaning | Unit |
|---|---|---|
| `Study_ID` | source-study identifier (database `Ref`); the group label for every split | – |
| `bw`, `b` | web width, flange width | mm |
| `h`, `d` | overall height, effective depth | mm |
| `a:M/V`, `a:STM` | shear span, as M/V and for strut-and-tie analysis | mm |
| `a/d` | shear span-to-depth ratio | – |
| `Bear` | bearing length | mm |
| `pw` | longitudinal reinforcement ratio | % |
| `fc` | concrete compressive strength | MPa |
| `ag` | maximum aggregate size | mm |
| `fy` | yield strength of longitudinal reinforcement | MPa |
| `Vu` | measured shear strength | kN |

## Source data

The deep-beam dataset is derived from the shear database of Collins, M. P., Bentz, E. C., and Sherwood, E. G. (2008), "Where is shear reinforcement required? Review of research results and design procedures," *ACI Structural Journal*, 105(5), 590–600. Please cite that work when using the data. The cleaning and filtering steps are recorded in `scripts/01_build_dataset.py` and in the `README` and `filtering` sheets of `data/deep_beam_dataset.xlsx`.

## License

Code: BSD 3-Clause License (`LICENSE`). Data and results: Creative Commons Attribution 4.0 (CC BY 4.0), with the source database credited as above.

## Acknowledgment

This material is based upon work supported by the National Science Foundation under CAREER Award No. 1944301.
