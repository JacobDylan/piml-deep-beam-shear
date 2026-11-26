#!/usr/bin/env bash
# Reproduce the data files, tallies, calibration, benchmarks, test evaluation, Supplemental Data S1 and figures.
# usage: bash run_all.sh            (all steps; the benchmarks take roughly 30 minutes)
#        bash run_all.sh --skip-benchmarks
set -euo pipefail
cd "$(dirname "$0")"
PY="python3 -I"
SC=scripts
D=data
M=$D/model_files
RES=results
REBUILD=rebuild          # steps 1-4 are written here so they can be compared with the committed files in data/
mkdir -p $REBUILD/model_files $REBUILD/permutation $RES/{tallies/{piml,baseline,permutation},calibration,benchmarks,test_evaluation} figures

echo "== 1-4: dataset, study-grouped split, modeling files, permuted copies (written to $REBUILD/)"
$PY $SC/01_build_dataset.py $D/source/collins_database.xlsx $REBUILD/deep_beam_dataset.xlsx
$PY $SC/02_make_split.py $REBUILD/deep_beam_dataset.xlsx $REBUILD/test_split > /dev/null
$PY $SC/03_export_sets.py $REBUILD/deep_beam_dataset.xlsx $REBUILD/test_split_meta.json $REBUILD/model_files
$PY $SC/04_make_permutations.py $REBUILD/model_files/dev_shear.xlsx $REBUILD/permutation 1 2 4

echo "== 5: equations from the OpenFormula reports (runs/<config>/report.html)"
$PY $SC/05_extract_reports.py runs

echo "== 6: combine and tally terms"
$PY $SC/06_tally_terms.py $RES/tallies/piml \
  S22=runs/S22/final_equations.csv=$M/dev_shear.xlsx=$M/test_shear.xlsx \
  S33=runs/S33/final_equations.csv=$M/dev_shear.xlsx=$M/test_shear.xlsx \
  SF22=runs/SF22/final_equations.csv=$M/dev_shear_flexural.xlsx=$M/test_shear_flexural.xlsx \
  SF33=runs/SF33/final_equations.csv=$M/dev_shear_flexural.xlsx=$M/test_shear_flexural.xlsx > $RES/tallies/piml/log.txt
$PY $SC/06_tally_terms.py $RES/tallies/baseline \
  B22=runs/B22/final_equations.csv=$M/dev_shear.xlsx=$M/test_shear.xlsx \
  B33=runs/B33/final_equations.csv=$M/dev_shear.xlsx=$M/test_shear.xlsx \
  BF22=runs/BF22/final_equations.csv=$M/dev_shear_flexural.xlsx=$M/test_shear_flexural.xlsx \
  BF33=runs/BF33/final_equations.csv=$M/dev_shear_flexural.xlsx=$M/test_shear_flexural.xlsx > $RES/tallies/baseline/log.txt
$PY $SC/06_tally_terms.py $RES/tallies/permutation \
  P1=runs/P1/final_equations.csv=$D/permutation/dev_shear_perm1.xlsx=$M/test_shear.xlsx \
  P2=runs/P2/final_equations.csv=$D/permutation/dev_shear_perm2.xlsx=$M/test_shear.xlsx \
  P3=runs/P3/final_equations.csv=$D/permutation/dev_shear_perm4.xlsx=$M/test_shear.xlsx > $RES/tallies/permutation/log.txt

echo "== 7: coefficient calibration on the development pool"
$PY $SC/07_fit_equation.py $M/dev_shear.xlsx $M/dev_shear_flexural.xlsx $RES/calibration > $RES/calibration/log.txt

if [[ "${1:-}" != "--skip-benchmarks" ]]; then
  echo "== 8: benchmarks in the development pool (repeated study-grouped cross-validation)"
  $PY $SC/08_benchmarks.py $M/dev_shear.xlsx $RES/benchmarks > $RES/benchmarks/log.txt
fi

echo "== 9: single evaluation on the held-out test studies"
$PY $SC/09_test_evaluation.py $M/dev_shear.xlsx $M/test_shear.xlsx $RES/calibration/fit_results.json $RES/test_evaluation > $RES/test_evaluation/log.txt

echo "== 10: Supplemental Data S1"
$PY $SC/10_supplemental_data.py $RES/Supplemental_Data_S1_GEP_term_tallies.xlsx $RES/tallies

echo "== figures"
F=$SC/figures
$PY $F/fig_dataset_flowchart.py figures
$PY $F/fig_r2_data_availability.py $RES/tallies/piml/performance_per_run.csv $RES/tallies/baseline/performance_per_run.csv figures/r2_data_availability.png
$PY $F/fig_ag_distribution.py $D/deep_beam_dataset.xlsx figures
$PY $F/fig_vu_vs_ag.py $D/deep_beam_dataset.xlsx figures
$PY $F/fig_feature_frequency.py $RES/tallies/piml/term_occurrences.csv figures/feature_frequency.png
$PY $F/fig_fit_residuals.py $RES/calibration figures/fit_residuals.png
$PY $F/fig_test_scatter.py $M/test_shear.xlsx $RES/calibration/fit_results.json figures/test_scatter.png > /dev/null
echo "done"
