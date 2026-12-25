# Robustness of Native Missing-Value Handling in Boosted Trees under Missingness Shift

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25639377.svg)](https://doi.org/10.5281/zenodo.25639377)

Code, results and figure scripts for the paper by Muhammad Ahmad Zia, Atif Ikram, Marwan Abu-Zanona, Ali Salem Bin Sama, Mohammed Abual-Rub, Abdulmalik AlJabr and Najla Abdulaziz Almousa.

Gradient-boosted trees accept missing values without imputation. This study tests what happens to that default when the process that produces the gaps changes between training and serving. Seven handling methods are compared on three open health datasets, with a distilled native model as the low-cost alternative to imputation at serving time.

## What the results here are

The code follows the Methods section of the paper, and the files in `results/` come from a complete re-run of the experiments with it. They are not the run that produced the numbers printed in the paper, so small differences are expected. `results/comparison_with_paper.csv` sets all 706 printed values of Tables 5 to 11 beside the values of this repository.

| Paper table | Mean values compared | Median difference | Largest difference |
|---|---|---|---|
| 5, dose response (Brier points) | 108 | 0.4 | 7.2, iterative against native at the strongest link |
| 6, discrimination and calibration | 81 | 0.001 | 0.017 |
| 7, value-linked missingness (Brier points) | 63 | 0.2 | 1.2 |
| 9, datasets' own missingness (Brier points) | 72 | 0.1 | 0.9 |
| 10, held-out ICU units (Brier points) | 32 | 0.2 | 0.8 |

Three results sit close to a threshold and move in the re-run:

- By the paper's decision rule, 18 of the 24 outcome-linked configurations break here and 20 in the paper. The breaking point comes one ratio later on NHANES I (0.8) and on the ICU dataset (0.7).
- The missingness dividend and pattern informativeness rank the breaking configurations equally well here (area under the curve 0.83 for both, against 0.90 and 0.81 in the paper).
- With XGBoost and scikit-learn the distilled model stays within 3.5 Brier points of iterative imputation under full observation here (NHANES I, ratio 0.3), and within 3 in the paper.

Serving times (Table 11) depend on the machine. Read them as ratios between methods.

## Layout

| Path | Content |
|---|---|
| `src/dose_response.py` | Induced missingness: Tables 5 to 8, Figs. 1, 3, 4, 5 and 7 |
| `src/other_experiments.py` | Datasets' own missingness, held-out ICU units, other learners, sensitivity, training-time variants, serving time: Tables 9 to 11 and S1 to S3 |
| `src/new_gaps_other_learners.py` | New gaps with three learners: Table S4 |
| `src/make_tables.py` | Summary tables and the comparison with the printed values |
| `src/make_figures.py` | Figures. Fig. 6 and the serving times in Fig. 7 use the values printed in the paper |
| `results/` | One row per seed, method and condition |
| `results/tables/` | The tables with 95% intervals |
| `figures/` | Figures as 600 dpi PNG and vector PDF. Fig. 2 is a drawing |

## Run it

Python 3.13 on a two-core machine; the whole study takes about one hour.

```bash
pip install -r requirements.txt
bash run_all.sh
```

To rebuild only the tables and figures from the stored results:

```bash
python src/make_tables.py
python src/make_figures.py
```

## Data

The data are not stored here. The scripts download them on first use, and none needs a login.

| Dataset | Source | Licence |
|---|---|---|
| NHANES I mortality | [SHAP repository](https://github.com/shap/shap) | MIT (repository) |
| PhysioNet Challenge 2012 | [PhysioNet](https://physionet.org/content/challenge-2012/1.0.0/) | ODC-By 1.0 |
| Diabetes 130-US hospitals | [UCI, dataset 296](https://doi.org/10.24432/C5230J) | CC BY 4.0 |

In the Diabetes data the admission types coded as not available, null or not mapped are treated as missing, which gives the 21 features and 18.0% missing cells of Table 1. `results/fig1_patterns.csv` holds only the missing or observed pattern of 44 rows, not their values.

## Funding

This work has been funded by the Deanship of Scientific Research in King Faisal University with Grant Number KFU267445.

## Citation

Please cite the paper and this archive: https://doi.org/10.5281/zenodo.25639377 (all versions). `CITATION.cff` has the details.

## Maintainer

Maintained by **Muhammad Ahmad Zia**, lecturer in Computer Science at The University of Lahore, who works on sustainable AI and the inference side of machine learning. More at [ahmadzia.com](https://ahmadzia.com). Questions about the results are welcome through the repository issues.

## Licence

MIT, see `LICENSE`.
