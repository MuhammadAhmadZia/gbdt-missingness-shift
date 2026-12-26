# Robustness of Native Missing-Value Handling in Boosted Trees under Missingness Shift

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25639377.svg)](https://doi.org/10.5281/zenodo.25639377)

Code, result files and figure scripts for the paper by Muhammad Ahmad Zia, Atif Ikram, Marwan Abu-Zanona, Ali Salem Bin Sama, Mohammed Abual-Rub, Abdulmalik AlJabr and Najla Abdulaziz Almousa.

Gradient-boosted trees accept missing values without imputation. This study tests what happens to that default when the process that produces the gaps changes between training and serving. Seven handling methods are compared on three open health datasets, with a distilled native model as the low-cost alternative to imputation at serving time.

The files in `out/` are the runs reported in the paper. `analyze.py` and `make_tables.py` rebuild every value of Tables 5 to 11 and S1 to S3 from them, so no number is typed by hand.

## Files

| File | What it does |
|---|---|
| `mshift_lib.py` | Data loaders, missingness mechanisms, the handling methods, metrics and timing |
| `run_experiment.py` | The experiments. One CSV per experiment and dataset, one row per seed, condition and method |
| `new_gaps_learners.py` | New gaps in complete features with three learners (Table S4) and the check of a missing age |
| `analyze.py` | Summaries, paired differences, the breaking rule and the alarms, written to `out/tables` |
| `make_tables.py` | The paper tables as Markdown, `out/tables/paper_tables.md` |
| `make_figures.py` | Figures 1 and 3 to 7 |
| `make_method_figure.py` | Figure 2, the method diagram |
| `colab_run_all.ipynb` | The same pipeline as a Colab notebook that saves everything to Google Drive |
| `run_all.sh` | The whole study in one command |
| `pilot/` | The two pilot scripts. `check_breaking_point.py` states the decision rule that was fixed before the full experiment |
| `out/` | Raw runs, tables and figures (600 dpi PNG and PDF) |

## Which file holds which table

| Paper | Raw runs in `out/` |
|---|---|
| Tables 5 to 8, Figs. 3 to 5 | `dose_*.csv` |
| Table 9, Fig. 6 | `real_*.csv` |
| Table 10, Fig. 6 | `unit_icu.csv` |
| Table 11, Fig. 7 | `latency_*.csv` |
| Table S1 | `library_*.csv` |
| Table S2 | `sens_*.csv` |
| Table S3 | `ablation_*.csv` |
| Table S4 | `newgaps_*.csv` |
| New gaps without the masked copy | `extra_new_gaps/real_*.csv` |

The missingness patterns in Fig. 1 are computed from the NHANES I data.

## Run it

```bash
pip install -r requirements.txt
bash run_all.sh
```

The stored results are in `out/`, and finished seeds are skipped. To run the study from scratch, write to a new folder: `bash run_all.sh out_new`. A run that stops continues with the same command.

To rebuild only the tables and figures:

```bash
python analyze.py --out out
python make_tables.py --out out
python make_figures.py --out out --data data
python make_method_figure.py --out out
```

Run the `latency` experiment alone, with nothing else on the machine, and read serving times as ratios between methods. The reported run used Python 3.13.18 on a two-core Intel Xeon 2.1 GHz virtual machine.

## Data

The data are not stored here. The loaders download them on first use, and none needs a login.

| Dataset | Source | Licence |
|---|---|---|
| NHANES I mortality | [SHAP repository](https://github.com/shap/shap) | MIT (repository) |
| PhysioNet Challenge 2012 | [PhysioNet](https://physionet.org/content/challenge-2012/1.0.0/) | ODC-By 1.0 |
| Diabetes 130-US hospitals | [UCI, dataset 296](https://doi.org/10.24432/C5230J) | CC BY 4.0 |

## Funding

This work has been funded by the Deanship of Scientific Research in King Faisal University with Grant Number KFU267445.

## Citation

Please cite the paper and this archive: https://doi.org/10.5281/zenodo.25639377 (all versions). `CITATION.cff` has the details.

## Maintainer

Maintained by **Muhammad Ahmad Zia**, lecturer in Computer Science at The University of Lahore, who works on sustainable AI and the inference side of machine learning. More at [ahmadzia.com](https://ahmadzia.com). Questions about the results are welcome through the repository issues.

## Licence

MIT, see `LICENSE`.
