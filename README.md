# Pathology-preserving channel-level EEG artifact rejection

This repository contains the experiment code for the following manuscript:

> Bimantara D. D., Sunaryono D., Amaliah B. *Pathology-preserving channel-level artifact rejection for clinical scalp
> EEG through joint training on corpora with heterogeneous labels.* Submitted to Biomedical Signal Processing and
> Control.

The detector scores each one-second segment of each bipolar channel ("channel unit"). It is trained jointly on three
corpora with different label vocabularies: the TUH EEG Artifact Corpus (TUAR), the TUH EEG Events Corpus (TUEV), and
the PhysioMotion Artifact dataset. Epileptiform activity serves as a negative for the artifact output and as a
positive for a pathology output. A pathology-aware score then combines the two outputs as
`s_w = p_ANY * (1 - p_PATH)^w`.

The repository holds the code of the experiments (data preparation, training, evaluation, and statistics), the
patient-level partitions, and the aggregated result files behind the reported numbers. It contains no EEG data and no
trained models.

## Data

| Corpus | Version | Access |
|---|---|---|
| TUH EEG Artifact Corpus (TUAR) | v3.0.1 | On request from the Neural Engineering Data Consortium (NEDC), Temple University, after a signed data use agreement |
| TUH EEG Events Corpus (TUEV) | v2.0.0 | NEDC, same agreement |
| PhysioMotion Artifact | OpenNeuro ds006386, v1.0.1 | Open access |
| vEpiSet (external test only) | Figshare doi:10.6084/m9.figshare.28069568, v2 | Open access; `20_vepiset_cache.py` reads the MAT files of the Figshare archive |

The TUH corpora may not be redistributed. Please request them from the NEDC
(https://isip.piconepress.com/projects/nedc/html/tuh_eeg/) and cite the corpora you use:

- **TUAR:** G. Buckwalter et al., "Recent Advances in the TUH EEG Corpus: Improving the Interrater Agreement for
  Artifacts and Epileptiform Events," IEEE SPMB, 2021, doi:10.1109/SPMB52430.2021.9672302; A. Hamid et al., "The
  Temple University Artifact Corpus: An Annotated Corpus of EEG Artifacts," IEEE SPMB, 2020,
  doi:10.1109/SPMB50085.2020.9353647.
- **TUEV:** A. Harati et al., "Improved EEG Event Classification Using Differential Energy," IEEE SPMB, 2015,
  doi:10.1109/SPMB.2015.7405421.
- **TUH EEG Corpus (parent of both):** I. Obeid and J. Picone, "The Temple University Hospital EEG Data Corpus,"
  Frontiers in Neuroscience 10:196, 2016, doi:10.3389/fnins.2016.00196.
- **PhysioMotion Artifact:** J. Yu and A. He, OpenNeuro ds006386, version 1.0.1,
  doi:10.18112/openneuro.ds006386.v1.0.1.
- **vEpiSet:** N. Lin et al., "An EEG dataset for interictal epileptiform discharge with spatial distribution
  information," Scientific Data 12:229, 2025, doi:10.1038/s41597-025-04572-1.

The scripts expect the following layout, with this repository as one folder
next to the data:

```
<ROOT>/
  edf/                     TUAR v3.0.1 (EDF files and the *.csv / *_seiz.csv annotations)
  TUEV/Train/...           TUEV v2.0.0 training set (EDF + .rec)
  TUEV/Eval/...            TUEV v2.0.0 evaluation set (EDF + .rec)
  <this repository>/       scripts
```

PhysioMotion is read from `<ROOT>/../../../ds006386` by default. You can set the environment variable
`PHYSIOMOTION_DIR` to point to another location.

## Environment

Python 3.11.9 with the packages in `requirements.txt` (PyTorch 2.5.1 with CUDA 12.1 was used). All training ran on
one NVIDIA GeForce RTX 3060 GPU under Windows 11.

```
python -m venv venv
venv\Scripts\activate            # Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
```

## Patient-level partitions

`splits/splits_5fold.csv` lists every recording with its corpus, patient or subject, and its role in each of the five
folds (`train`, `val`, `test`, `unused`). The same table is produced by `partition.py` with seed 42.

- **TUAR:** patients are assigned to five folds; one in seven training patients forms the validation set.
- **TUEV:** the official evaluation partition is the test set, and 15% of the training patients form the validation
  set. Three recordings of patients who also appear in TUAR are unused.
- **PhysioMotion:** subjects are split once into 17 training, 3 validation, and 10 test subjects.

## Pipeline

Run the scripts from the repository folder in this order.

| Step | Script | Output |
|---|---|---|
| 1 | `01_inventory.py` | inventory of the three corpora (`results/inventory.txt`) |
| 2 | `02_build_cache.py` | 20 TCP derivations at 250 Hz with channel labels (`cache/{tuar,tuev,pm}.h5`) |
| 3 | `03_energy_baselines.py` | training-free energy baselines (`results/energy_baselines.csv`) |
| 4 | `04_train_detector.py` | trained detectors and test predictions (`runs/<config>_fold<k>_run<r>/`) |
| 5 | `05_train_lightgbm.py` | LightGBM comparator (`runs_lgbm/`) |
| 6 | `06_pathology_aware_score.py` | pathology-aware score with `w` chosen on validation data |
| 7 | `07_summary_fold1.py`, `08_summary_cv.py`, `09_patient_level_tests.py`, `10_w_rules.py`, `11_event_rejection.py`, `12_summary_architectures.py` | channel-level and event-level summaries and tests |
| 8 | `13_tradeoff_w.py`, `14_event_bootstrap.py`, `15_validation_threshold.py`, `16_joint_vs_energy.py`, `17_hierarchical_bootstrap.py`, `18_specificity.py`, `19_validation_recall.py` | trade-off over `w`, patient and hierarchical bootstrap, validation threshold, comparison with the energy baseline, specificity, validation recall |
| 9 | `20_vepiset_cache.py`, `21_vepiset_external.py` | external test on vEpiSet (`cache/vepi.h5`, `results/vepiset_*`) |
| 10 | `22_partial_label_ablation.py`, `23_overlap_counts.py`, `24_overlap_sensitivity_tuar.py`, `25_per_class_ci.py`, `26_seed_variation.py` | ablation of the partial-label term, overlap rules, per-class intervals, variation between training runs |
| 11 | `27_peh2022_train.py`, `28_peh2022_tuev.py`, `29_peh2022_vepiset.py` | published detector of Peh et al. (2022), re-implemented and trained on TUAR (`runs_peh/`), and its comparison with the joint detectors on TUEV and vEpiSet (`results/peh_*`) |
| 12 | `30_inference_time.py` | inference time of the five deep learning networks (`results/inference_time.csv`) |

`common.py` holds the label harmonization and shared functions, and `partition.py` the partitions.

### Training runs (step 4)

Each configuration is set by the training corpora (`--train`), the use of pathology (`--path neg` or `none`), the
architecture (`--arch cnn|main|eegnet|shallow|conformer`; `cnn` is the reference architecture of the manuscript and
`main`, the default, the CNN-transformer network), the fold, and the run. Run `r` uses the random seed 42 + 1000 r (run 1: 1042). `--partial mask` trains without the
partial-label term (untyped TUEV artifacts keep masked family targets).

```
# detector trained on TUAR only, and the joint detector, for each architecture and fold
python 04_train_detector.py --train tuar --path none --arch cnn --fold 1 --run 1
python 04_train_detector.py --train tuar,tuev,pm --path neg --arch cnn --fold 1 --run 1

# training-corpus ablation of the CNN (folds 1 to 5, run 1, as in Table 4)
python 04_train_detector.py --train tuar --path neg --arch cnn --fold 1 --run 1
python 04_train_detector.py --train tuar,pm --path neg --arch cnn --fold 1 --run 1
python 04_train_detector.py --train tuar,tuev --path none --arch cnn --fold 1 --run 1
python 04_train_detector.py --train tuar,tuev --path neg --arch cnn --fold 1 --run 1
python 04_train_detector.py --train tuev,pm --path neg --arch cnn --fold 1 --run 1

# ablation of the partial-label term (folds 1 to 5, run 1)
python 04_train_detector.py --train tuar,tuev,pm --path neg --partial mask --arch cnn --fold 1 --run 1

# further training runs of the reference CNN (folds 1 to 5, runs 2 and 3)
python 04_train_detector.py --train tuar,tuev,pm --path neg --arch cnn --fold 1 --run 2
python 04_train_detector.py --train tuar --path none --arch cnn --fold 1 --run 2

# LightGBM comparator
python 05_train_lightgbm.py --train tuar --path none --fold 1
python 05_train_lightgbm.py --train tuar,tuev,pm --path neg --fold 1
```

`--smoke` runs a short check of one configuration.

### Published comparator (step 11)

`27_peh2022_train.py` is a re-implementation of the channel-level CNN-transformer of W. Y. Peh, Y. Yao, and J. Dauwels
(EMBC 2022, doi:10.1109/EMBC48229.2022.9871916), not the original code of these authors. The header of the script lists the settings taken from the publication
and the choices that the publication does not state. The script needs the CNN runs of step 4 and
`results/architectures_per_fold.csv` of step 7.

```
python 27_peh2022_train.py --fold 1      # folds 1 to 5
python 28_peh2022_tuev.py                # after all five folds
python 29_peh2022_vepiset.py             # after all five folds and step 9
```

## Result files and the manuscript

`results/` holds the aggregated results of the reported experiments. The numbers of the manuscript are taken from
these files.

| Manuscript item | Result file | Script |
|---|---|---|
| Table 2, Fig. 5 (channel level per architecture); Tables S1, S5 | `architectures_per_fold.csv`, `architectures_summary.txt` | `12_summary_architectures.py` |
| Table 3, Fig. 6 (event level, patient bootstrap) | `event_bootstrap.csv` | `14_event_bootstrap.py` |
| Table 3 (hierarchical bootstrap), Table S2 (other sensitivities) | `event_hierarchical_alpha.csv` | `17_hierarchical_bootstrap.py` |
| Table S2 (validation threshold), Table S3 (per discharge class) | `validation_threshold*.csv`, `event_per_class.csv` | `15_validation_threshold.py` |
| Table S3 (patients and 95% CIs per discharge class) | `event_per_class_ci.csv` | `25_per_class_ci.py` |
| Table 4 (training-corpus ablation), choice of `w` | `pathology_aware_score_per_run.csv` | `06_pathology_aware_score.py` |
| Table 4 and Section 3.5 (partial-label ablation); Supplementary Section S2 | `partial_label_ablation*.csv` | `22_partial_label_ablation.py` |
| Table 5, Table S6, Section 3.7 and Supplementary Section S3 (vEpiSet) | `vepiset_external.csv`, `vepiset_per_fold.csv`, `vepiset_per_region.csv`, `vepiset_events.*` | `21_vepiset_external.py` |
| Fig. 7 and Section 3.4 (trade-off over `w`, fixed `w`) | `tradeoff_w.csv` | `13_tradeoff_w.py` |
| Section 3.6 (joint detectors against the energy baseline) | `joint_vs_energy_channel.csv`, `energy_baselines.csv` | `16_joint_vs_energy.py`, `03_energy_baselines.py` |
| Table S4 (specificity on clean EEG) | `specificity_per_fold.csv` | `18_specificity.py` |
| Supplementary Section S1 (units affected by the overlap rules) | `overlap_rules.csv` | `23_overlap_counts.py` |
| Supplementary Section S2 (level of artifact sensitivity) | `validation_recall_f1.csv` | `19_validation_recall.py` |
| Supplementary Section S2 (overlap rule on TUAR) | `overlap_sensitivity_tuar.*` | `24_overlap_sensitivity_tuar.py` |
| Supplementary Section S2 (variation between training runs) | `seed_variation*.csv` | `26_seed_variation.py` |
| Section 3.6, Table S7, Supplementary Section S4 (published detector on TUEV) | `peh_tuev.csv`, `peh_fold*_run1.csv` | `28_peh2022_tuev.py`, `27_peh2022_train.py` |
| Section 3.7, Table S8, Supplementary Section S4 (published detector on vEpiSet) | `peh_vepiset.csv` | `29_peh2022_vepiset.py` |
| Section 3.2 and Supplementary Section S1 (inference time) | `inference_time.csv` | `30_inference_time.py` |

The remaining files (`summary_fold1.*`, `cv_per_fold.csv`, `cv_summary.txt`, `cv_test.csv`, `patient_level_tests*.*`, `cv_w_*.csv`,
`event_rejection.*`, `pathology_aware_score.csv`, `pathology_aware_score_summary.csv`, `inventory.txt`) are intermediate
summaries and checks of steps 1 to 7.


## License

MIT License (see `LICENSE`).
