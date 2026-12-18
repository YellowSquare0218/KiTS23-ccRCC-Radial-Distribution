# KiTS23 | Radial distribution of low CT attenuation in clear cell renal cell carcinoma

Research source code, version 1.0

This repository provides training, cross-validation and holdout testing code for models of pathologic necrosis in 271 patients with solitary clear cell renal cell carcinoma. The development cohort comprises 190 patients with three annotations per tumor. The holdout cohort comprises 81 patients assessed with official aggregate masks. Both cohorts are from KiTS23.

## Inputs

Obtain KiTS23 independently under the applicable terms. Use a local ZIP with the original files and hierarchy below. Preserve the original order and line formatting of kits23.json. Keep the hidden supplementary instance files when creating an archive.

    KiTS23/dataset/kits23.json
    KiTS23/dataset/<case_id>/imaging.nii.gz
    KiTS23/dataset/<case_id>/segmentation.nii.gz
    KiTS23/dataset/<case_id>/instances/...

The release contains code and analysis settings only. Generated work directories include cropped CT volumes, masks, clinical variables and patient-level predictions. Keep them private and separate from the source tree.

## Environment and use

Use Python 3.11 with the analysis packages listed in requirements.txt. The modeling environment used Python 3.11.14. For radiomics extraction, the recorded versions were PyRadiomics 3.0.1, SimpleITK 2.5.3 and NumPy 2.4.1. Use a separate interpreter with these packages plus SciPy, pandas, nibabel and imagecodecs for that step.

Run from the source directory. To check syntax and configuration without accessing any data, run

    python run.py --check

To check the archive member names as well, run

    python run.py --check --archive "/path/to/KiTS23.zip"

For a local training and evaluation run, supply a new work directory outside this folder. The run copies the analysis scripts and settings into that directory and stops on a failed check. Image extraction and nested cross-validation can take substantial time and disk space.

    python run.py --archive "/path/to/KiTS23.zip" --work "/path/to/new-run" --radiomics-python "/path/to/radiomics/python"

The radiomics interpreter defaults to the main interpreter if omitted.

## Analysis order

| Source | Purpose |
| --- | --- |
| kits_qc.py | Cohort selection, image grid and mask checks |
| gate1_input.py, gate1_features.py | Development CT crops, mask processing and feature extraction |
| gate2/ | Model development and repeated stratified cross-validation |
| gate25/ | Cross-validation of reduced models, subgroups and preprocessing controls |
| protocol_v1/ | Official-mask agreement check, training, model freezing and holdout testing |
| benchmark_m3/ | Radiomics feature extraction, nested cross-validation, training and holdout testing |

The primary analysis uses native spacing, a 3D Euclidean distance transform greater than 2 mm and CT values of at least 0 HU. The low-attenuation region includes all voxels at or below the linearly interpolated 20th percentile, including ties. R divides the mean distance of these voxels from the retained tumor centroid by the mean distance of all retained tumor voxels from that centroid. Patient-level development features are medians across annotations.

The three original JSON files document the Gate 2 analysis, primary protocol and radiomics comparison. This package ends with holdout evaluation. The pooled analysis described in the original protocol is outside its scope. The original development ID and feature digests are retained. The feature digest is byte-sensitive to software and numerical differences. If verification fails, check the data release, software versions and generated features before proceeding. Keep Python assertions enabled. The runner generates new file manifests for each reproduction and checks the frozen inputs before evaluation.

Local file I/O replaces the original remote transfer steps. The multiprocessing setup explicitly initializes development arrays for systems that spawn workers. The runner performs no network transfers.
