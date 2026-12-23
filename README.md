# Bearing Fault Detection and Degradation-Stage Classification

This project explores vibration-based classification of four bearing-condition groups using eight-channel time-series recordings. The notebook reconstructs the merged CSV files from split CSV parts, examines the signals, extracts time- and frequency-domain information, and compares a multi-channel STFT-based 2D Convolutional Neural Network (CNN) with a handcrafted-feature Random Forest baseline.

The work is an experimental analysis and model-development project. The notebook does not implement a deployed or safety-certified condition-monitoring system.

## Project overview

The main classification task uses four groups. These names and meanings follow the labels used in the notebook:

| Class | Notebook interpretation | Recordings available | Recordings used by the classifier |
|---|---|---:|---:|
| Quad 1 (Q1) | Healthy | 500 | 500 |
| Quad 2 (Q2) | Early degradation | 500 | 500 |
| Quad 3 (Q3) | Mid degradation | 500 | 500 |
| Quad 4 (Q4) | Fault | 655 | 500 |

To balance the classes, the notebook selects the first 500 recordings from Quad 4 (`quad4_data[:500]`). The remaining 155 Quad 4 recordings are not used in the reported four-class model experiments.

## Dataset format

The notebook expects four merged CSV files:

- `quad1_full.csv`
- `quad2_full.csv`
- `quad3_full.csv`
- `quad4_full.csv`

Each CSV contains ten columns:

| Column | Description |
|---|---|
| `file_index` | Identifies the recording to which a row belongs. |
| `sample_index` | Sample position within that recording. |
| `ch1`–`ch8` | Eight vibration-signal channels. |

Each recording contains 20,480 samples per channel. The modelling code uses a sampling frequency of 20,000 Hz (20 kHz), corresponding to approximately 1.024 seconds per recording. The notebook converts each CSV into a NumPy array with the shape:

```text
(number_of_recordings, 20480, 8)
```

The observed shapes are:

| Dataset | CSV rows | Recordings | Array shape |
|---|---:|---:|---|
| Quad 1 | 10,240,000 | 500 | `(500, 20480, 8)` |
| Quad 2 | 10,240,000 | 500 | `(500, 20480, 8)` |
| Quad 3 | 10,240,000 | 500 | `(500, 20480, 8)` |
| Quad 4 | 13,414,400 | 655 | `(655, 20480, 8)` |

### Dataset preparation performed in the notebook

When the split CSV parts are available, the notebook can rebuild each merged CSV by:

1. Finding files named like `quad1_part1.csv`, `quad1_part2.csv`, and so on.
2. Sorting the part files by their numeric part number.
3. Concatenating the parts.
4. Sorting the resulting rows by `file_index` and `sample_index`.
5. Saving the merged result as `quadX_full.csv`.

The notebook then groups rows by `file_index`, orders samples by `sample_index`, and stacks the eight channels into a three-dimensional array. In this project, “cleaned” primarily refers to reconstructing, combining, and ordering the recordings. The notebook does not show a general missing-value imputation, denoising, or outlier-removal pipeline for the raw measurements.

### Dataset source and attribution

This project is based on the **IMS Bearing Dataset**, which the NASA dataset record identifies as being provided by the Center for Intelligent Maintenance Systems (IMS), University of Cincinnati. The NASA record and the NASA Prognostics Center of Excellence repository provide the original dataset provenance and download information:

- **NASA Open Data Portal:** [IMS Bearings](https://data.nasa.gov/dataset/ims-bearings)
- **NASA Prognostics Data Repository:** [Bearing Data Set information and download](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/)
- **Kaggle copy used for this project:** [Add the exact Kaggle dataset URL here](YOUR_KAGGLE_DATASET_URL)

The Kaggle page is a distribution copy or mirror; it should not replace attribution to the original IMS dataset providers. Before publishing any copy of the raw or processed data, check the terms attached to the exact Kaggle upload and the applicable terms for the original data. This repository therefore links to the source rather than including the approximately 20 GB of cleaned CSV files.

**Suggested dataset citation** (as listed by the NASA Prognostics Data Repository):

> J. Lee, H. Qiu, G. Yu, J. Lin, and Rexnord Technical Services (2007). “Bearing Data Set,” IMS, University of Cincinnati, NASA Prognostics Data Repository, NASA Ames Research Center, Moffett Field, CA.

When using the dataset in a report, paper, or project, acknowledge both the NASA Prognostics Data Repository and the IMS data providers. See the [NASA repository page](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/) for the repository's acknowledgement guidance.

## Methodology

### 1. Signal exploration

The notebook compares vibration waveforms from the four groups and includes:

- waveform plots at different sample ranges;
- healthy-versus-fault signal comparisons;
- amplitude histograms and kernel-density estimates;
- normal Q-Q plots;
- per-recording peak, minimum, and maximum calculations; and
- average-amplitude and peak-trend plots across the groups.

Several exploratory comparisons use channel 5. In Python, this is selected with index `4` because array indexing starts at zero.

### 2. Multi-channel STFT and 2D CNN

The main deep-learning experiment uses all eight channels. Each recording is divided into windows and each channel window is converted into a Short-Time Fourier Transform (STFT) magnitude representation. The magnitude is transformed with `log1p`, and the eight channel spectrograms are stacked as the input channels of a 2D CNN.

The configuration used for the reported multi-channel experiment is:

| Setting | Value |
|---|---:|
| Sampling frequency | 20,000 Hz |
| Window size | 1,024 samples |
| Window step | 512 samples |
| STFT `nperseg` | 256 |
| STFT `noverlap` | 128 |
| Input channels | 8 |
| Number of classes | 4 |
| Training epochs | 10 |
| Batch size | 4 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Random state for file split | 42 |

The split is performed at the **recording/file level** separately for each group, with 80% of recordings used for training and 20% for testing. This keeps windows from the same recording together rather than allowing windows from one recording to appear in both sets. The notebook checks that the recording indices do not overlap.

With 500 recordings per class after balancing, the resulting window datasets contain 62,400 training windows and 15,600 testing windows (3,900 test windows per class).

### 3. Handcrafted features and Random Forest baseline

A second approach extracts 16 features from channel 5 (array index `4`) for each recording. The features include:

- **Time-domain:** mean, standard deviation, RMS, maximum, minimum, absolute peak, peak-to-peak value, skewness, kurtosis, crest factor, and shape factor.
- **Frequency-domain:** mean, standard deviation, and maximum FFT magnitude, dominant frequency, and spectral entropy derived from the power spectral density.

A Random Forest classifier is trained on these features. The later file-level experiment uses an 80/20 split within each group and reports its results alongside the multi-channel CNN.

## Visual results

The figures below are exported from the saved outputs in `project.ipynb`. They show representative signal analysis, the multi-channel time-frequency representation, and the recorded model evaluation results. These are the notebook's saved outputs; they are not newly generated or independently reproduced figures.

### Signal exploration

**Vibration waveforms across the four groups**

![Vibration waveforms across Q1, Q2, Q3, and Q4](images/signal_waveforms_by_class.png)

**Healthy-versus-fault signal comparison**

![Healthy Q1 versus fault Q4 vibration signal](images/healthy_vs_fault_signal.png)

### Multi-channel time-frequency representation

The following figure shows the STFT magnitude representation for all eight vibration channels in an example window.

![Multi-channel STFT spectrograms for eight channels](images/multichannel_stft_spectrograms.png)

### Multi-channel STFT + CNN evaluation

**Training and test accuracy**

![Training and test accuracy curve for the multi-channel STFT CNN](images/cnn_accuracy_curve.png)

**Training loss**

![Training loss curve for the multi-channel STFT CNN](images/cnn_training_loss.png)

**Confusion matrix**

![Confusion matrix for the multi-channel STFT CNN](images/cnn_confusion_matrix.png)

### Random Forest baseline and model comparison

**Random Forest confusion matrix**

![Confusion matrix for the file-level Random Forest baseline](images/random_forest_confusion_matrix.png)

**Random Forest feature importance**

![Feature importance for the file-level Random Forest baseline](images/random_forest_feature_importance.png)

**Accuracy comparison**

![Accuracy comparison between Random Forest and multi-channel STFT CNN](images/model_accuracy_comparison.png)

## Experimental results

The saved notebook outputs report the following results for the multi-channel STFT + 2D CNN experiment:

**Overall test-split accuracy: 93.78%**

| Class | Precision | Recall | F1-score | Test windows |
|---|---:|---:|---:|---:|
| Quad 1 | 97.85% | 99.03% | 98.43% | 3,900 |
| Quad 2 | 95.94% | 81.82% | 88.32% | 3,900 |
| Quad 3 | 83.70% | 96.87% | 89.80% | 3,900 |
| Quad 4 | 99.63% | 97.41% | 98.51% | 3,900 |

The file-level handcrafted-feature Random Forest baseline reports **66.00% accuracy**:

| Class | Precision | Recall | F1-score | Test recordings |
|---|---:|---:|---:|---:|
| Quad 1 | 80% | 79% | 79% | 100 |
| Quad 2 | 60% | 53% | 56% | 100 |
| Quad 3 | 53% | 64% | 58% | 100 |
| Quad 4 | 73% | 68% | 70% | 100 |

These figures are the outputs recorded in the notebook, not an independent reproduction or guarantee of future performance.

### Evaluation note

The multi-channel CNN evaluates the held-out split after every epoch and uses the best observed split accuracy when reporting the experiment. Therefore, the same split participates in model selection and should not be treated as a completely untouched final test set. For a stronger final evaluation, use separate training, validation, and test recordings; select hyperparameters using the validation set; and evaluate the final model once on the untouched test set. The random recording-level split also does not establish performance on a different machine, test rig, or operating condition.

## Repository structure

The approximately 20 GB cleaned dataset is **not committed to this GitHub repository**. Keep the data on your computer while running the notebook, and use the dataset links above to help other users obtain the source data. A recommended tracked repository layout is:

```text
repository/
├── README.md
├── project.ipynb
├── .gitignore               # recommended; excludes the large local data files
└── images/                  # optional result figures for the README
```

For local execution, keep the four merged CSV files beside the notebook (or update the paths in the notebook). They are local working files and should be excluded from Git:

```text
quad1_full.csv
quad2_full.csv
quad3_full.csv
quad4_full.csv
```

A suitable `.gitignore` entry is:

```gitignore
# Large local datasets — do not commit to GitHub
quad*_full.csv
quad*_part*.csv
data/

# Generated model and experiment outputs (optional)
*.pth
classification_report.csv
confusion_matrix.csv
rf_classification_report_filelevel.csv
rf_confusion_matrix_filelevel.csv
handcrafted_feature_dataset.csv
```

The notebook creates additional outputs when the relevant cells are run, including:

```text
multichannel_stft_cnn_model.pth
classification_report.csv
confusion_matrix.csv
rf_classification_report_filelevel.csv
rf_confusion_matrix_filelevel.csv
handcrafted_feature_dataset.csv
```

These generated files do not need to be committed unless you specifically want to publish the trained model and analysis outputs. If the datasets are stored in a subdirectory such as `data/`, update the notebook's CSV paths accordingly.

## Installation

Use a Python environment with the following packages:

```bash
pip install numpy pandas matplotlib seaborn scipy scikit-learn torch jupyter
```

The notebook automatically selects CUDA when PyTorch detects a compatible GPU; otherwise, it uses the CPU. GPU execution is recommended for the CNN experiments, particularly because the multi-channel STFT representations are computed on the fly.

## Running the notebook

1. Clone or download this repository.
2. Obtain the IMS Bearing Dataset from the [NASA source](https://data.nasa.gov/dataset/ims-bearings) or the Kaggle copy linked in the **Dataset source and attribution** section. Check that the copy you download contains the data needed for this notebook.
3. Prepare the data in the format expected by the notebook: `quad1_full.csv`, `quad2_full.csv`, `quad3_full.csv`, and `quad4_full.csv`. Keep these large files locally beside `project.ipynb`, or change the notebook paths to match your data directory. They are intentionally not tracked by Git.
4. Install the dependencies listed above.
5. Open `project.ipynb` in Jupyter Notebook or JupyterLab.
6. If you have the split CSV parts in the naming format expected by the notebook, update the `folder` path in the reconstruction section and run those cells to create the merged CSV files. If you already have the merged CSV files, skip the reconstruction cells and start at the cell that defines `csv_to_quad_array` and loads the `quadX_full.csv` files.
7. Run the multi-channel STFT + CNN section to reproduce the main experiment. Run the feature-extraction and Random Forest section to reproduce the baseline.

**Reproduction note:** The original IMS download and a Kaggle mirror may use a different directory structure or filenames from this project's four `quadX_full.csv` files. The notebook's reconstruction code expects the split-file naming pattern described above; downloading the original dataset alone may not automatically create the four merged files. Inspect the downloaded files and adapt the preprocessing or file paths as necessary.

## Notes before reproducing or publishing

- **Machine-specific paths:** Some cells contain absolute Windows paths from the original development environment. Update the relevant CSV input and output paths before running the data-reconstruction steps on another computer.
- **Quad 4 selection:** The classifier uses only the first 500 of the 655 Quad 4 recordings. This balancing choice is part of the recorded experiment; changing it can change the results.
- **Notebook execution order:** Some variables are defined or redefined in later sections. Run the relevant sections in order rather than executing isolated cells without their prerequisites.
- **Final inspection cell:** The last cell calls `pandas.read_csv`, although the notebook imports pandas as `pd`. Correct it to `pd.read_csv` or skip that optional inspection cell.
- **Large files:** The cleaned CSV dataset is approximately 20 GB and is deliberately excluded from this GitHub repository. Do not add it with ordinary Git commands. Link readers to the dataset source instead; use a separate data-hosting service only when there is a clear need and redistribution is permitted.
- **Kaggle URL:** Replace `YOUR_KAGGLE_DATASET_URL` in the dataset section with the exact Kaggle dataset page you used. Do not leave the placeholder in the published README.
- **Data licence and privacy:** Check the terms for the exact Kaggle upload and the original dataset before redistributing raw or cleaned files. A public download page does not automatically mean that a third-party re-upload can be redistributed without conditions.

## Scope

This repository documents vibration-signal preparation, exploratory analysis, feature extraction, and experimental four-class classification. It is intended for learning and research. Further validation is required before using the model for real-world maintenance decisions or safety-critical fault detection.
