# Bearing Fault Detection and Degradation-Stage Classification

This repository documents two related but distinct experimental workflows using the IMS Bearing Dataset. **Branch 1** works directly with vibration recordings and compares a multi-channel STFT-based 2D Convolutional Neural Network (CNN) with a handcrafted-feature Random Forest baseline. **Branch 2** places an LTspice circuit in the signal path: channel-specific PWL files drive the circuit, the simulated `VOUT_CORE` response is reconstructed into eight-channel recordings, and an ELM-based degradation classifier operates on the resulting digitized data.

The two branches share the bearing-condition classification goal, but they use different signal paths and model families. Their reported accuracies should therefore be read as results from separate experiments, not as a like-for-like model comparison. Both workflows are research prototypes, not deployed or safety-certified condition-monitoring systems.

## Branch 1 — direct-signal CNN and Random Forest workflow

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

## Branch 2 — LTspice/PWL-assisted ELM pipeline

This branch uses the LTspice circuit as an intermediate signal-processing stage between the IMS vibration recordings and the ELM classifier. It is implemented in the two notebooks `LTspice_Automation.ipynb` and `elm_training(4).ipynb`.

### 2.1 PWL-driven LTspice automation

The automation notebook scans the IMS recording folders and finds the channel-specific `.pwl` inputs. The recorded inventory contains **2,155 recordings and 17,240 PWL files**, which corresponds to eight channel inputs per recording.

For each channel, the automation:

1. Selects that channel's PWL file.
2. Updates the `PWL file="..."` reference in the LTspice schematic text (`Draft1.asc`) using `update_pwl_path()`. This is the point at which the voltage-source input (V2 in the supplied circuit) is switched to the selected PWL waveform.
3. Runs LTspice in batch mode using the schematic.
4. Reads the generated `Draft1.raw` file with `PyLTSpice.RawRead`.
5. Extracts the `V(vout_core)` trace and resamples it to **20,480 samples** at a **50 µs** interval (20 kHz).
6. Repeats the process for all eight channels and combines the outputs with `file_index` and `sample_index` metadata.

The automation notebook includes a skip-existing check: if a recording's output CSV already exists, the batch loop skips that recording instead of needlessly simulating it again. The notebook's recorded combined output sizes are:

| Quad | Recordings | Rows in combined CSV | Columns |
|---|---:|---:|---:|
| Quad 1 | 500 | 10,240,000 | 10 |
| Quad 2 | 500 | 10,240,000 | 10 |
| Quad 3 | 500 | 10,240,000 | 10 |
| Quad 4 | 655 | 13,414,400 | 10 |

Each combined row contains `file_index`, `sample_index`, and `channel1` through `channel8`. Each recording therefore has a reconstructed array of shape `(20480, 8)`.

### 2.2 ADC digitization and ELM input preparation

The ELM notebook applies a 12-bit ADC emulation to all eight output channels. It clamps the simulated voltage to the **0–3.3 V** input range and maps it to integer-like values from **0 to 4095**:

```python
digital_value = round((clamped_voltage / 3.3) * 4095)
```

The digitized recordings are then ordered by `file_index` and `sample_index`, grouped into eight-channel recording arrays, and centered around the ADC midpoint (`2048`) before feature extraction.

The notebook's final Model C pipeline focuses on physical channels 7 and 8. It uses a recording-level train/test split and aggregates window predictions to produce file-level classifications for four classes: Q1 (Healthy), Q2 (Early), Q3 (Warning), and Q4 (Fault).

### 2.3 Model C: event detector and dual-ELM cascade

The final ELM workflow is a cascade rather than a single standalone classifier:

```mermaid
flowchart TD
    A["IMS recording: 8 channels"] --> B["PWL file for each channel"]
    B --> C["LTspice circuit: V2 driven by PWL"]
    C --> D["VOUT_CORE from RAW simulation"]
    D --> E["Resample and assemble 8-channel CSV"]
    E --> F["12-bit ADC emulation and centering"]
    F --> G["Event detector"]
    G --> H["Primary ELM: 12 features, 1024-sample windows"]
    H --> I{"Confidence check"}
    I -->|"High confidence"| J["Keep primary prediction"]
    I -->|"Low confidence"| K["Escalation ELM: 14 fused features, 4096-sample windows"]
    J --> L["File-level soft voting"]
    K --> L
    L --> M["Q1 / Q2 / Q3 / Q4 classification"]
```

The notebook records the following configuration:

| Component | Notebook configuration |
|---|---|
| Primary ELM | 12 input features, 500 hidden nodes, 4 output classes |
| Primary window | 1,024 samples |
| Escalation ELM | 14 input features, 500 hidden nodes, 4 output classes |
| Escalation window | 4,096 samples |
| Escalation features | 12 time-domain features plus BSF and 2×BSF envelope-spectrum amplitudes |
| Event-detector threshold | 1.08 |
| Primary confidence threshold | 40th-percentile threshold |
| Final aggregation | File-level soft voting |

The two additional escalation features target the Ball Spin Frequency (BSF) near **139.9 Hz** and its second harmonic near **279.8 Hz**, using a ±5 Hz search band in the notebook. The longer escalation window gives finer frequency resolution than the primary window.

### 2.4 Branch 2 evaluation

The saved Model C evaluation reports **91.18% file-level accuracy on 431 held-out recordings**. The test support is 100 recordings each for Q1, Q2, and Q3, and 131 recordings for Q4.

| Class | Recall |
|---|---:|
| Q1 — Healthy | 87.00% |
| Q2 — Early | 89.00% |
| Q3 — Warning | 90.00% |
| Q4 — Fault | 96.95% |

#### Input digitization and model quantization are two different stages

The notebook contains both operations, and they should not be treated as the same thing:

1. **12-bit ADC input digitization:** Each of the eight reconstructed LTspice output channels is clamped to the 0–3.3 V input range and mapped to unsigned ADC codes from **0 to 4095** using `round((V_clamped / 3.3) × 4095)`. The notebook writes `quad_1_digitized.csv` through `quad_4_digitized.csv` and checks that the channel values have the expected digitized range. The ADC midpoint (**2048**) is then subtracted for centered signal values, giving the signed interval **−2048 to 2047** used by the hardware-oriented feature path.
2. **ELM parameter quantization:** The primary and escalation ELM weights and biases are separately quantized using symmetric INT10 scaling for model export. The quantized values are stored in `int16` containers alongside their scale values and the feature-scaler parameters. The notebook also compares pure INT10 and INT12 weight-quantized pipeline variants. This is model-parameter quantization, not another ADC conversion.

The notebook reports more than one hardware-oriented experiment, so their results are kept distinct:

| Experiment recorded in the notebook | Result | Interpretation |
|---|---:|---|
| Floating-point Model C cascade | **91.18%** (431 recordings) | Reference cascade result reported in the Model C evaluation. |
| Pure INT10 weight-quantized cascade comparison | **90.95%** (431 recordings) | INT10 comparison with the event-detector escalation threshold recalibrated for that run. |
| Pure INT12 weight-quantized cascade comparison | **90.95%** (431 recordings) | INT12 comparison from the same experiment block. |
| Separate fixed-point activation experiment | **89.79%** | Reported against a 91.18% INT10-weight / floating-arithmetic reference, with 96.29% prediction agreement. The event detector remains floating-point in this experiment. |
| Final frozen integer-inference regression | **90.9513%** (392/431) | Replays all 431 held-out recordings and matches the frozen checkpoint predictions on all 431 (100% prediction agreement). |

The final integer-inference regression is a separate validation from the earlier 91.18% floating-point Model C evaluation and the 89.79% fixed-point activation experiment. The notebook reports zero inference exceptions, 431/431 checkpoint agreement, and a valid four-class output for every recording. Its confusion matrix (rows = true class, columns = predicted class) is:

```text
[[ 88  12   0   0]
 [ 10  80  10   0]
 [  0   6  94   0]
 [  0   0   1 130]]
```

**Final output:** the pipeline produces one recording-level class prediction, encoded as one of four labels: **Q1 (Healthy), Q2 (Early), Q3 (Warning), or Q4 (Fault)**. Window-level predictions/probabilities from the primary and, where triggered, escalation ELM are combined by file-level voting to produce that final class. The integer inference smoke test also checks that the predicted class is in `0–3`, at least one vote was cast, probability totals are valid, and the vote accumulator fits INT32.

The notebook's later arithmetic-width and hardware-contract cells explicitly identify their contract as a draft rather than RTL sign-off. Therefore, the integer inference regression demonstrates the saved notebook implementation's software-level inference consistency; it does **not** by itself establish bit-exact RTL or physical hardware validation.

### 2.5 LTspice/PWL comparison figure

The automation notebook compares one inspected PWL input with the corresponding `VOUT_CORE` output after removing DC and dividing the output by the expected gain of 2.5. For that example, the notebook reports an input RMS of 0.00811221 V and normalized output RMS of 0.00811845 V (difference 0.00000624 V). This is an example-run comparison from the notebook, not a universal guarantee for every channel or recording.

![LTspice circuit schematic reference](images/ltspice_circuit_reference.png)

*Circuit topology supplied with the project. The screenshot visibly shows a `SINE(0 0.3 20k)` annotation beside V2, whereas the automation code expects a `PWL file="..."` property that it updates before each simulation. Confirm that the saved `.asc` file used for automated runs is the PWL-configured version; the screenshot may represent an earlier/manual source configuration.*

![PWL input compared with normalized LTspice output](images/pwl_vs_ltspice_output.png)

### 2.6 Branch 2 reproducibility requirements

To reproduce this branch, the repository needs the two notebooks, the actual LTspice schematic source (`Draft1.asc`), and access to the PWL files in the expected IMS recording-folder structure. The screenshot above is only a visual reference; it is not a replacement for the editable `.asc` circuit file. LTspice must be installed locally, and the paths in both notebooks must be updated for the new computer.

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


### LTspice and ELM results

![Final Model C confusion matrix](images/elm_model_c_confusion_matrix.png)

![Final Model C normalized confusion matrix](images/elm_model_c_normalized_confusion_matrix.png)

![Final Model C per-class performance](images/elm_model_c_per_class_metrics.png)

![Final Model C ROC curves](images/elm_model_c_roc_curves.png)

![Event-detector escalation workload](images/elm_event_detector_workload.png)

## Experimental results

### Branch 2 — LTspice/PWL + ELM Model C

The separate LTspice-assisted ELM experiment reports 91.18% file-level accuracy on 431 held-out recordings. Its fixed-point activation experiment reports 89.79% on the same test recordings; see the Branch 2 section for the scope and caveats.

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
├── LTspice_Automation.ipynb
├── elm_training(4).ipynb
├── Draft1.asc                 # editable LTspice schematic; include if permitted
├── requirements.txt
├── .gitignore
└── images/
    ├── signal_waveforms_by_class.png
    ├── cnn_confusion_matrix.png
    ├── ltspice_circuit_reference.png
    ├── pwl_vs_ltspice_output.png
    └── elm_model_c_confusion_matrix.png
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

# LTspice/PWL and digitized intermediates (large, locally generated)
*.pwl
*.raw
*.log
output/
Output/
QUAD_*/
quad_*.csv
*_digitized.csv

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
pip install numpy pandas matplotlib seaborn scipy scikit-learn torch jupyter PyLTSpice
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


### Running the LTspice/PWL + ELM branch

1. Install LTspice and the Python dependencies, including `PyLTSpice`.
2. Place the IMS recording folders and their eight `.pwl` files per recording in the directory layout expected by `LTspice_Automation.ipynb`.
3. Open `LTspice_Automation.ipynb`. Update `LTSPICE_EXE`, `DATASET_ROOT`, `ASC_FILE`, and `OUTPUT_ROOT` to valid local paths. Make sure the actual `Draft1.asc` file contains the PWL voltage-source property that `update_pwl_path()` is designed to replace.
4. Run the automation cells in order. The notebook updates the PWL path, runs LTspice, reads the `V(vout_core)` trace, resamples it, and writes the eight-channel recording CSVs. Existing output CSVs are skipped by the batch loop.
5. Run the combining step to create the four quad-level CSV files, then run the ADC digitization cells in `elm_training(4).ipynb` to create the `quad_*_digitized.csv` files.
6. Open `elm_training(4).ipynb` and run the data-loading, file-level split, feature-extraction, ELM training, and Model C evaluation sections in their required order. Later cells are hardware/quantization audits and depend on objects created by earlier cells.

The notebooks contain absolute Windows paths and assume local data/model folders. Update those paths before running. LTspice automation also depends on the external PWL files and the editable ASC schematic; neither the notebook nor a screenshot contains those external inputs.

## Notes before reproducing or publishing

- **Machine-specific paths:** Some cells contain absolute Windows paths from the original development environment. Update the relevant CSV input and output paths before running the data-reconstruction steps on another computer.
- **Quad 4 selection:** The classifier uses only the first 500 of the 655 Quad 4 recordings. This balancing choice is part of the recorded experiment; changing it can change the results.
- **Notebook execution order:** Some variables are defined or redefined in later sections. Run the relevant sections in order rather than executing isolated cells without their prerequisites.
- **Final inspection cell:** The last cell calls `pandas.read_csv`, although the notebook imports pandas as `pd`. Correct it to `pd.read_csv` or skip that optional inspection cell.
- **Branch separation:** `project.ipynb` is the direct-signal CNN/Random Forest workflow. `LTspice_Automation.ipynb` and `elm_training(4).ipynb` form a separate PWL/LTspice/ELM workflow. Do not describe PWL as part of the direct-signal CNN notebook.
- **PWL schematic consistency:** The supplied schematic screenshot shows a SINE annotation beside V2, while the automation code updates a PWL file property in the ASC text. Publish an updated PWL-configured schematic screenshot if that is the circuit configuration you intend to document.
- **Large files:** The cleaned CSV dataset is approximately 20 GB and is deliberately excluded from this GitHub repository. Do not add it with ordinary Git commands. Link readers to the dataset source instead; use a separate data-hosting service only when there is a clear need and redistribution is permitted.
- **Kaggle URL:** Replace `YOUR_KAGGLE_DATASET_URL` in the dataset section with the exact Kaggle dataset page you used. Do not leave the placeholder in the published README.
- **Data licence and privacy:** Check the terms for the exact Kaggle upload and the original dataset before redistributing raw or cleaned files. A public download page does not automatically mean that a third-party re-upload can be redistributed without conditions.

## Scope

This repository documents vibration-signal preparation, exploratory analysis, feature extraction, and experimental four-class classification. It is intended for learning and research. Further validation is required before using the model for real-world maintenance decisions or safety-critical fault detection.
