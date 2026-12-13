# Deep Learning-Based Flood Extent Mapping Using Sentinel-1 and Sentinel-2 Imagery

<p align="center">
  <strong>Self-Supervised Pretraining and Temporal-Aware Learning</strong><br>
  A sensor-specific deep-learning study using the STURM-Flood dataset
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.x-blue">
  <img alt="TensorFlow / Keras" src="https://img.shields.io/badge/Sentinel--1-TensorFlow%20%2F%20Keras-orange">
  <img alt="PyTorch" src="https://img.shields.io/badge/Sentinel--2-PyTorch-red">
  <img alt="Task" src="https://img.shields.io/badge/Task-Semantic%20Segmentation-success">
  <img alt="Dataset" src="https://img.shields.io/badge/Dataset-STURM--Flood-informational">
</p>

## Overview

This project investigates pixel-level flood/water extent mapping from satellite imagery. It uses the **STURM-Flood** dataset and develops two independent pipelines because Sentinel-1 Synthetic Aperture Radar (SAR) and Sentinel-2 multispectral optical imagery have different characteristics.

The study evaluates three central ideas:

1. **Sensor-specific segmentation:** U-Net for Sentinel-1 and Attention U-Net for Sentinel-2.
2. **Self-supervised pretraining:** masked-image reconstruction for Sentinel-1 and a convolutional Masked Autoencoder (MAE) for Sentinel-2. The pretrained encoder is transferred to the corresponding segmentation model.
3. **Temporal-aware fine-tuning:** samples with a smaller time difference between satellite acquisition and reference-map generation receive a larger contribution to the training objective.

The two sensors are evaluated separately. Their scores should not be interpreted as a direct sensor-vs-sensor ranking because their data splits, inputs and experimental settings differ.

## Research question

Can sensor-specific self-supervised encoder pretraining and acquisition-to-reference temporal weighting improve flood/water segmentation compared with supervised segmentation trained from scratch?

## Main contributions

- Separate learning pipelines for two different satellite sensors.
- Masked reconstruction pretraining and encoder transfer.
- Exponential sample-level temporal weighting during fine-tuning.
- Explicit handling of invalid/NoData pixels in training and evaluation.
- Ablation-style comparisons of supervised, pretrained and temporally fine-tuned configurations.

> **Scope clarification:** The implemented project uses U-Net and Attention U-Net with convolutional encoders. It does not implement a transformer architecture, Sentinel-1/Sentinel-2 feature fusion, or a deployed real-time flood-response service. These are possible future extensions, not claims about the current implementation.

---

## Table of contents

- [Project at a glance](#project-at-a-glance)
- [Dataset and data sources](#dataset-and-data-sources)
- [Label construction](#label-construction)
- [System architecture](#system-architecture)
- [Methodology](#methodology)
- [Temporal-aware learning](#temporal-aware-learning)
- [Experimental design](#experimental-design)
- [Results](#results)
- [Environment and dependencies](#environment-and-dependencies)
- [Reproduction workflow](#reproduction-workflow)
- [Repository organization](#repository-organization)
- [Evaluation metrics](#evaluation-metrics)
- [Limitations and responsible interpretation](#limitations-and-responsible-interpretation)
- [Citation](#citation)
- [References](#references)

## Project at a glance

| Component | Sentinel-1 | Sentinel-2 |
|---|---|---|
| Sensor modality | C-band SAR | Multispectral optical |
| Input tile | 128 × 128 × 2 | 128 × 128 × 9 |
| Input channels | VV, VH | Nine spectral bands |
| Segmentation architecture | U-Net | Attention U-Net |
| Self-supervised task | Masked-image reconstruction | Convolutional MAE |
| Pretraining mask ratio | 30% | 40% |
| MAE patch size | Not applicable to the stated S1 reconstruction setup | 16 × 16 |
| Segmentation loss | Masked categorical focal loss | Masked BCE + Dice |
| Temporal gap unit | Days | Hours |
| Temporal scale | Median training gap (2.446 days in the logged run) | 72 hours |
| Data split | Random tile-wise | Flood-event-wise |
| Framework | TensorFlow / Keras | PyTorch |

## Dataset and data sources

### STURM-Flood

All experiments use **STURM-Flood**, a curated dataset containing Sentinel-1 and Sentinel-2 satellite tiles, corresponding flood/water reference maps, and metadata. The reference maps are derived from Copernicus Emergency Management Service (EMS) flood products.

The dataset archive used in the project contains the imagery, flood masks and metadata files:

- `Sentinel1_metadata.csv`
- `Sentinel2_metadata.csv`
- Sentinel-1 image tiles
- Sentinel-2 image tiles
- Flood reference-map tiles

The report describes tiles of size **128 × 128 pixels**. Image-mask pairs are matched using their filenames and metadata. The implementation checks dimensions and geospatial alignment, data types, value ranges, missing values and NoData regions before training.

### Dataset statistics reported in the project

| Statistic | Sentinel-1 | Sentinel-2 |
|---|---:|---:|
| Number of tiles | 21,602 | 2,675 |
| Input channels | 2 (VV, VH) | 9 spectral bands |
| EMS flood events | 47 | 29 |
| Average water coverage | 29.28% | 32.38% of valid pixels |
| Invalid or unmatched tiles | 0 | 0 |

These counts describe the dataset subsets reported in the project report. The actual number of examples used in each training run depends on the documented split and configuration.

### Sentinel-1

Sentinel-1 is a Synthetic Aperture Radar mission. The project uses two channels:

- **VV:** co-polarized backscatter.
- **VH:** cross-polarized backscatter.

SAR can acquire observations during day or night and is less affected by cloud cover than optical imagery. Its interpretation is nevertheless affected by speckle, surface roughness, vegetation and complex scattering.

The report states that Sentinel-1 values were already scaled and were used directly in the corresponding pipeline.

### Sentinel-2

Sentinel-2 provides multispectral optical observations. The project uses nine spectral bands per tile. The bands are standardized independently using statistics computed from valid training pixels only. The same training statistics are applied to validation and test data to avoid preprocessing leakage.

Cloud and atmospheric conditions can limit the availability and usefulness of optical imagery during flood events.

### Dataset citation

Please cite the original STURM-Flood publication when using the dataset:

> N. Notarangelo et al., “STURM-Flood: A curated dataset for deep learning-based flood extent mapping leveraging Sentinel-1 and Sentinel-2 imagery,” *Big Earth Data*, vol. 9, no. 3, pp. 412–438, 2025.

The dataset is associated with the Copernicus Emergency Management Service and the European Space Agency's Copernicus Sentinel programme. Follow the dataset provider's terms and attribution requirements when redistributing or publishing derived data.

## Label construction

The original reference masks contain multiple classes. For the binary experiments, the mapping described in the project report is:

| Original mask value | Interpretation | Binary target | Valid for loss/metrics? |
|---|---|---:|---|
| `0` | Non-water | `0` | Yes |
| `1, 2, 3, 4, 5` | Water-related classes | `1` | Yes |
| `99` | NoData | Ignored | No |

The binary target is therefore:

\[
Y(x,y)=
\begin{cases}
1 & M(x,y)\in\{1,2,3,4,5\}\\
0 & M(x,y)=0
\end{cases}
\]

The validity mask is:

\[
V(x,y)=
\begin{cases}
0 & M(x,y)=99\\
1 & \text{otherwise}
\end{cases}
\]

Invalid pixels are excluded from both the loss and the reported evaluation metrics. The five water-related source classes are grouped into one positive class for these binary experiments; the model is not trained to predict five separate water categories.

## System architecture

The project follows two parallel sensor-specific paths:

```text
                         STURM-Flood dataset
                 (imagery + reference maps + metadata)
                                  |
                    Pairing, inspection and QC
                                  |
                     Target and validity masks
                                  |
                      Sensor-specific splits
                         /              \
                        /                \
               SENTINEL-1              SENTINEL-2
                SAR / VV-VH          Optical / 9 bands
                    |                     |
          Masked-image reconstruction   Convolutional MAE
              self-supervision          self-supervision
                    |                     |
             Transfer encoder          Transfer encoder
                    |                     |
                 U-Net               Attention U-Net
                    |                     |
          Supervised segmentation   Supervised segmentation
                    |                     |
          Temporal-aware fine-tuning Temporal-aware fine-tuning
                    \                     /
                     \                   /
                     Held-out evaluation
                 F1, IoU, precision, recall,
                  specificity and accuracy
```

### Sentinel-1 pipeline

1. Read two-channel SAR tiles and matching masks.
2. Apply the Sentinel-1 preprocessing strategy.
3. Pretrain an encoder through masked-image reconstruction.
4. Transfer the pretrained encoder into U-Net.
5. Train the supervised segmentation model.
6. Fine-tune with sample-level temporal weights.
7. Evaluate on the held-out test split.

### Sentinel-2 pipeline

1. Read nine-band optical tiles and matching masks.
2. Standardize each band using training-set statistics.
3. Pretrain a convolutional MAE using masked image regions.
4. Transfer its encoder to Attention U-Net.
5. Train the supervised segmentation model with masked BCE + Dice.
6. Fine-tune with normalized temporal weights.
7. Evaluate on the event-wise held-out test split.

## Methodology

### 1. Preprocessing

- Read geospatial image and mask tiles.
- Match image-mask pairs by filename and metadata.
- Check dimensions, spatial alignment, data types, valid ranges and NoData values.
- Construct binary targets and validity masks.
- Normalize each sensor according to its own pipeline.
- Compute normalization statistics from training data only.

For Sentinel-2, channel-wise standardization is:

\[
X'_c=\frac{X_c-\mu_c}{\sigma_c+\epsilon}
\]

where \(\mu_c\) and \(\sigma_c\) are calculated from the training data for channel \(c\), and \(\epsilon\) prevents division by zero.

### 2. Self-supervised pretraining

Self-supervised learning allows the encoder to learn image representations from satellite tiles without requiring flood labels for the pretraining objective.

**Sentinel-1 — masked-image reconstruction**

Selected image elements are hidden, and the reconstruction network learns to recover the original input from the visible information. The reconstruction objective is mean squared error:

\[
L_{rec}=\frac{1}{N}\sum_{i=1}^{N}(\hat X_i-X_i)^2
\]

After pretraining, the encoder weights are transferred to the Sentinel-1 U-Net. The reconstruction decoder is not part of the final segmentation network.

**Sentinel-2 — convolutional Masked Autoencoder**

The optical image is divided into 16 × 16 spatial patches, and 40% of the patches are masked during pretraining. The encoder processes the visible information and the reconstruction component learns to recover the masked regions. The pretrained encoder is then transferred into Attention U-Net.

### 3. Segmentation models

**U-Net (Sentinel-1):** an encoder-decoder segmentation network. Skip connections pass spatial features from encoder stages to corresponding decoder stages to help preserve boundary information.

**Attention U-Net (Sentinel-2):** extends U-Net with attention gates on skip connections. The gates filter encoder features using decoder context before passing them to the decoder.

### 4. Supervised training and losses

The Sentinel-1 implementation uses masked categorical focal loss, with the reported focal parameters \(\alpha=0.25\) and \(\gamma=2.0\).

The Sentinel-2 implementation combines masked binary cross-entropy and Dice loss. Its reported positive-class weight is 2.0881. Invalid pixels are excluded from the loss.

### 5. Encoder transfer

After pretraining, compatible encoder parameters are copied into the segmentation network. The segmentation model is then trained using the flood reference masks. The reconstruction decoder is not used for final flood prediction.

## Temporal-aware learning

A satellite acquisition and its reference flood map may describe different moments. Since flood extent can change over time, the project uses the absolute acquisition-to-reference time gap:

\[
\Delta t_i=|t_{\mathrm{image},i}-t_{\mathrm{reference},i}|
\]

A smaller gap receives a larger sample weight. This weight scales the sample's contribution to the segmentation loss.

### Sentinel-1 temporal weighting

The time difference is measured in **days**:

\[
w_i=\exp\left(-\alpha\frac{\Delta t_i}{T}\right)
\]

The reported settings are:

- \(\alpha=1.0\)
- \(T=\) median training-set temporal gap
- Median \(T\) in the logged run: approximately 2.446 days
- Weights are normalized by the training-set mean so their average is one.

### Sentinel-2 temporal weighting

The time difference is measured in **hours**:

\[
w_i^{raw}=\exp\left(-\frac{\Delta t_i}{72}\right)
\]

The raw weights are normalized using the mean raw weight from the training set:

\[
\mu_{train}=\frac{1}{N_{train}}\sum_{i=1}^{N_{train}}w_i^{raw},
\qquad
w_i=\frac{w_i^{raw}}{\mu_{train}}
\]

The report gives a training-set normalization factor of approximately **0.7328299**. The same factor is applied to validation and test samples; it is not recomputed from those subsets.

For a batch of \(B\) samples, the weighted objective is:

\[
L_{temp}=
\frac{\sum_{i=1}^{B}w_iL_{seg}^{(i)}}
{\sum_{i=1}^{B}w_i+\epsilon}
\]

**Important interpretation:** temporal weights are a training heuristic that expresses relative sample contribution. They are not probabilities, do not establish whether a reference mask is correct, and do not guarantee that a short-gap pair is temporally consistent.

## Experimental design

### Dataset splits

The split strategy differs by sensor and is important when interpreting the results.

| Sensor | Split method | Training | Validation | Test |
|---|---|---:|---:|---:|
| Sentinel-1 | Random tile-wise | 15,304 | 2,518 | 3,780 |
| Sentinel-2 | Flood-event-wise | 1,872 | 402 | 401 |

For Sentinel-1, tiles from the same flood event may occur in more than one subset because the split is random at tile level. Sentinel-2 keeps all tiles from an event in a single subset. The Sentinel-2 split therefore provides a stricter event-level separation.

The report's detailed Sentinel-1 metric table identifies **2,160 test tiles** for that evaluation table, whereas the dataset split summary lists 3,780 test tiles. Check the exact evaluation manifest/configuration before reproducing or comparing that table; this README preserves both reported figures rather than assuming they refer to the same filtered evaluation set.

### Compared configurations

**Sentinel-1**

1. Supervised U-Net baseline.
2. Baseline U-Net with temporal fine-tuning.
3. SSL-pretrained U-Net.
4. SSL-pretrained U-Net with temporal fine-tuning.

**Sentinel-2**

1. Standard U-Net trained from scratch (reference configuration).
2. Attention U-Net trained from scratch.
3. MAE-pretrained Attention U-Net.
4. MAE-pretrained Attention U-Net with temporal fine-tuning.

### Reported hyperparameters

**Sentinel-1 — TensorFlow / Keras**

| Stage | Setting | Reported value |
|---|---|---|
| Masked pretraining | Epochs / batch size | 10 / 64 |
| Masked pretraining | Masking ratio | 0.30 |
| Masked pretraining | Optimizer / learning rate | Adam / 0.001 |
| Masked pretraining | Reconstruction loss | Mean squared error |
| Supervised training | Epochs | 30 (SSL-initialized), up to 70 (baseline) |
| Supervised training | Batch size | 64 |
| Supervised training | Optimizer / learning rate | Adam / 0.001 |
| Supervised training | Weight decay | 0.0749 |
| Supervised training | Dropout | 0.6885 |
| Supervised training | Loss | Categorical focal loss, \(\alpha=0.25,\gamma=2.0\) |
| Temporal fine-tuning | Epochs | 10 (SSL-initialized), 20 (baseline) |
| Temporal fine-tuning | Learning rate | 0.00001 |
| Temporal weighting | Parameters | \(\alpha=1.0,\ T=\) median training \(\Delta t\) |

**Sentinel-2 — PyTorch**

| Stage | Setting | Reported value |
|---|---|---|
| MAE pretraining | Epochs / batch size | 30 / 8 |
| MAE pretraining | Patch size / mask ratio | 16 × 16 / 0.40 |
| MAE pretraining | Optimizer | Adam |
| MAE pretraining | Learning rate / weight decay | 1e-4 / 1e-3 |
| MAE pretraining | Scheduler | Cosine annealing, \(T_{max}=30\) |
| Supervised training | Epochs / batch size | 60 / 8 |
| Supervised training | Optimizer | Adam |
| Supervised training | Learning rate / weight decay | 1e-4 / 1e-3 |
| Supervised training | Scheduler | ReduceLROnPlateau, factor 0.5, patience 4 |
| Supervised training | Loss | Masked BCE + Dice |
| Supervised training | Positive-class weight | 2.0881 |
| Augmentation | Horizontal / vertical flips | Probability 0.5 |
| Prediction threshold | Binary threshold | 0.50 |
| Temporal weighting | Decay scale | 72 hours |
| Temporal weighting | Training mean normalization | 0.7328299 |

The standard Sentinel-2 U-Net reference uses a different split from the Attention U-Net configurations and should be treated as a reference rather than a strictly paired ablation.

## Results

The following values are transcribed from the final project report. Values are shown as fractions in the range 0–1.

### Sentinel-1

| Configuration | Accuracy | Precision | Recall | Specificity | F1-score | IoU |
|---|---:|---:|---:|---:|---:|---:|
| Baseline U-Net | 0.8034 | 0.7259 | 0.5210 | 0.9193 | 0.6066 | 0.4354 |
| Baseline U-Net + Temporal | 0.8080 | 0.7247 | 0.5486 | 0.9145 | 0.6245 | 0.4540 |
| SSL-pretrained U-Net | 0.8194 | 0.7213 | 0.6184 | 0.9019 | **0.6659** | **0.4991** |
| SSL U-Net + Temporal | **0.8204** | **0.7761** | 0.5382 | **0.9363** | 0.6356 | 0.4658 |

**Sentinel-1 observation:** masked-image pretraining gives the strongest F1-score and IoU in the reported table. Temporal fine-tuning of the SSL model gives the highest accuracy, precision and specificity, but lower recall and lower F1/IoU than the SSL model before temporal fine-tuning. The best configuration therefore depends on the metric of interest.

### Sentinel-2

| Configuration | Accuracy | Precision | Recall | Specificity | F1-score | IoU |
|---|---:|---:|---:|---:|---:|---:|
| Standard U-Net (scratch)* | 0.8849 | 0.5681 | 0.7673 | 0.9043 | 0.6528 | 0.4846 |
| Attention U-Net (scratch) | 0.8943 | **0.8328** | 0.6505 | **0.9632** | 0.7304 | 0.5753 |
| MAE-pretrained Attention U-Net | 0.8840 | 0.7599 | 0.6912 | 0.9384 | 0.7239 | 0.5673 |
| MAE + Temporal Attention U-Net | **0.8991** | 0.8220 | 0.6914 | 0.9577 | **0.7511** | **0.6013** |

\*The standard U-Net uses a different event-wise partition (1,873 / 402 / 400 tiles) from the three Attention U-Net configurations (1,872 / 402 / 401 tiles). Treat it as a reference, not a strictly paired comparison.

**Sentinel-2 observation:** MAE pretraining alone does not improve F1-score or IoU over the scratch-trained Attention U-Net in the reported experiment. Combining MAE pretraining with temporal-aware fine-tuning produces the best F1-score, IoU and accuracy in the Sentinel-2 results.

### Key findings

- The effect of self-supervised pretraining is sensor-dependent.
- Sentinel-1 benefits from masked-image pretraining in the reported F1 and IoU results.
- Sentinel-2 MAE pretraining alone does not outperform the scratch-trained Attention U-Net; the combination with temporal fine-tuning gives the best reported result.
- Temporal weighting can shift the precision-recall balance rather than improving every metric simultaneously.
- Accuracy should be interpreted alongside F1-score and IoU, especially when class frequencies are imbalanced.

## Environment and dependencies

The report records two different training environments:

| Pipeline | Environment | Framework |
|---|---|---|
| Sentinel-1 | Google Colab GPU runtime | TensorFlow 2.21.0, Keras |
| Sentinel-2 | Kaggle notebook, NVIDIA Tesla T4 | PyTorch |

Supporting libraries recorded in the report include:

- `rasterio` — geospatial raster reading.
- `pandas` — metadata handling.
- `NumPy` — array processing and metric calculations.
- `scikit-learn` — evaluation metrics.
- `matplotlib` — plots and result visualization.

The exact package versions beyond those stated above are not specified in the report. Use the package versions in the actual training notebooks/environment when reproducing the experiments.

### Installation template

Create an isolated Python environment where possible:

```bash
python -m venv .venv
```

Activate it:

```bash
# Linux / macOS
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Install the core data and visualization packages:

```bash
pip install numpy pandas rasterio scikit-learn matplotlib
```

Install the framework required for the pipeline you intend to run:

```bash
# Sentinel-1 environment (match the TensorFlow version used by the notebook)
pip install tensorflow==2.21.0

# Sentinel-2 environment (install a PyTorch build compatible with your CUDA/runtime)
pip install torch torchvision
```

> These are environment setup examples, not a verified lockfile. GPU-enabled PyTorch installation depends on the CUDA/runtime version. The report does not provide a complete `requirements.txt` or exact versions for every dependency.

## Reproduction workflow

The report describes a notebook-based workflow rather than a single documented command-line entry point. The following sequence is the intended experiment order; adapt paths and notebook names to the files in the repository.

### Step 1 — Obtain and place the dataset

Download/access STURM-Flood through its official source and observe its usage terms. Extract the dataset while preserving the image, mask and metadata structure.

Example directory layout (illustrative):

```text
data/
└── STURM_Flood_Dataset/
    └── Dataset/
        ├── Sentinel1_metadata.csv
        ├── Sentinel2_metadata.csv
        ├── Sentinel1/
        │   └── S1/
        │       └── *.tif
        ├── Sentinel2/
        │   └── *.tif
        └── Floodmaps/
            └── *.tif
```

The exact folder names may differ between dataset releases or local copies. Update the data paths in the notebook/configuration to match the extracted archive.

### Step 2 — Inspect and match data

- Read metadata CSV files.
- Match satellite tiles to reference masks.
- Validate tile dimensions and geospatial alignment.
- Check mask values and NoData regions.
- Calculate acquisition-to-reference time gaps.
- Save or recreate the manifest used by the experiment.

### Step 3 — Prepare the splits

Use the split strategy documented for the sensor:

- Sentinel-1: random tile-wise split.
- Sentinel-2: flood-event-wise split.

Keep the test set out of model selection and training. Compute normalization statistics and Sentinel-2 temporal-weight normalization from the training subset only.

### Step 4 — Run self-supervised pretraining

- Sentinel-1: masked-image reconstruction pretraining.
- Sentinel-2: convolutional MAE pretraining.

Save the encoder checkpoint and training history.

### Step 5 — Train segmentation models

Train the appropriate U-Net or Attention U-Net configuration. Transfer encoder weights for pretrained experiments and retain the scratch-trained baseline for comparison.

### Step 6 — Run temporal-aware fine-tuning

Load the corresponding supervised checkpoint, compute the sample weights from metadata, and continue training with the temporal-weighted objective. Save this as a separate checkpoint so the baseline/pretrained model remains available for comparison.

### Step 7 — Evaluate

Evaluate once on the held-out test set using the same target mapping, validity mask and thresholding procedure used in the experiment. Report precision, recall, F1-score, IoU, specificity and pixel accuracy.

### Checkpointing and resuming

The report states that checkpoints store model parameters, optimizer state, epoch information and training history, allowing interrupted training to resume. Preserve the checkpoint and configuration associated with each model variant. Do not overwrite a baseline checkpoint with a temporal fine-tuning checkpoint.

### Example commands

No canonical command-line interface or exact notebook filenames are specified in the supplied report. Therefore, this README does **not** invent commands such as `python train.py` or claim that such scripts exist. Open the relevant notebook and run its cells in the documented order after setting the dataset path and runtime.

## Notebooks and experiment files

The GitHub repository currently contains the following experiment files:

| File | Purpose |
|---|---|
| `flood_detection.pdf` | Research manuscript describing the study. It is an unpublished manuscript and should not be cited as a published journal or conference paper. |
| `original_baseline_sen1.ipynb` | Sentinel-1 original/baseline experiment. |
| `sen1_STURM_Flood_SSL_Pretraining_UNet_Temporal_Finetuning_Resume_All_Checkpoints.ipynb` | Sentinel-1 self-supervised pretraining, U-Net segmentation, temporal fine-tuning and checkpoint-resume workflow. |
| `sen2_baseline_model.ipynb` | Sentinel-2 baseline experiment. |
| `sen2_ssl_pretrained_and_temporal_finetuned.ipynb` | Sentinel-2 self-supervised pretraining and temporal fine-tuning experiment. |

Open the relevant notebook in a compatible Jupyter environment or Google Colab and follow its cells in order. Before running, configure the dataset path and ensure that the required runtime and Python packages are available. The notebooks are the experiment entry points; this repository does not currently document a separate command-line training interface.

The dataset itself is not listed among the repository files. Obtain STURM-Flood from its official distribution source and follow the dataset provider's access, attribution and usage conditions. Do not assume that the GitHub repository contains the raw satellite tiles.

## Evaluation metrics

The project reports the following binary segmentation metrics, calculated over valid pixels:

- **Precision:** fraction of predicted positive pixels that are truly positive.
- **Recall:** fraction of actual positive pixels detected by the model.
- **F1-score:** harmonic mean of precision and recall.
- **Intersection over Union (IoU):** intersection area divided by the union of predicted and reference positive regions.
- **Specificity:** fraction of actual negative pixels correctly identified.
- **Pixel accuracy:** fraction of all valid pixels classified correctly.

With true positives (TP), false positives (FP), true negatives (TN) and false negatives (FN):

\[
Precision=\frac{TP}{TP+FP}
\qquad
Recall=\frac{TP}{TP+FN}
\]

\[
F1=\frac{2\cdot Precision\cdot Recall}{Precision+Recall}
\qquad
IoU=\frac{TP}{TP+FP+FN}
\]

\[
Specificity=\frac{TN}{TN+FP}
\qquad
Accuracy=\frac{TP+TN}{TP+TN+FP+FN}
\]

NoData pixels must be excluded from TP, FP, TN and FN. High pixel accuracy alone is not sufficient evidence of good flood segmentation because the non-water class can dominate the pixel count.

## Limitations and responsible interpretation

The project report identifies several limitations:

1. Temporal distance is only a proxy used by the training heuristic. It cannot fully describe flood evolution or prove reference-label correctness.
2. The benefit of masked reconstruction pretraining differs between the SAR and optical pipelines.
3. Pixel accuracy is affected by class imbalance and should be considered alongside F1 and IoU.
4. Sentinel-1 uses a random tile-wise split, so tiles from the same flood event may be distributed across subsets.
5. The Sentinel-2 test split contains five flood events (401 tiles), limiting the breadth of event-level evaluation.
6. Each configuration is reported from a single training run; repeated runs are needed to establish the stability of smaller differences.
7. The Sentinel-2 standard U-Net reference uses a different split from the Attention U-Net experiments.
8. Results on STURM-Flood do not, by themselves, establish generalization to unseen datasets, geographic regions or operational deployment.

### Future work

Potential directions consistent with the report include repeated-seed experiments, evaluation on additional flood events and external datasets, improved modelling of temporal changes, and more robust validation of the temporal weighting strategy.

## Citation

The research manuscript associated with this repository is **not yet published**. Do not cite it as a journal article, conference paper or peer-reviewed publication. Until a formal publication exists, describe it as an unpublished research manuscript or academic project report.

**Unpublished project work**

> Kajal Chaudhary and Vanshika Gupta, “Deep Learning-Based Flood Extent Mapping Using Sentinel-1 and Sentinel-2 Imagery: Self-Supervised Pretraining and Temporal-Aware Learning,” unpublished academic project report/manuscript, Department of Computer Science and Engineering, GLA University, Mathura, India, 2026.

**Dataset**

> N. Notarangelo et al., “STURM-Flood: A curated dataset for deep learning-based flood extent mapping leveraging Sentinel-1 and Sentinel-2 imagery,” *Big Earth Data*, vol. 9, no. 3, pp. 412–438, 2025.

### BibTeX

```bibtex
@article{notarangelo2025sturmflood,
  title   = {STURM-Flood: A curated dataset for deep learning-based flood extent mapping leveraging Sentinel-1 and Sentinel-2 imagery},
  author  = {Notarangelo, N. and others},
  journal = {Big Earth Data},
  volume  = {9},
  number  = {3},
  pages   = {412--438},
  year    = {2025}
}
```

```bibtex
@techreport{chaudhary2026floodmapping,
  title       = {Deep Learning-Based Flood Extent Mapping Using Sentinel-1 and Sentinel-2 Imagery: Self-Supervised Pretraining and Temporal-Aware Learning},
  author      = {Chaudhary, Kajal and Gupta, Vanshika},
  institution = {GLA University, Department of Computer Science and Engineering},
  address     = {Mathura, India},
  year        = {2026},
  note        = {Unpublished academic project report/manuscript}
}
```

## References

The following bibliography is reproduced from the references section of the unpublished project report/manuscript. These entries refer to the external works discussed in the study; their inclusion does not mean that the present project manuscript has been published. Verify bibliographic metadata and persistent identifiers against the publishers' records before formal academic submission.

1. N. Notarangelo et al., “STURM-Flood: A curated dataset for deep learning-based flood extent mapping leveraging Sentinel-1 and Sentinel-2 imagery,” *Big Earth Data*, vol. 9, no. 3, pp. 412–438, 2025.
2. T. Saleh, X. Weng, S. Holail, C. Hao and G.-S. Xia, “DAM-Net: Flood detection from SAR imagery using differential attention metric-based vision transformers,” *ISPRS Journal of Photogrammetry and Remote Sensing*, vol. 212, pp. 440–453, 2024.
3. B. Peng et al., “Urban flood mapping with bitemporal multispectral imagery via a self-supervised learning framework,” *IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing*, vol. 14, 2021.
4. W. Feng, F. Guan, C. Sun and W. Xu, “Cross-modal change detection flood extraction based on self-supervised contrastive pre-training,” *ISPRS Annals of the Photogrammetry, Remote Sensing and Spatial Information Sciences*, vol. X-1-2024, 2024.
5. A. Caglayan, N. Imamoglu and T. Kouyama, “SAR-W-MixMAE: Polarization-aware self-supervised pretraining for masked autoencoders on SAR data,” *IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing*, vol. 19, 2026.
6. B. Alabdullah et al., “Attention-guided cross-modal transformer for multi-modal SAR-optical image fusion and flood change detection,” *Computers, Materials & Continua*, vol. 89, no. 1, 2026.
7. R. Torres et al., “GMES Sentinel-1 mission,” *Remote Sensing of Environment*, vol. 120, pp. 9–24, 2012.
8. M. Drusch et al., “Sentinel-2: ESA’s optical high-resolution mission for GMES operational services,” *Remote Sensing of Environment*, vol. 120, pp. 25–36, 2012.
9. N. Otsu, “A threshold selection method from gray-level histograms,” *IEEE Transactions on Systems, Man, and Cybernetics*, vol. 9, no. 1, pp. 62–66, 1979.
10. H. Xu, “Modification of normalised difference water index (NDWI) to enhance open water features in remotely sensed imagery,” *International Journal of Remote Sensing*, vol. 27, no. 14, pp. 3025–3033, 2006.
11. D. Bonafilia, B. Tellman, T. Anderson and E. Issenberg, “Sen1Floods11: A georeferenced dataset to train and test deep learning flood algorithms for Sentinel-1,” in *Proc. IEEE/CVF Conference on Computer Vision and Pattern Recognition Workshops (CVPRW)*, 2020, pp. 835–845.
12. O. Ronneberger, P. Fischer and T. Brox, “U-Net: Convolutional networks for biomedical image segmentation,” in *Medical Image Computing and Computer-Assisted Intervention (MICCAI)*, 2015, pp. 234–241.
13. O. Oktay et al., “Attention U-Net: Learning where to look for the pancreas,” arXiv:1804.03999, 2018.
14. K. He, X. Chen, S. Xie, Y. Li, P. Dollár and R. Girshick, “Masked autoencoders are scalable vision learners,” in *Proc. IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 2022, pp. 16000–16009.
15. T.-Y. Lin, P. Goyal, R. Girshick, K. He and P. Dollár, “Focal loss for dense object detection,” in *Proc. IEEE International Conference on Computer Vision (ICCV)*, 2017, pp. 2980–2988.
16. D. P. Kingma and J. Ba, “Adam: A method for stochastic optimization,” in *International Conference on Learning Representations (ICLR)*, 2015.
17. S. Ioffe and C. Szegedy, “Batch normalization: Accelerating deep network training by reducing internal covariate shift,” in *Proc. International Conference on Machine Learning (ICML)*, 2015, pp. 448–456.
18. F. Milletari, N. Navab and S.-A. Ahmadi, “V-Net: Fully convolutional neural networks for volumetric medical image segmentation,” in *Proc. International Conference on 3D Vision (3DV)*, 2016, pp. 565–571.
19. I. Loshchilov and F. Hutter, “SGDR: Stochastic gradient descent with warm restarts,” in *International Conference on Learning Representations (ICLR)*, 2017.

---

## Acknowledgements

The project report acknowledges GLA University, the Department of Computer Science and Engineering, the project guide, the creators of STURM-Flood, Copernicus Emergency Management Service, the European Space Agency's Copernicus programme, faculty members, colleagues and families.

## License and data availability

No software license or redistribution permission is specified in the project report. Add a repository license only after deciding how the source code may be reused. Dataset access and redistribution are governed by the original dataset/provider terms; do not assume that the dataset can be repackaged or redistributed with this code. The research manuscript included in the repository is currently unpublished.
