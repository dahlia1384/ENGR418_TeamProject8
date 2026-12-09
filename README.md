
<div align="center">

# Resource-Efficient Human Activity Recognition

### A Comparative Study of Machine Learning and Dimensionality Reduction Techniques

**ENGR 418 — Team Project 8**  
**University of British Columbia | School of Engineering**

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white)
![License](https://img.shields.io/badge/License-Apache_2.0-blue?style=for-the-badge)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dahlia1384/ENGR418_TeamProject8/blob/main/UCI_HAR_Dataset_Project_Updated_13_10_2026.ipynb)

**95.18% Test Accuracy | 0.9512 Macro-F1 | 405 Experimental Model Fits**

</div>

---

## 1. Project Overview

Human Activity Recognition (HAR) is an important application of machine learning in wearable technology, healthcare monitoring, intelligent sensing, and embedded computing systems.

This project investigates the trade-off between classification performance and computational efficiency using smartphone accelerometer and gyroscope measurements from the UCI Human Activity Recognition dataset.

Three machine learning classifiers are evaluated alongside feature selection and dimensionality reduction techniques to determine whether computational complexity can be reduced without substantially compromising predictive performance.

### Research Question

> To what extent can the dimensionality of smartphone-derived sensor data be reduced while preserving classification performance and improving computational efficiency?

---

## 2. Project Objectives

- Investigate the statistical properties and integrity of the UCI-HAR dataset.
- Identify redundancy among the original 561 sensor-derived features.
- Compare three supervised machine learning classifiers.
- Evaluate PCA and ANOVA-based feature selection.
- Quantify the trade-off between feature dimensionality, classification performance, training time, and inference latency.
- Minimize data leakage through participant-grouped cross-validation.
- Evaluate the selected model on previously unseen participants.

---

## 3. Dataset Description

The project utilizes the publicly available [UCI Human Activity Recognition Using Smartphones Dataset](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones).

| Dataset Characteristic | Description |
|---|---|
| Total observations | 10,299 |
| Training observations | 7,352 |
| Testing observations | 2,947 |
| Original features | 561 |
| Participants | 30 |
| Training participants | 21 |
| Testing participants | 9 |
| Sampling frequency | 50 Hz |
| Signal window | 2.56 seconds |
| Window overlap | 50% |
| Sensor types | Accelerometer and gyroscope |
| Activity classes | 6 |

### Activity Classes

| Class ID | Activity |
|:---:|---|
| 1 | Walking |
| 2 | Walking Upstairs |
| 3 | Walking Downstairs |
| 4 | Sitting |
| 5 | Standing |
| 6 | Laying |

The dataset includes engineered features derived from time-domain and frequency-domain representations of smartphone motion measurements.

---

## 4. Experimental Methodology

### Phase 1 — Preliminary Data Analysis

The preliminary analysis establishes the statistical foundation for subsequent experiments.

- Dataset integrity and dimensionality verification
- Missing and invalid value detection
- Activity distribution analysis
- Participant distribution analysis
- Feature correlation and redundancy assessment
- Exploratory PCA and explained-variance analysis
- Participant-grouped validation design

### Phase 2 — Experimental Design

A comparative experimental framework was established using three classifiers, two dimensionality reduction techniques, and four reduced-dimensionality budgets.

#### Machine Learning Classifiers

| Classifier | Hyperparameter | Evaluated Values |
|---|---|---|
| Logistic Regression | Regularization parameter C | 0.1, 1, 10 |
| RBF Support Vector Machine | Regularization parameter C | 0.1, 1, 10 |
| k-Nearest Neighbors | Number of neighbors | 5, 15, 25 |

#### Feature Reduction Techniques

| Technique | Description |
|---|---|
| Full-feature baseline | Retains all 561 original features |
| Principal Component Analysis (PCA) | Projects data into a lower-dimensional representation |
| ANOVA F-test | Selects statistically relevant original features |

The reduced-dimensionality budgets are **20, 50, 100, and 200** features or principal components.

#### Experimental Scale

| Parameter | Value |
|---|---:|
| Full-feature control configurations | 3 |
| Reduced-feature configurations | 24 |
| Total configurations | 27 |
| Hyperparameter values per configuration | 3 |
| Cross-validation folds | 5 |
| Total experimental model fits | 405 |

### Phase 3 — Model Evaluation

The selected model is evaluated using the official, independent UCI-HAR testing partition.

Performance indicators include:

- Classification accuracy
- Macro-averaged F1-score
- Precision and recall
- Confusion matrix
- Model training time
- Single-observation inference latency
- Feature dimensionality

---

## 5. Machine Learning Pipeline

```mermaid
flowchart TD
    A[UCI-HAR Smartphone Sensor Dataset] --> B[Exploratory Data Analysis]
    B --> C[Participant-Grouped Cross-Validation]
    C --> D[Feature Standardization]

    D --> E[Full 561 Features]
    D --> F[Principal Component Analysis]
    D --> G[ANOVA Feature Selection]

    E --> H[Classifier Training]
    F --> H
    G --> H

    H --> I[Hyperparameter Optimization]
    I --> J[Performance and Latency Comparison]
    J --> K[Final Model Selection]
    K --> L[Independent Test Set Evaluation]
    L --> M[Results and Engineering Interpretation]
```

Preprocessing and dimensionality reduction are incorporated into machine learning pipelines to reduce the risk of information leakage between training and validation partitions.

---

## 6. Experimental Results

### Model Comparison

| Configuration | Dimensions | CV Macro-F1 | CV Accuracy | Inference Latency |
|---|---:|---:|---:|---:|
| Logistic Regression — Full | 561 | **0.9265** | **92.74%** | **3.76 ms** |
| RBF-SVM — ANOVA-F | 200 | 0.9264 | 92.60% | 4.81 ms |
| Logistic Regression — ANOVA-F | 200 | 0.9205 | 92.20% | 3.97 ms |

### Final Selected Model

The selected configuration was Logistic Regression using all 561 features with a regularization parameter of C = 10.

| Performance Metric | Result |
|---|---:|
| Test accuracy | **95.18%** |
| Test macro-F1 | **0.9512** |
| Cross-validation macro-F1 | 0.9265 |
| Cross-validation standard deviation | 0.0372 |
| Training time | 7.13 s |
| Single-observation inference latency | 3.76 ms |
| Independent test observations | 2,947 |

### Per-Class Classification Performance

| Activity | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| Walking | 0.9404 | 0.9859 | 0.9626 |
| Walking Upstairs | 0.9465 | 0.9384 | 0.9424 |
| Walking Downstairs | 0.9776 | 0.9333 | 0.9549 |
| Sitting | 0.9620 | 0.8758 | 0.9168 |
| Standing | 0.8988 | 0.9680 | 0.9321 |
| Laying | 0.9963 | 1.0000 | 0.9981 |

### Principal Findings

- Logistic Regression achieved strong predictive performance despite its relatively simple model architecture.
- ANOVA-based feature selection reduced dimensionality from 561 to 200 features, representing a **64.35% reduction**.
- The reduced-feature RBF-SVM achieved a cross-validation macro-F1 of 0.9264, nearly identical to the full-feature model.
- Lower dimensionality did not necessarily translate into lower measured inference latency.
- The selected full-feature model achieved 95.18% accuracy on an independent test set.

The reduced-feature configurations were compared through cross-validation; the reported independent test results correspond exclusively to the selected model.

---

## 7. Experimental Validity and Reproducibility

The following measures were incorporated to support the reliability of the experimental findings:

- Participant-grouped five-fold cross-validation
- Consistent experimental partitions
- Training-only preprocessing and feature selection
- Controlled hyperparameter evaluation
- Fixed random seed of 42
- Independent testing on nine unseen participants
- Model integrity verification before and after testing
- Automated generation of performance tables and figures

Model selection employed a one-standard-error performance threshold followed by inference-latency ranking.

---

## 8. Repository Structure

```text
ENGR418_TeamProject8/
│
├── UCI_HAR_Dataset_Project.ipynb
├── UCI_HAR_Dataset_Project_Updated_13_10_2026.ipynb
│
├── activity_labels.txt
├── features.txt
├── features_info.txt
├── UCI HAR Dataset.names
│
├── README.txt
├── README.md
└── LICENSE
```

| File | Description |
|---|---|
| `UCI_HAR_Dataset_Project.ipynb` | Initial project notebook |
| `UCI_HAR_Dataset_Project_Updated_13_10_2026.ipynb` | Updated experimental implementation and evaluation |
| `activity_labels.txt` | Activity classification labels |
| `features.txt` | List of original dataset features |
| `features_info.txt` | Description of feature extraction |
| `README.txt` | Original dataset documentation |
| `LICENSE` | Repository licensing information |

The updated notebook is the recommended entry point for reviewing the project.

---

## 9. Installation and Execution

### Option A — Google Colab (Recommended)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dahlia1384/ENGR418_TeamProject8/blob/main/UCI_HAR_Dataset_Project_Updated_13_10_2026.ipynb)

1. Open the updated notebook in Google Colab.
2. Download the complete dataset from the UCI Machine Learning Repository.
3. Extract and upload the dataset to Google Drive.
4. Mount Google Drive using the first notebook cell.
5. Modify the `DATA_DIR` variable to match the dataset location.
6. Select **Runtime → Run all**.

The notebook generates classification metrics, visualizations, validation results, and experimental comparison tables.

### Option B — Local Execution

Clone the repository:

```bash
git clone https://github.com/dahlia1384/ENGR418_TeamProject8.git
cd ENGR418_TeamProject8
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the environment:

**macOS / Linux**

```bash
source .venv/bin/activate
```

**Windows**

```bash
.venv\Scripts\activate
```

Install the required libraries:

```bash
pip install numpy pandas scipy scikit-learn matplotlib seaborn jupyter joblib threadpoolctl
```

Launch Jupyter Notebook:

```bash
jupyter notebook
```

For local execution, remove or replace the Google Drive mounting cells and modify all dataset and output paths to match your local environment.

---

## 10. Technologies and Tools

| Technology | Application |
|---|---|
| Python | Programming and experimental implementation |
| NumPy | Numerical computation |
| Pandas | Data processing and manipulation |
| SciPy | Scientific computing |
| Scikit-learn | Machine learning and statistical evaluation |
| Matplotlib | Scientific visualization |
| Seaborn | Statistical visualization |
| Jupyter Notebook | Interactive experimental documentation |
| Google Colab | Cloud-based execution |
| Git and GitHub | Version control and collaboration |

---

## 11. Engineering Significance

The findings demonstrate the importance of balancing predictive performance with computational requirements when developing intelligent sensing systems.

Potential applications include:

- Wearable health-monitoring systems
- Embedded machine learning
- Rehabilitation and physiological monitoring
- Internet of Things (IoT) devices
- Edge computing
- Smart activity-tracking systems

Although the experiments provide insight into computational efficiency, deployment on resource-constrained hardware would require additional measurements of memory consumption, energy utilization, feature-extraction costs, and real-time processing performance.

---

## 12. Limitations and Future Work

- Evaluate computational performance on physical embedded hardware.
- Measure memory utilization and energy consumption.
- Investigate additional feature selection techniques.
- Evaluate generalizability across different devices and populations.
- Conduct repeated latency measurements to quantify measurement uncertainty.
- Investigate real-time classification using continuously acquired sensor data.

---

## 13. Team Members and Contributions

| Team Member | Contribution |
|---|---|
| Dahlia Mohammadi | Phase 2 — Experimental Design |
| Kyle Xander Co | Phase 1 — Preliminary Dataset Analysis |
| Ben Zahrul | Contribution pending confirmation |

---

## 14. Use of Artificial Intelligence

As documented in the project notebook, Gemini was used to assist with Python syntax, coding, and file-path troubleshooting. The scope of AI assistance should be interpreted alongside the disclosures provided within the notebook.

---

## 15. References

Anguita, D., Ghio, A., Oneto, L., Parra, X., & Reyes-Ortiz, J. L. (2013). A public domain dataset for human activity recognition using smartphones. *21st European Symposium on Artificial Neural Networks, Computational Intelligence and Machine Learning (ESANN)*, Bruges, Belgium.

Additional resources:

- [UCI Human Activity Recognition Dataset](https://doi.org/10.24432/C54S4K)
- [Scikit-learn Documentation](https://scikit-learn.org/stable/)
- [NumPy Documentation](https://numpy.org/doc/)
- [Pandas Documentation](https://pandas.pydata.org/docs/)

---

## 16. License

The repository contains an Apache 2.0 license. The original UCI-HAR dataset remains subject to its respective licensing and attribution requirements.

---

<div align="center">

**University of British Columbia**

School of Engineering — ENGR 418

Team Project 8 | 2026

*Machine Learning · Intelligent Sensing · Experimental Design*

</div>
