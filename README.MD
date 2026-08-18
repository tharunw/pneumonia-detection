# Pneumonia Detection from Chest X-Ray Images

## Overview

This project explores the use of **deep learning and medical image analysis** to classify chest X-ray images into two categories:

- **Normal (Class 0)**
- **Pneumonia (Class 1)**

The project is divided into two major stages:

1. **Exploratory Data Analysis (EDA)** – understanding the image dataset, class distribution, pixel intensities, and spatial variation.
2. **Pneumonia Classification** – developing and evaluating a baseline Convolutional Neural Network (CNN) using PyTorch.

The analysis also investigates **class imbalance, overfitting, learning-rate selection, epoch selection, and training reproducibility**.

> **Note:** This project is intended for educational and research purposes. The model is not a clinical diagnostic system and should not be used for medical diagnosis.

---

## Project Objectives

- Understand the structure of the chest X-ray dataset.
- Analyze the distribution of Normal and Pneumonia images.
- Examine image dimensions, data types, and pixel-intensity ranges.
- Identify visual and statistical differences between the two classes.
- Build a baseline CNN for binary image classification.
- Investigate the effect of learning rate and number of epochs.
- Analyze overfitting using training and validation curves.
- Evaluate the model using accuracy, balanced accuracy, and a confusion matrix.
- Improve reproducibility by controlling random seeds.

---

## Dataset

The project uses a **PneumoniaMNIST-derived 64 × 64 chest X-ray dataset** stored in NumPy `.npz` format.

The dataset contains separate:

- Training set
- Validation set
- Test set

Images are grayscale chest X-rays with a resolution of **64 × 64 pixels**.

### Classes

| Label | Class |
|---|---|
| 0 | Normal |
| 1 | Pneumonia |

The training analysis identified a significant class imbalance:

- **Normal:** 1,214 images (~26%)
- **Pneumonia:** 3,494 images (~74%)

Because of this imbalance, accuracy alone is not sufficient to judge model performance. The project therefore also considers **balanced accuracy and the confusion matrix**.

---

## Exploratory Data Analysis

The `EDA.ipynb` notebook investigates the dataset before model training.

### 1. Dataset Structure

The analysis verifies:

- Available arrays in the `.npz` dataset
- Training, validation, and test dimensions
- Label dimensions
- Unique class labels
- Image data type
- Pixel-intensity range

### 2. Visual Inspection

Representative Normal and Pneumonia X-rays are visualized to understand the differences between the classes.

The analysis observes that Pneumonia images can exhibit increased opacity/cloudiness in the lung regions compared with Normal images.

### 3. Class Distribution

The project identifies the imbalance between the two classes and explains why relying only on standard accuracy can be misleading.

### 4. Pixel Intensity Analysis

Statistical analysis is performed using:

- Mean pixel intensity
- KDE distributions
- Box plots
- Class-wise average images

The analysis shows a shift toward higher average pixel intensities for the Pneumonia class.

### 5. Spatial Variance Analysis

A per-pixel standard-deviation heatmap is used to understand how image regions vary across patients.

The analysis highlights differences in:

- Lung fields
- Central chest/spinal region
- Image borders and corners

### 6. Inter-Class Pixel Differences

The absolute difference between the average Normal and Pneumonia images is calculated to identify regions where the two classes differ most strongly.

---

## Deep Learning Pipeline

The classification stage uses **PyTorch**.

### Data Preparation

The normalized `.npz` dataset is loaded and converted into PyTorch tensors.

The image tensors are reshaped to include a channel dimension:

```text
(N, 1, 64, 64)
```

where:

- `N` = number of images
- `1` = grayscale channel
- `64 × 64` = image dimensions

The labels are converted to integer tensors.

### DataLoader

PyTorch `TensorDataset` and `DataLoader` are used to create mini-batches.

The training DataLoader uses:

```text
Batch size = 64
Shuffle = True
```

Validation and test loaders use:

```text
Batch size = 64
Shuffle = False
```

---

## Baseline CNN

A custom CNN is implemented using `torch.nn.Module`.

### Architecture

```text
Input
  │
  ├── Conv2D: 1 → 16 filters
  ├── ReLU
  ├── MaxPooling
  │
  ├── Conv2D: 16 → 32 filters
  ├── ReLU
  ├── MaxPooling
  │
  ├── Flatten
  ├── Linear: 8192 → 128
  ├── ReLU
  └── Linear: 128 → 2
       │
       ├── Normal
       └── Pneumonia
```

The convolutional layers extract spatial features from the X-rays, while the fully connected layers perform the final classification.

---

## Model Training

The model is trained using:

- **Loss function:** Cross Entropy Loss
- **Optimizer:** Adam
- **Initial learning rate:** `0.001`
- **Batch size:** `64`

The project evaluates the model on the validation set during training and subsequently evaluates it on the official test set.

---

## Hyperparameter Investigation

The notebook investigates the effect of the number of epochs at different learning rates.

### Learning Rate = 0.001

The analysis identifies approximately **20 epochs** as a safer training point based on the loss trajectory.

### Learning Rate = 0.002

The loss curve suggests an earlier optimum around **11 epochs**, followed by stronger signs of overfitting.

Based on the comparison, the project favors a more conservative configuration using:

```text
Learning Rate = 0.001
Epochs = 20
```

---

## Overfitting Analysis

Training and validation accuracy/loss curves are used to study the relationship between model learning and overfitting.

The project demonstrates that:

- Training performance can continue improving while validation performance deteriorates.
- The optimal epoch is not necessarily the epoch with the highest training accuracy.
- Epoch selection should consider validation behavior.

The notebook also observes substantial variation between unseeded runs, demonstrating the importance of reproducibility in neural-network experiments.

---

## Reproducibility

A deterministic seed-setting function is introduced using:

- Python `random`
- NumPy
- PyTorch CPU
- PyTorch CUDA
- CuDNN deterministic settings
- `PYTHONHASHSEED`

The experiments subsequently use:

```text
Random Seed = 42
```

This helps reduce variation caused by random initialization and mini-batch ordering.

---

## Model Evaluation

The model is evaluated using multiple metrics rather than accuracy alone.

### Standard Accuracy

Measures the proportion of correctly classified images.

### Balanced Accuracy

Provides a more informative metric for the imbalanced dataset by considering performance across both classes.

### Confusion Matrix

The confusion matrix shows:

- True Negatives
- False Positives
- False Negatives
- True Positives

For a medical classification problem, particular attention should be paid to **False Negatives**, where a Pneumonia case is incorrectly classified as Normal.

---

## Key Findings

The project demonstrates several important observations:

1. The dataset has a substantial **class imbalance**, with Pneumonia cases making up roughly three-quarters of the training data.
2. Pneumonia images show a measurable shift in average pixel intensity compared with Normal images.
3. Spatial analysis indicates that class-related differences are concentrated largely within the lung regions.
4. A simple baseline CNN can learn useful visual representations from the chest X-rays.
5. Increasing the number of epochs indefinitely can lead to **overfitting**.
6. Learning rate affects how quickly the model converges and when overfitting begins.
7. Unseeded experiments can produce noticeably different results.
8. Deterministic seeding improves the reproducibility of the experiments.
9. Because of class imbalance, **balanced accuracy and confusion-matrix analysis should complement standard accuracy**.

---

## Project Structure

```text
Pneumonia-Detection/
│
├── EDA.ipynb
├── Pneumonia_classification.ipynb
│
├── data/
│   ├── pneumoniamnist_64.npz
│   └── pneumoniamnist_normalized.npz
│
├── outputVisuals/
│   ├── EDA/
│   └── Classification/
│
└── README.md
```

> Update the folder names above if your actual GitHub repository uses different names.

---

## Technologies Used

### Programming
- Python

### Data Analysis
- NumPy
- Pandas
- Matplotlib
- Seaborn

### Deep Learning
- PyTorch
- Torchvision / PyTorch ecosystem

### Machine Learning Evaluation
- Scikit-learn

### Development Environment
- Jupyter Notebook
- Git
- GitHub

---

## Workflow

```text
Chest X-Ray Dataset
        │
        ▼
   Data Loading
        │
        ▼
 Exploratory Data Analysis
        │
        ├── Dataset Structure
        ├── Class Distribution
        ├── Image Visualization
        ├── Pixel Analysis
        └── Spatial Analysis
        │
        ▼
   Data Preparation
        │
        ▼
   PyTorch Tensors
        │
        ▼
     DataLoader
        │
        ▼
    Baseline CNN
        │
        ▼
 Model Training
        │
        ├── Learning Rate Analysis
        ├── Epoch Analysis
        └── Overfitting Analysis
        │
        ▼
 Reproducible Training
        │
        ▼
     Evaluation
        │
        ├── Accuracy
        ├── Balanced Accuracy
        └── Confusion Matrix
```

---

## Limitations

- The project uses a relatively low image resolution of **64 × 64 pixels**.
- The dataset is class-imbalanced.
- Only a baseline CNN architecture is implemented in the current notebook.
- Model performance can vary depending on random initialization and training configuration.
- The model has not been validated for real-world clinical deployment.
- Medical diagnosis requires clinical expertise and substantially broader validation.

---

## Future Improvements

Possible extensions include:

- Class-weighted loss or other imbalance-handling techniques.
- Data augmentation.
- Batch Normalization.
- Dropout and other regularization methods.
- Early stopping.
- Learning-rate scheduling.
- More advanced CNN architectures.
- Transfer learning using pretrained networks.
- ROC-AUC and precision-recall analysis.
- More extensive reproducibility experiments across multiple random seeds.
- External validation on independent datasets.
- Model interpretability techniques such as Grad-CAM.

---

## Conclusion

This project presents an end-to-end workflow for **chest X-ray pneumonia classification**, beginning with exploratory image analysis and progressing to a PyTorch-based CNN classifier.

The EDA demonstrates measurable differences between Normal and Pneumonia images, particularly in their pixel-intensity distributions and spatial characteristics. The classification experiments further highlight the importance of appropriate epoch selection, overfitting analysis, class-aware evaluation metrics, and reproducibility.

Overall, the project provides a practical foundation for understanding how **deep learning can be applied to medical image classification** while also demonstrating the challenges involved in evaluating models on imbalanced medical datasets.