# Machine Learning Assignment 3

**Course:** Machine Learning  
**Student:** Om Dinesh Dhande  M26CSE014
**Institute:** Indian Institute of Technology Jodhpur  
**Dataset:** CIFAR-10  


## Overview

This repository contains the implementation and experimental results for Machine Learning Assignment 3 using the CIFAR-10 dataset.

The assignment explores different machine learning and deep learning techniques, including Multi-Layer Perceptrons (MLPs), Convolutional Neural Networks (CNNs), Autoencoders, Support Vector Machines (SVMs), and clustering algorithms.

The experiments focus on model comparison, image classification, feature learning, representation learning, and evaluation of generalisation performance.

## Assignment Contents

### Question 1 – MLP and Memorisation

- Investigating why MLPs perform poorly on image classification.
- Comparing different MLP architectures and input representations.
- Studying learning versus memorisation.
- Evaluating training and validation performance.

### Question 2 – CNN and Image Classification

- CNN-based image classification.
- Comparing CNN and MLP performance.
- Studying the effects of image occlusion and pixel permutation.
- Analysing classification performance under different conditions.

### Question 3 – Autoencoders and Representation Learning

- Implementing autoencoders.
- Exploring different bottleneck dimensions.
- Studying image reconstruction.
- Evaluating denoising autoencoders.
- Analysing learned representations.

### Question 4 – SVM and Clustering

- Implementing Support Vector Machine experiments.
- Comparing different SVM configurations.
- Analysing support vectors.
- Performing clustering experiments.
- Evaluating clustering performance using contingency tables and visualisations.

## Dataset

**CIFAR-10**

CIFAR-10 consists of:
- 60,000 colour images.
- Image dimensions: 32 × 32 × 3.
- 10 object classes.
- 50,000 training images.
- 10,000 official test images.

The dataset is available at:

https://www.cs.toronto.edu/~kriz/cifar.html

Dataset files are excluded from this repository to avoid uploading large binary files.

## Technologies Used

- Python
- PyTorch
- Torchvision
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn
- SciPy
- Joblib

## Repository Structure

```text
ML-Assignment-3/
│
├── Question1/
│   ├── Solution1.py
│   └── q1_results/
│
├── Question2/
│   ├── Solution2.py
│   ├── Solution2_memory_fixed.py
│   └── q2_results/
│
├── Question3/
│   ├── Solution3.py
│   └── q3_results/
│
├── Question4/
│   ├── Solution4.py
│   ├── Solution4_memory_fixed.py
│   └── Q4_results/
│
├── Solution4.py
├── .gitignore
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/omdhande/ML-Assignment-3.git
cd ML-Assignment-3
```

Install the required libraries:

```bash
pip install torch torchvision numpy pandas scikit-learn matplotlib seaborn scipy joblib
```

## Execution

Run individual assignment solutions:

```bash
python Question1/Solution1.py
python Question2/Solution2.py
python Question3/Solution3.py
python Question4/Solution4.py
```

Note: Some experiments require downloading CIFAR-10 and may take considerable time depending on the hardware.

## Results

Experimental outputs, including accuracy comparisons, training curves, reconstruction visualisations, confusion matrices, and clustering analysis, are organised in the respective question result directories.

## Important Notes

- No pretrained neural networks or foundation models are used.
- Experiments use the CIFAR-10 dataset.
- Training, validation, and official test data are handled according to the assignment requirements.
- Large datasets and trained model checkpoints are excluded from Git tracking.

## Author

**Om Dinesh Dhande**  
M.Tech – Computer Science and Engineering  
Indian Institute of Technology Jodhpur

GitHub: [@omdhande](https://github.com/omdhande)
