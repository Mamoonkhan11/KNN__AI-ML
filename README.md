# Task 6: K-Nearest Neighbors (KNN) Classification

## Overview

This project demonstrates the implementation of the **K-Nearest Neighbors (KNN)** algorithm for classification tasks using the **Iris dataset**. The objective is to understand how KNN works, experiment with different values of *K*, and evaluate model performance using accuracy, confusion matrix, and decision boundaries.

---

## Dataset Information

The dataset contains 150 samples from three species of Iris flowers, each with four features:

| Feature       | Description                                  |
| ------------- | -------------------------------------------- |
| SepalLengthCm | Sepal length in centimeters                  |
| SepalWidthCm  | Sepal width in centimeters                   |
| PetalLengthCm | Petal length in centimeters                  |
| PetalWidthCm  | Petal width in centimeters                   |
| Species       | Target label (Setosa, Versicolor, Virginica) |

---

## Folder Structure

```
KNN__AI-ML/
│
├── Data/
│   └── data.csv                   
│
├── notebooks/
│   └── KNN_Classification.ipynb   # Optional notebook for EDA and experiments
│
├── src/
│   ├── data_loader.py             
│   ├── model.py                   
│   ├── evaluate.py                
│   └── utils.py                   
│
├── outputs/
│   ├── accuracy_vs_k.png          
│   ├── decision_boundary.png      
│   ├── confusion_matrix.png       
│   └── report.txt                 
│
├── requirements.txt               
└── main.py                        
```

---

## Features

* Load and preprocess the Iris dataset (handle scaling and encoding)
* Train **KNN** model for multiple values of *K*
* Compare model accuracies and select the optimal *K*
* Visualize:

  * Confusion Matrix
  * Accuracy vs K plot
  * Decision Boundary (for first two features)

---

## Installation

1. **Clone the repository:**

```bash
git clone https://github.com/Mamoonkhan11/KNN__AI-ML
cd KNN__AI-ML
```

2. **Create and activate a virtual environment:**

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate
```

3. **Install dependencies:**

```bash
pip install -r requirements.txt
```

---

## Usage

1. **Run the main script:**

```bash
python main.py
```

2. **Adjust dataset or K range:**

* Modify the dataset path in `main.py` if needed.
* Change the K range in `main.py` (default: 1–20).

3. **Output files:**

* Accuracy graph (`Outputs/accuracy_vs_k.png`)
* Confusion matrix (`Outputs/confusion_matrix.png`)
* Decision boundary (`Outputs/decision_boundary.png`)

---

## Visualizations

**Accuracy vs K:**

![Accuracy vs K](Outputs/accuracy_vs_k.png)

**Confusion Matrix:**

![Confusion Matrix](Outputs/confusion_matrix.png)

**Decision Boundary:**

![Decision Boundary](Outputs/decision_boundary.png)

---

## Dependencies

* Python >= 3.12
* pandas
* numpy
* scikit-learn
* matplotlib
* seaborn

Install with:

```bash
pip install -r requirements.txt
```

---