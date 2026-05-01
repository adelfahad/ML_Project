# Spam E-mail Detection using Decision Trees

A comprehensive Machine Learning project to classify email messages as either **Spam** or **Non-Spam** using the UCI `Spambase` dataset. This repository contains the full exploratory data analysis (EDA), data preprocessing, and decision tree optimization including pruning and class imbalance handling.

## 📊 Dataset Overview

The dataset originates from the UCI Machine Learning Repository and contains 4,601 email instances.

- **Non-Spam (0):** 2,788 instances (60.6%)
- **Spam (1):** 1,813 instances (39.4%)
- **Number of Attributes:** 58 (57 continuous features, 1 nominal class label)
  - **48 attributes:** `word_freq_WORD` (frequency of specific words)
  - **6 attributes:** `char_freq_CHAR` (frequency of specific characters like `!`, `$`)
  - **3 attributes:** `capital_run_length` (statistics regarding uninterrupted sequences of capital letters)

---

## 🛠️ Project Workflow

The implementation is outlined in the `spam_detection_decision_tree.ipynb` notebook and follows this systematic approach:

```mermaid
graph TD
    A[Data Exploration & EDA] --> B[Data Preprocessing & Normalization]
    B --> C[Decision Tree Baseline Training]
    C --> D[Model Tuning & Pruning]
    D --> E[Class Imbalance Handling via SMOTE]
    E --> F[Performance Evaluation & Comparison]
```

### 1. Data Exploration and Visualization
- Analysis of the target class distribution.
- Identification of the top features by variance and Gini importance.
- Correlation analysis of continuous attributes.

### 2. Preprocessing & Normalization
- Splitting the dataset into train and test sets.
- Evaluating baseline decision trees with and without data normalization.

### 3. Model Tuning & Pruning
- Training an unpruned, overfit decision tree.
- Grid search over tree depths to find the optimal maximum depth (`depth=7`).
- Pruning the tree to minimize overfitting and maximize generalization.

### 4. Handling Class Imbalance
- Evaluating performance on the imbalanced test set.
- Utilizing SMOTE (Synthetic Minority Over-sampling Technique) to balance classes and retrain the pruned tree.

---

## 📈 Model Performance & Results

Below is the comparative performance across all experimental settings evaluated on the test set:

| Model Configuration | Accuracy | Precision | Recall | F1-Score |
| :--- | :--- | :--- | :--- | :--- |
| **Baseline (No Normalization)** | 0.9077 | 0.8737 | 0.8953 | 0.8844 |
| **With Normalization** | 0.9077 | 0.8737 | 0.8953 | 0.8844 |
| **Overfit (No Depth Limit)** | 0.9077 | 0.8737 | 0.8953 | 0.8844 |
| **Pruned (depth=7)** | **0.9229** | **0.9171** | 0.8843 | **0.9004** |
| **Imbalanced Original** | **0.9229** | **0.9171** | 0.8843 | **0.9004** |
| **SMOTE Balanced** | 0.9088 | 0.8974 | 0.8678 | 0.8824 |

> [!TIP]
> The **Pruned Decision Tree (depth=7)** achieved the highest performance in terms of Accuracy (92.29%) and F1-Score (90.04%), successfully preventing the overfitting seen in deeper trees.

---

## 🚀 How to Run locally

### Prerequisites
Make sure you have the following installed:
- Python 3.8+
- Jupyter Notebook or JupyterLab
- Relevant libraries: `numpy`, `pandas`, `matplotlib`, `seaborn`, `scikit-learn`, `imbalanced-learn`

### Setup Instructions
1. Clone or download this repository.
2. Ensure `spambase.data`, `spambase.names`, and `spambase.DOCUMENTATION` are located in the same working directory as the notebook.
3. Open the Jupyter Notebook:
   ```bash
   jupyter notebook spam_detection_decision_tree.ipynb
   ```
4. Run all cells sequentially to view visualizations and metrics.
