# Breast Cancer Classification 🩺

A machine learning project to classify **breast tumors** as **Benign** or **Malignant** using the **Breast Cancer Wisconsin dataset**.

---

## Dataset Description

The dataset contains **569 samples** and **30 numerical features** extracted from digitized images of cell nuclei.  

Features describe characteristics such as:
- **Radius, Perimeter, Area**
- **Texture, Smoothness, Compactness**
- **Concavity, Concave points, Symmetry**

Each feature is calculated for **Mean**, **Standard Error**, and **Worst** values.  
The dataset has **2 classes**:
- Benign (0) → 357 samples  
- Malignant (1) → 212 samples  

---

## Data Preprocessing

- Dropped irrelevant columns: `id`, `Unnamed: 32`  
- Encoded target variable `diagnosis` as `0 = Benign` and `1 = Malignant`  
- Checked for missing values → none found  
- Split features (`X`) and target (`y`)  
- Performed **train-test split** (`test_size=0.2`, `random_state=42`, `stratify=y`)  
- Standardized features before PCA  

---

## Exploratory Data Analysis (EDA)

- **Class distribution** visualized with bar plots  
- **Feature distributions** visualized with histograms and KDE plots  
- **Outliers** detected using boxplots  
- **Correlation analysis** and heatmaps  
- **Pairplots** of selected important features  
- Identified top features correlated with the target  

---

## Algorithms Implemented

### 1. Gaussian Naive Bayes (from scratch)
- Computed **mean, variance, and prior probabilities** for each class  
- Applied **Gaussian Probability Density Function** for continuous features  
- Predicted class with **highest posterior probability**  
- Baseline Accuracy: **92.1%**

### 2. Feature Selection + Naive Bayes
- Selected top 10 features **most correlated with the target**  
- Accuracy improved to **93.9%**  
- Reduced noise and redundancy, improving generalization

### 3. PCA (Principal Component Analysis) from scratch
- **Mean centering** of features  
- Computed **covariance matrix**  
- Performed **eigen decomposition** to get principal components  
- Tested different `k` values (2, 5, 10, 15, 20)  
- Best performance with `k=5` → Accuracy **90.4%**  
- Visualized **scree plot, explained variance, cumulative variance**, and 2D PCA projection  

---

## Results Summary

| Experiment | Accuracy |
|------------|----------|
| Baseline (All Features) | 0.921 |
| Feature Selection + Naive Bayes | 0.939 |
| PCA  | 0.904 |

**Observations:**
- Feature selection slightly outperformed the baseline  
- PCA reduced dimensionality but slightly decreased accuracy  
- Naive Bayes works effectively due to Gaussian assumption holding approximately  
- Feature selection preserves interpretability, while PCA creates synthetic features  

---

## Visualizations

- **Histograms & KDE** for feature distributions  
- **Boxplots** for outlier detection  
- **Correlation heatmaps** to identify important features  
- **Pairplots** for visual class separability  
- **PCA 2D projection** for dimensionality reduction visualization  

---

## Libraries Used

- `numpy`  
- `pandas`  
- `matplotlib`  
- `seaborn`  
- `sklearn.metrics` (for evaluation metrics only)  

---

## Conclusion

This project demonstrates a complete **machine learning workflow**:
1. Data preprocessing & cleaning  
2. Exploratory data analysis (EDA)  
3. Gaussian Naive Bayes implementation from scratch  
4. Feature selection & dimensionality reduction  
5. Model evaluation & visualization  

Feature selection provided the **best classification performance**, while PCA successfully reduced dimensions but slightly reduced accuracy. This highlights the trade-off between **interpretability** and **dimensionality reduction**.

---
