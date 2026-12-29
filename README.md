# California Housing Price Prediction — Regression, Model Evaluation & Bias-Variance Analysis

An end-to-end Machine Learning project focused on understanding regression, feature engineering, polynomial models, regularization, and the fundamental bias-variance trade-off through systematic experimentation on the California Housing dataset.

Rather than focusing solely on predictive accuracy, this project emphasizes understanding how different modelling decisions influence training performance, cross-validation performance, model complexity, and generalization.

---

## 1. Project Overview

The primary objective of this project is to develop a regression-based predictive model for estimating median house values in California and experimentally investigate the factors affecting its predictive performance.

The project follows a structured Machine Learning workflow, starting from exploratory data analysis and feature engineering, progressing towards regression model development, and finally conducting extensive experiments to understand and address underfitting and overfitting.

### Key Objectives

- Perform comprehensive Exploratory Data Analysis (EDA).
- Identify data quality issues and understand feature distributions.
- Apply feature engineering and appropriate transformations.
- Implement Linear and Polynomial Regression models.
- Investigate the influence of polynomial degree on model complexity.
- Study the effects of different feature combinations.
- Implement Ridge Regression and analyse regularization strength.
- Experimentally investigate underfitting and overfitting.
- Understand the influence of training sample size through learning curves.
- Evaluate models using appropriate regression metrics.

---

## 2. Dataset Information

**Dataset:** California Housing Prices

**Source:** [California Housing Prices — Kaggle](https://www.kaggle.com/datasets/camnugent/california-housing-prices)

The dataset contains information about housing characteristics and demographic attributes across different California districts.

**Target Variable:** `median_house_value`

The objective is to predict the median house value using the available independent features.

### Dataset Files

The project maintains multiple prepared dataset versions to investigate the influence of different feature configurations.

| Dataset | Description |
|---|---|
| `dataset_original.csv` | Original California Housing dataset. |
| `dataset_modified1.csv` | First engineered feature configuration. |
| `dataset_modified2.csv` | Second engineered feature configuration. |
| `dataset_modified3.csv` | Third engineered feature configuration. |
| `dataset_modified4.csv` | Fourth engineered feature configuration. |

These modified datasets are used throughout the project to compare different feature representations and their influence on regression performance.

---

## 3. Project Structure

```text
ML_Proj1/
│
├── Data/
│   ├── dataset_original.csv
│   ├── dataset_modified1.csv
│   ├── dataset_modified2.csv
│   ├── dataset_modified3.csv
│   └── dataset_modified4.csv
│
├── 01_Data_Preprocessing_EDA.ipynb
│
├── 02_Model_Training.ipynb
│
├── 03_Model_Evaluation_Bias_Variance.ipynb
│
├── utils.py
│
├── requirements.txt
│
├── README.md
│
├── LICENSE
│
└── .gitignore
```

---

# 4. Project Workflow & Notebook Description

The project is divided into three major Jupyter notebooks, each addressing a different stage of the Machine Learning development process.

## Notebook 1 — Data Preprocessing & Exploratory Data Analysis

**File:** `01_Data_Preprocessing_EDA.ipynb`

This notebook focuses on understanding the dataset, identifying data quality issues, exploring feature relationships, and preparing different feature configurations for subsequent modelling experiments.

### 4.1 Data Loading & Initial Inspection

- Import the required Python libraries.
- Load the original California Housing dataset.
- Inspect dataset dimensions, column names, and data types.
- Examine the initial structure using Pandas inspection methods.

### 4.2 Data Quality Assessment

- Identify missing values across different features.
- Investigate duplicate observations.
- Examine data consistency and potential quality issues.
- Understand the statistical characteristics of the dataset.

### 4.3 Exploratory Data Analysis

**Univariate Analysis**

- Analyse individual feature distributions.
- Use histograms and KDE plots to understand distribution patterns.
- Examine box plots to identify potential outliers.
- Investigate the distribution of the target variable.

**Bivariate Analysis**

- Explore relationships between independent variables and the target.
- Use scatter plots and other appropriate visualizations.
- Investigate possible nonlinear relationships.

**Multivariate Analysis**

- Examine correlations among numerical features.
- Visualize correlation matrices using heatmaps.
- Identify potential multicollinearity and redundant information.

### 4.4 Feature Engineering

Feature engineering is performed to improve the representation of the available information.

**Log Transformation**

The following features are transformed using `np.log1p()`:

- `total_rooms`
- `total_bedrooms`
- `population`
- `households`

The corresponding transformed features are:

- `total_rooms_log`
- `total_bedrooms_log`
- `population_log`
- `households_log`

The transformation is:

$$
X_{\text{log}} = \log(1+X)
$$

This helps reduce right-skewness and compress large numerical values.

**Additional Feature Creation**

Three additional ratio-based features are generated:

1. `rooms_per_household`
2. `bedrooms_per_room`
3. `population_per_household`

These features provide additional information about housing characteristics and demographic composition.

### 4.5 Feature Configuration Preparation

Multiple modified datasets are generated with different feature combinations.

The purpose is to investigate whether transformed features and additional engineered information contribute to improved predictive performance.

**Outcome:** Prepared datasets (`modified1` to `modified4`) for subsequent regression experiments.

---

## Notebook 2 — Model Training & Polynomial Regression

**File:** `02_Model_Training.ipynb`

This notebook introduces regression modelling and investigates how model complexity influences predictive performance.

The primary focus is on Linear Regression, Polynomial Regression, and the relationship between training and cross-validation errors.

### 4.6 Dataset Preparation

- Load the prepared feature datasets.
- Separate independent variables ($X$) and target variable ($y$).
- Divide the data into training, cross-validation, and test sets.
- Apply feature scaling using training data statistics.
- Maintain consistent evaluation methodology.

### 4.7 Linear Regression

Implement the fundamental Linear Regression model:

$$
\hat{y} = w^T X + b
$$

where:

- $X$ represents the input feature vector.
- $w$ represents the model coefficients.
- $b$ represents the intercept.
- $\hat{y}$ represents the predicted target value.

Investigate the model's predictive performance using appropriate evaluation metrics.

### 4.8 Regression Evaluation Metrics

The following metrics are used to evaluate model performance:

**Mean Absolute Error (MAE)**

$$
MAE = \frac{1}{m}\sum_{i=1}^{m}|y_i-\hat{y}_i|
$$

**Mean Squared Error (MSE)**

$$
MSE = \frac{1}{m}\sum_{i=1}^{m}(y_i-\hat{y}_i)^2
$$

**Root Mean Squared Error (RMSE)**

$$
RMSE = \sqrt{MSE}
$$

**Coefficient of Determination ($R^2$)**

$$
R^2 = 1 -
\frac{\sum_{i=1}^{m}(y_i-\hat{y}_i)^2}
{\sum_{i=1}^{m}(y_i-\bar{y})^2}
$$

**Adjusted $R^2$**

$$
R_{\text{adj}}^2 =
1-(1-R^2)\frac{m-1}{m-p-1}
$$

where $m$ represents the number of observations and $p$ represents the number of independent features.

### 4.9 Polynomial Regression

Investigate nonlinear relationships by introducing polynomial features.

The general polynomial regression representation is:

$$
\hat{y} = b + \sum_i w_i x_i
+ \sum_{i,j} w_{ij}x_ix_j + \cdots
$$

Different polynomial degrees are investigated to understand how increasing model flexibility affects predictive performance.

Experiments include:

- Polynomial degree variation.
- Training and cross-validation error comparison.
- Analysis of model complexity.
- Visualization of polynomial degree against prediction error.

### 4.10 Bias-Variance Trade-off Introduction

Analyse how model complexity influences training and cross-validation errors.

The primary observations include:

- Underfitting when the model is insufficiently flexible.
- Improved predictive performance with appropriate model complexity.
- Overfitting when additional complexity reduces training error but deteriorates generalization.

**Outcome:** Establishing the regression modelling foundation and identifying the importance of balancing model complexity and generalization.

---

## Notebook 3 — Model Evaluation & Bias-Variance Analysis

**File:** `03_Model_Evaluation_Bias_Variance.ipynb`

This is the main experimental notebook of the project.

The objective is to investigate different approaches to diagnosing and addressing high bias and high variance through systematic experiments.

The experiments are divided into two major categories.

### A. Diagnosing and Addressing High Bias (Underfitting)

High bias occurs when a model is insufficiently flexible to capture the underlying patterns in the training data.

Three experiments are conducted.

#### Experiment 1 — Polynomial Degree Variation

**Datasets:**
- `dataset_modified1.csv`
- `dataset_modified2.csv`

**Model:** Linear Regression

**Polynomial Degrees:** 1, 2, 3, 4

**Objective:**

Investigate how increasing polynomial degree influences model complexity and predictive performance across different feature configurations.

**Analysis:**

- Compare training and CV RMSE for different polynomial degrees.
- Observe the reduction in training error as model flexibility increases.
- Investigate when increasing polynomial complexity starts deteriorating generalization.
- Compare the behaviour of two different feature configurations.

#### Experiment 2 — Feature Set Variation

**Datasets:**
- `dataset_modified1.csv`
- `dataset_modified2.csv`
- `dataset_modified3.csv`

**Model:** Linear Regression

**Polynomial Degree:** 1 (Fixed)

**Objective:**

Investigate how introducing additional features influences the learning capability and predictive performance of a relatively simple regression model.

**Analysis:**

- Compare different feature configurations.
- Examine changes in training RMSE and CV RMSE.
- Identify whether additional features provide meaningful predictive information.
- Investigate the relationship between feature selection and generalization.

#### Experiment 3 — Regularization Parameter Variation

**Dataset:** `dataset_modified2.csv`

**Model:** Ridge Regression

**Polynomial Degree:** 1 (Fixed)

**Regularization Parameter ($\alpha$):**

$$
\alpha = [1000,100,10,1,0.1,0.01,0.001]
$$

**Objective:**

Understand how reducing regularization strength influences model flexibility and predictive performance.

**Analysis:**

- Investigate the effects of strong regularization.
- Observe the changes in training and CV RMSE.
- Examine whether excessive regularization introduces high bias.
- Identify the influence of regularization strength on generalization.

### B. Diagnosing and Addressing High Variance (Overfitting)

High variance occurs when a model fits the training observations excessively well but performs poorly on unseen data.

Three experiments are conducted.

#### Experiment 4 — Regularization Parameter Variation

**Dataset:** `dataset_modified4.csv`

**Model:** Ridge Regression

**Polynomial Degree:** 1 (Fixed)

**Regularization Parameter ($\alpha$):**

$$
\alpha = [0.001,0.01,0.1,1,10,100,1000]
$$

**Objective:**

Investigate whether increasing Ridge regularization can control model complexity and improve generalization.

**Analysis:**

- Compare performance under different regularization strengths.
- Observe the effect of coefficient shrinkage.
- Examine changes in training and CV errors.
- Investigate whether stronger regularization reduces variance or introduces excessive bias.

#### Experiment 5 — Feature Set Variation

**Datasets:**
- `dataset_modified4.csv`
- `dataset_modified3.csv`
- `dataset_modified2.csv`

**Model:** Linear Regression

**Polynomial Degree:** 2 (Fixed)

**Objective:**

Investigate whether reducing unnecessary or excessive feature complexity can help control overfitting and improve generalization.

**Analysis:**

- Begin with the largest feature configuration.
- Progressively reduce the feature set.
- Compare training and cross-validation RMSE.
- Examine whether removing features improves generalization.
- Investigate the relationship between feature-space complexity and model variance.

#### Experiment 6 — Training Sample Size Variation (Learning Curve)

**Dataset:** `dataset_modified4.csv`

**Model:** Linear Regression

**Polynomial Degree:** 1 (Fixed)

**Training Sample Percentages:**

$$
[10,20,30,40,50,60,70,80,90,100]
$$

**Objective:**

Investigate how increasing the number of training observations influences model variance and generalization performance.

**Analysis:**

- Train models using progressively larger subsets of training data.
- Calculate training and CV RMSE for each subset.
- Maintain a fixed cross-validation set.
- Generate learning curves.
- Examine the