# California Housing Price Prediction — Regression, Model Evaluation & Bias-Variance Analysis

An end-to-end Machine Learning project focused on understanding regression, feature engineering, polynomial models, regularization, and the fundamental bias-variance trade-off through systematic experimentation on the California Housing dataset.

Rather than focusing solely on predictive accuracy, this project emphasizes understanding how different modelling decisions influence training performance, cross-validation performance, model complexity, and generalization.

---

## Google Colab Notebooks

The complete project is available in Google Colab for interactive execution and experimentation.

| Notebook | Description | Colab |
|---|---|---|
| 01 | Data Preprocessing & EDA | [Open in Colab](https://colab.research.google.com/github/officialTechie2007/ML_Project1/blob/main/01_Data_Preprocessing_EDA.ipynb) |
| 02 | Model Training | [Open in Colab](https://colab.research.google.com/github/officialTechie2007/ML_Project1/blob/main/02_Model_Training.ipynb) |
| 03 | Model Evaluation & Bias-Variance Analysis | [Open in Colab](https://colab.research.google.com/github/officialTechie2007/ML_Project1/blob/main/03_Model_Evaluation_Bias_Variance.ipynb) |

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

Feature engineering is performed to improve the representation of available information and investigate its impact on regression performance.

**Log Transformation**

The following five numerical features are transformed using `np.log1p()`:

- `total_rooms`
- `total_bedrooms`
- `population`
- `households`
- `median_income`

The corresponding transformed features are:

- `total_rooms_log`
- `total_bedrooms_log`
- `population_log`
- `households_log`
- `median_income_log`

The transformation is:

$$
X_{\text{log}} = \log(1+X)
$$

This helps reduce positive skewness and compress extreme numerical values.

**Outlier Treatment**

After distribution transformation, the IQR method is applied to the five log-transformed features. Extreme observations are capped using the calculated lower and upper boundaries (Winsorization), rather than removing entire records.

**Additional Feature Creation**

Three ratio-based features are also introduced:

- `rooms_per_household`
- `bedrooms_per_room`
- `population_per_household`

These features provide meaningful housing characteristics derived from existing numerical attributes.

The resulting feature configurations are used in subsequent experiments to investigate the effects of feature representation and additional feature engineering on regression performance.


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
\hat{y} = b + \sum_i w_i x_i + \sum_{i,j} w_{ij} x_i x_j + \cdots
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
- Examine the convergence behaviour of training and cross-validation errors.

**Outcome:** A comprehensive experimental investigation of underfitting, overfitting, feature selection, regularization, and learning curves.

---

# 5. Utility Module — `utils.py`

To maintain code modularity, reusability, and readability, a separate Python utility module has been developed.

Instead of repeatedly implementing preprocessing, model training, error calculation, and visualization in every experiment, common operations are centralized into reusable functions.

### Architecture of the Utility Module

| Section | Function | Purpose |
|---|---|---|
| Dataset Preparation | `prepare_dataset()` | Load datasets and create train, CV, and test splits. |
| Common Pipeline | `_make_pipeline()` | Apply standardization, polynomial transformation, and regression. |
| Error Calculation | `_calculate_errors()` | Calculate training and CV RMSE. |
| Visualization | `plot_train_cv_errors()` | Plot training and CV RMSE against experimental parameters. |
| Feature Variation | `train_plot_diff_datasets()` | Compare different feature configurations. |
| Regularization Variation | `train_plot_reg_params()` | Study Ridge regularization strength. |
| Learning Curve | `train_plot_learning_curve()` | Investigate training sample-size variation. |

### Preprocessing Pipeline

The utility module implements the following preprocessing sequence:

$$
X \rightarrow \text{StandardScaler}
$$

$$
\rightarrow \text{PolynomialFeatures}
$$

$$
\rightarrow \text{StandardScaler}
$$

$$
\rightarrow \text{Regression Model}
$$

The transformations are implemented through Scikit-learn's `Pipeline`, ensuring that preprocessing parameters are learned from training data only.

### Advantages

- Code reusability and modularity.
- Consistent preprocessing and evaluation.
- Reduced code duplication.
- Easier experimentation with different datasets and parameters.
- Leakage-safe model training and evaluation.

---

# 6. Technologies & Libraries Used

| Technology | Purpose |
|---|---|
| Python | Primary programming language. |
| NumPy | Numerical operations and array manipulation. |
| Pandas | Dataset loading, cleaning, and manipulation. |
| Matplotlib | Data visualization and experimental plotting. |
| Seaborn | Exploratory data visualization. |
| Scikit-learn | Regression models, preprocessing, pipelines, and evaluation. |
| Jupyter Notebook | Interactive experimentation and documentation. |
| Git & GitHub | Version control and project management. |

---

# 7. Key Machine Learning Concepts Explored

Throughout this project, the following concepts are explored practically:

1. Exploratory Data Analysis and Feature Engineering.
2. Data Transformation and Feature Scaling.
3. Linear Regression and Polynomial Regression.
4. Model Complexity and Generalization.
5. Training, Cross-Validation, and Test Sets.
6. Underfitting and High Bias.
7. Overfitting and High Variance.
8. Bias-Variance Trade-off.
9. Ridge Regression and L2 Regularization.
10. Feature Selection and Feature Representation.
11. Learning Curves and Training Sample Size.
12. Regression Evaluation Metrics.

---

# 8. Key Experimental Takeaways

The experiments highlight several important observations:

- Increasing polynomial degree can improve predictive performance initially, but excessive complexity may cause severe overfitting.
- Adding more features does not necessarily improve generalization.
- Strong regularization can restrict model flexibility and introduce high bias.
- Removing unnecessary features can substantially improve generalization in polynomial models.
- Increasing training sample size can reduce variance and improve predictive stability.
- The best model configuration should be selected using cross-validation performance rather than training performance alone.

An important principle throughout the project is that experimental results should be interpreted based on actual observations rather than forcing them to follow theoretical expectations.

---

# 9. Installation & Execution

### Prerequisites

- Python 3.10 or later.
- Jupyter Notebook or VS Code with Jupyter support.
- Git.

### Step 1 — Clone the Repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
```

### Step 2 — Navigate to the Project Directory

```bash
cd ML_Proj1
```

### Step 3 — Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment:

**Windows:**

```bash
.venv\Scripts\activate
```

**Linux / macOS:**

```bash
source .venv/bin/activate
```

### Step 4 — Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 5 — Run the Notebooks

Execute the notebooks in the following order:

1. `01_Data_Preprocessing_EDA.ipynb`
2. `02_Model_Training.ipynb`
3. `03_Model_Evaluation_Bias_Variance.ipynb`

Ensure that the `Data/` directory contains the required CSV files and that `utils.py` is accessible from the notebooks.

---

# 10. Final Project Summary

This project provides a practical exploration of the complete regression modelling workflow, from initial dataset understanding and feature engineering to model training, evaluation, and experimental bias-variance analysis.

The emphasis is not simply on obtaining the lowest possible prediction error, but on understanding why a model performs well or poorly under different configurations.

Through polynomial degree variation, feature-set comparison, Ridge regularization, and learning-curve analysis, the project demonstrates how different modelling decisions influence predictive performance and generalization.

**The central takeaway is that successful Machine Learning modelling is not merely about increasing model complexity or minimizing training error; it is about finding an appropriate balance between model flexibility, available information, regularization, and generalization.**

---

## Author

**Akinchan Nayek**

Instrumentation & Electronics Engineering  
Jadavpur University

**Interests:** Machine Learning | Deep Learning | Data Science | Generative AI

---

*This project was developed as an intermediate-level hands-on exploration of regression modelling, experimental model evaluation, and the bias-variance trade-off.*