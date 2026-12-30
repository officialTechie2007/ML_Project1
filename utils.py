"""
utils.py
--------
Reusable utility functions for the California Housing regression project.

Purpose
-------
1. Load prepared CSV datasets and create training, CV and test splits.
2. Build leakage-safe preprocessing and regression pipelines.
3. Compare training and CV RMSE across feature sets.
4. Study Ridge regularization strength (alpha).
5. Study the effect of training-set size using learning curves.
6. Plot training and CV RMSE curves.

Important
---------
- The target column defaults to "median_house_value".
- The four original count features are excluded; their log-transformed
  counterparts are retained.
- Preprocessing is fitted on training data only through sklearn Pipeline.
- All reported errors are ordinary RMSE (not MSE / 2).
- The test set is returned by prepare_dataset(), but is not used by the
  experiment functions for model selection.
"""

# ======================================================================
# 1. IMPORT LIBRARIES
# ======================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


# ======================================================================
# 2. DATASET PREPARATION
# ======================================================================

def prepare_dataset(
    filename,
    target_column="median_house_value",
    test_size=0.20,
    cv_size=0.20,
    random_state=80
):
    """
    Load a prepared CSV, select features, and split it into train, CV and
    test sets.

    The original total_rooms, total_bedrooms, population and households
    columns are excluded. Their log-transformed counterparts are retained.

    Parameters
    ----------
    filename : str
        Path to the prepared CSV file.
    target_column : str, default="median_house_value"
        Name of the target variable.
    test_size : float, default=0.20
        Fraction of the complete dataset reserved for testing.
    cv_size : float, default=0.20
        Fraction of the complete dataset reserved for cross-validation.
    random_state : int, default=80
        Random seed for reproducible splitting.

    Returns
    -------
    x_train, y_train, x_cv, y_cv, x_test, y_test : numpy.ndarray
        The three data splits, returned as NumPy arrays.
    """

    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")

    if not 0 < cv_size < 1:
        raise ValueError("cv_size must be between 0 and 1.")

    if test_size + cv_size >= 1:
        raise ValueError("test_size + cv_size must be less than 1.")

    # Load the prepared dataset.
    data = pd.read_csv(filename)

    # Original features replaced by log-transformed counterparts.
    original_features = [
        "total_rooms",
        "total_bedrooms",
        "population",
        "households",
        "median_income"
    ]

    log_features = [
        "total_rooms_log",
        "total_bedrooms_log",
        "population_log",
        "households_log",
        "median_income_log"
    ]

    # Validate the target and required transformed features.
    if target_column not in data.columns:
        raise ValueError(
            f"Target column '{target_column}' not found in {filename}."
        )

    missing_features = [
        feature for feature in log_features
        if feature not in data.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing required log-transformed features: {missing_features}"
        )

    # Exclude original features and separate X from y.
    columns_to_drop = [
        target_column,
        *[col for col in original_features if col in data.columns]
    ]

    x = data.drop(columns=columns_to_drop)
    y = data[target_column]

    # First, reserve the test set.
    x_train_cv, x_test, y_train_cv, y_test = train_test_split(
        x,
        y,
        test_size=test_size,
        random_state=random_state
    )

    # cv_size is defined as a fraction of the complete dataset.
    # Convert it to a fraction of the remaining train + CV data.
    cv_fraction_of_remaining = cv_size / (1 - test_size)

    # Split the remaining data into training and CV sets.
    x_train, x_cv, y_train, y_cv = train_test_split(
        x_train_cv,
        y_train_cv,
        test_size=cv_fraction_of_remaining,
        random_state=random_state
    )

    return (
        x_train.to_numpy(),
        y_train.to_numpy(),
        x_cv.to_numpy(),
        y_cv.to_numpy(),
        x_test.to_numpy(),
        y_test.to_numpy()
    )


# ======================================================================
# 3. COMMON MODEL / ERROR HELPERS
# ======================================================================

def _make_pipeline(model, degree=1):
    """
    Create a preprocessing + regression pipeline.

    1. Scale the original input features.
    2. Generate polynomial features.
    3. Scale the expanded polynomial features.
    4. Fit the supplied regression model.

    Every transformer is fitted only on the data passed to fit(), preventing
    information from the CV or test sets from leaking into preprocessing.

    Parameters
    ----------
    model : sklearn estimator
        Regression estimator, e.g. LinearRegression() or Ridge().
    degree : int, default=1
        Polynomial degree.
    """

    if not isinstance(degree, int) or degree < 1:
        raise ValueError("degree must be a positive integer.")

    return Pipeline([
        ("input_scaler", StandardScaler()),
        ("poly", PolynomialFeatures(
            degree=degree,
            include_bias=False
        )),
        ("poly_scaler", StandardScaler()),
        ("model", clone(model))
    ])


def _calculate_errors(model, x_train, y_train, x_cv, y_cv):
    """
    Fit a model and return training and CV RMSE.

    The model is fitted on the training data only. The CV set is used only
    for evaluation.
    """

    model.fit(x_train, y_train)

    # Training RMSE.
    yhat_train = model.predict(x_train)
    train_rmse = np.sqrt(
        mean_squared_error(y_train, yhat_train)
    )

    # Cross-validation RMSE.
    yhat_cv = model.predict(x_cv)
    cv_rmse = np.sqrt(
        mean_squared_error(y_cv, yhat_cv)
    )

    return train_rmse, cv_rmse


def plot_train_cv_errors(
    x_values,
    train_errors,
    cv_errors,
    title,
    xlabel,
    baseline=None,
    x_tick_labels=None,
    log_x=False
):
    """
    Plot training and CV RMSE against an experimental parameter.

    x_values may represent polynomial degree, Ridge alpha, training-set
    size, or another parameter being investigated.
    """

    plt.figure(figsize=(10, 6))

    plt.plot(
        x_values,
        train_errors,
        marker="o",
        linewidth=2,
        label="Training RMSE"
    )

    plt.plot(
        x_values,
        cv_errors,
        marker="o",
        linewidth=2,
        label="CV RMSE"
    )

    if baseline is not None:
        plt.axhline(
            y=baseline,
            linestyle="--",
            color="red",
            label="Baseline RMSE"
        )

    if x_tick_labels is not None:
        plt.xticks(x_values, x_tick_labels)

    if log_x:
        plt.xscale("log")

    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("Root Mean Squared Error (RMSE)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


# ======================================================================
# 4. FEATURE-SET VARIATION
# ======================================================================

def train_plot_diff_datasets(
    model,
    files,
    degree=1,
    baseline=None,
    target_column="median_house_value",
    test_size=0.20,
    cv_size=0.20,
    random_state=80
):
    """
    Compare training and CV RMSE across multiple prepared feature datasets.

    Each item in `files` should be a dictionary such as:
        {
            "filename": "Data/dataset_modified2.csv",
            "label": "Feature set 2"
        }

    The same split settings are used for each dataset. The test sets are
    not used for model selection.

    Returns
    -------
    dict
        Labels and corresponding training/CV RMSE values.
    """

    labels = []
    train_rmses = []
    cv_rmses = []

    for file in files:

        # Load and split the current feature dataset.
        (
            x_train, y_train,
            x_cv, y_cv,
            x_test, y_test
        ) = prepare_dataset(
            file["filename"],
            target_column=target_column,
            test_size=test_size,
            cv_size=cv_size,
            random_state=random_state
        )

        # Build a fresh pipeline for this feature set.
        model_pipeline = _make_pipeline(model, degree=degree)

        # Fit on training data and evaluate on training + CV data.
        train_rmse, cv_rmse = _calculate_errors(
            model_pipeline,
            x_train, y_train,
            x_cv, y_cv
        )

        labels.append(file["label"])
        train_rmses.append(train_rmse)
        cv_rmses.append(cv_rmse)

    # Plot the comparison.
    x_positions = np.arange(len(labels))

    plot_train_cv_errors(
        x_positions,
        train_rmses,
        cv_rmses,
        title="Feature Set vs. Training and CV RMSE",
        xlabel="Feature set",
        baseline=baseline,
        x_tick_labels=labels
    )

    return {
        "labels": labels,
        "train_rmses": train_rmses,
        "cv_rmses": cv_rmses
    }


# ======================================================================
# 5. REGULARIZATION PARAMETER VARIATION (RIDGE REGRESSION)
# ======================================================================

def train_plot_reg_params(
    reg_params,
    x_train,
    y_train,
    x_cv,
    y_cv,
    degree=1,
    baseline=None
):
    """
    Study the effect of Ridge regularization strength (alpha / lambda).

    A separate Ridge model and preprocessing pipeline are created for every
    regularization value.

    Parameters
    ----------
    reg_params : list or array
        Positive alpha values to evaluate.
    degree : int, default=1
        Polynomial degree. Keep this modest when using many input features.

    Returns
    -------
    dict
        Alpha values and corresponding training/CV RMSE values.
    """

    reg_params = list(reg_params)

    if not reg_params:
        raise ValueError("reg_params must contain at least one alpha value.")

    if any(alpha <= 0 for alpha in reg_params):
        raise ValueError("All Ridge alpha values must be positive.")

    train_rmses = []
    cv_rmses = []

    for reg_param in reg_params:

        # Create a Ridge model for the current regularization value.
        ridge_model = Ridge(alpha=reg_param)

        # Build a fresh preprocessing + model pipeline.
        model_pipeline = _make_pipeline(
            ridge_model,
            degree=degree
        )

        # Train and evaluate.
        train_rmse, cv_rmse = _calculate_errors(
            model_pipeline,
            x_train, y_train,
            x_cv, y_cv
        )

        train_rmses.append(train_rmse)
        cv_rmses.append(cv_rmse)

    # Plot alpha against training and CV RMSE.
    plot_train_cv_errors(
        reg_params,
        train_rmses,
        cv_rmses,
        title="Ridge Regularization Parameter vs. Training and CV RMSE",
        xlabel="Regularization parameter (alpha)",
        baseline=baseline,
        log_x=True
    )

    return {
        "reg_params": reg_params,
        "train_rmses": train_rmses,
        "cv_rmses": cv_rmses
    }


# ======================================================================
# 6. TRAINING SAMPLE SIZE VARIATION (LEARNING CURVE)
# ======================================================================

def train_plot_learning_curve(
    model,
    x_train,
    y_train,
    x_cv,
    y_cv,
    degree=1,
    sample_percents=None,
    baseline=None,
    random_state=80
):
    """
    Study how training and CV RMSE change as training-set size grows.

    For every percentage:
    - A subset of the training data is used to fit the model.
    - Training RMSE is calculated on that same subset.
    - CV RMSE is calculated on the complete, unchanged CV set.

    Training indices are shuffled once using a fixed random seed. The
    resulting subsets are nested, so each larger subset includes the
    observations used in the preceding smaller subset.

    Returns
    -------
    dict
        Training sample counts and corresponding training/CV RMSE values.
    """

    if sample_percents is None:
        sample_percents = [
            10, 20, 30, 40, 50,
            60, 70, 80, 90, 100
        ]

    sample_percents = list(sample_percents)

    if not sample_percents:
        raise ValueError("sample_percents must not be empty.")

    if any(percent <= 0 or percent > 100
           for percent in sample_percents):
        raise ValueError(
            "Every sample percentage must be greater than 0 and at most 100."
        )

    # Convert inputs to NumPy arrays.
    x_train = np.asarray(x_train)
    y_train = np.asarray(y_train)
    x_cv = np.asarray(x_cv)
    y_cv = np.asarray(y_cv)

    # Shuffle training indices once for reproducible, nested subsets.
    rng = np.random.default_rng(random_state)
    shuffled_indices = rng.permutation(len(x_train))

    num_samples_train = []
    train_rmses = []
    cv_rmses = []

    for percent in sample_percents:

        # Select the required fraction of the training data.
        n_samples = max(
            1,
            round(len(x_train) * (percent / 100.0))
        )

        subset_indices = shuffled_indices[:n_samples]

        x_train_sub = x_train[subset_indices]
        y_train_sub = y_train[subset_indices]

        # Create a fresh pipeline for the current sample size.
        model_pipeline = _make_pipeline(
            model,
            degree=degree
        )

        # Fit on the current training subset.
        model_pipeline.fit(x_train_sub, y_train_sub)

        # Training RMSE on the subset used for fitting.
        yhat_train = model_pipeline.predict(x_train_sub)
        train_rmse = np.sqrt(
            mean_squared_error(y_train_sub, yhat_train)
        )

        # CV RMSE on the complete, unchanged CV set.
        yhat_cv = model_pipeline.predict(x_cv)
        cv_rmse = np.sqrt(
            mean_squared_error(y_cv, yhat_cv)
        )

        num_samples_train.append(n_samples)
        train_rmses.append(train_rmse)
        cv_rmses.append(cv_rmse)

    # Plot learning curves.
    plot_train_cv_errors(
        num_samples_train,
        train_rmses,
        cv_rmses,
        title="Training Sample Size vs. Training and CV RMSE",
        xlabel="Number of training examples",
        baseline=baseline
    )

    return {
        "num_samples_train": num_samples_train,
        "train_rmses": train_rmses,
        "cv_rmses": cv_rmses
    }
