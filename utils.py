"""
utils.py
--------
Utility functions for the California Housing regression project.

Purpose
-------
This file contains reusable helpers for:
1. Loading and splitting prepared CSV datasets.
2. Comparing training and cross-validation errors across feature sets.
3. Studying the effect of the Ridge regularization parameter (lambda / alpha).
4. Studying the effect of training-set size (learning curves).
5. Plotting training and CV error curves.

The structure follows the stanadrd-style workflow: small, focused functions;
clear section comments; and plotting/training logic kept outside the notebook.

Important:
- The target is assumed to be the LAST column unless target_column is supplied.
- All preprocessing is fitted on the training data only, then applied to CV data.
- Errors are reported as ordinary Mean Squared Error (MSE), not MSE / 2.
"""

# ======================================================================
# 1. IMPORT LIBRARIES
# ======================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


# ======================================================================
# 2. DATASET PREPARATION
# ======================================================================

def prepare_dataset(
    filename,
    target_column=None,
    test_size=0.20,
    cv_size=0.20,
    random_state=80
):
    """
    Load a CSV file and split it into training, CV and test sets.

    Parameters
    ----------
    filename : str
        Path to the CSV file.
    target_column : str or None, default=None
        Name of the target column. If None, the last column is used.
    test_size : float, default=0.20
        Fraction of the complete dataset reserved for the test set.
    cv_size : float, default=0.20
        Fraction of the complete dataset reserved for the CV set.
    random_state : int, default=80
        Random seed for reproducible splitting.

    Returns
    -------
    x_train, y_train, x_cv, y_cv, x_test, y_test
        NumPy arrays for the three data splits.
    """

    # Load the prepared dataset.
    data = pd.read_csv(filename)

    # Separate input features (X) and target (y).
    if target_column is None:
        x = data.iloc[:, :-1]
        y = data.iloc[:, -1]
    else:
        if target_column not in data.columns:
            raise ValueError(
                f"Target column '{target_column}' was not found in {filename}."
            )
        x = data.drop(columns=[target_column])
        y = data[target_column]

    # First, separate the test set.
    x_train_cv, x_test, y_train_cv, y_test = train_test_split(
        x,
        y,
        test_size=test_size,
        random_state=random_state
    )

    # Calculate the CV fraction relative to the remaining train + CV data.
    cv_fraction_of_remaining = cv_size / (1 - test_size)

    # Split the remaining data into training and cross-validation sets.
    x_train, x_cv, y_train, y_cv = train_test_split(
        x_train_cv,
        y_train_cv,
        test_size=cv_fraction_of_remaining,
        random_state=random_state
    )

    # Return NumPy arrays to keep the interface consistent with sklearn.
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

    PolynomialFeatures is included so the same helper can be used for
    degree-1 linear regression and low-degree polynomial regression.

    StandardScaler is fitted only on the data passed to Pipeline.fit().
    """

    return Pipeline([
        ("poly", PolynomialFeatures(degree=degree, include_bias=False)),
        ("scaler", StandardScaler()),
        ("model", clone(model))
    ])


def _calculate_errors(model, x_train, y_train, x_cv, y_cv):
    """Fit a model and return its training and CV MSE."""

    model.fit(x_train, y_train)

    # Training error.
    yhat_train = model.predict(x_train)
    train_mse = mean_squared_error(y_train, yhat_train)

    # Cross-validation error.
    yhat_cv = model.predict(x_cv)
    cv_mse = mean_squared_error(y_cv, yhat_cv)

    return train_mse, cv_mse


def plot_train_cv_mses(
    x_values,
    train_mses,
    cv_mses,
    title,
    xlabel,
    baseline=None,
    x_tick_labels=None,
    log_x=False
):
    """
    Plot training and CV MSE against a varying parameter.

    x_values may represent polynomial degree, regularization strength,
    number of training examples, or any other experiment parameter.
    """

    plt.figure(figsize=(10, 6))

    plt.plot(
        x_values, train_mses,
        marker="o", label="Training MSE"
    )
    plt.plot(
        x_values, cv_mses,
        marker="o", label="CV MSE"
    )

    if baseline is not None:
        plt.axhline(
            y=baseline,
            linestyle="--",
            label="Baseline"
        )

    if x_tick_labels is not None:
        plt.xticks(x_values, x_tick_labels)

    if log_x:
        plt.xscale("log")

    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("Mean Squared Error (MSE)")
    plt.legend()
    plt.grid(alpha=0.25)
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
    target_column=None,
    test_size=0.20,
    cv_size=0.20,
    random_state=80
):
    """
    Compare training and CV errors for multiple prepared feature datasets.

    Each item in `files` should be a dictionary, for example:
        {
            "filename": "data/modified1.csv",
            "label": "Selected feature set",
            "linestyle": "-"
        }

    All datasets are evaluated using the same model configuration and
    the same train/CV/test split settings. The function compares feature
    sets; it does not use the test set for model selection.

    Returns
    -------
    results : dict
        Dictionary containing labels and corresponding train/CV MSEs.
    """

    labels = []
    train_mses = []
    cv_mses = []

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
        train_mse, cv_mse = _calculate_errors(
            model_pipeline,
            x_train, y_train,
            x_cv, y_cv
        )

        labels.append(file["label"])
        train_mses.append(train_mse)
        cv_mses.append(cv_mse)

    # Plot the comparison.
    x_positions = np.arange(len(labels))

    plot_train_cv_mses(
        x_positions,
        train_mses,
        cv_mses,
        title="Feature Set vs. Training and CV Error",
        xlabel="Feature set",
        baseline=baseline,
        x_tick_labels=labels
    )

    return {
        "labels": labels,
        "train_mses": train_mses,
        "cv_mses": cv_mses
    }


# ======================================================================
# 5. REGULARIZATION PARAMETER VARIATION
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

    A separate Ridge model and preprocessing pipeline are created for
    every regularization value.

    Parameters
    ----------
    reg_params : list or array
        Positive alpha values to evaluate.
    degree : int, default=1
        Polynomial degree. Keep this low for a dataset with many features.

    Returns
    -------
    results : dict
        Regularization values and corresponding training/CV MSEs.
    """

    train_mses = []
    cv_mses = []

    for reg_param in reg_params:

        # Create a Ridge model for the current regularization value.
        ridge_model = Ridge(alpha=reg_param)

        # Build a fresh preprocessing + model pipeline.
        model_pipeline = _make_pipeline(
            ridge_model,
            degree=degree
        )

        # Train and evaluate.
        train_mse, cv_mse = _calculate_errors(
            model_pipeline,
            x_train, y_train,
            x_cv, y_cv
        )

        train_mses.append(train_mse)
        cv_mses.append(cv_mse)

    # Plot lambda / alpha against training and CV error.
    plot_train_cv_mses(
        reg_params,
        train_mses,
        cv_mses,
        title="Regularization Parameter vs. Training and CV Error",
        xlabel="Regularization parameter (alpha)",
        baseline=baseline,
        log_x=True
    )

    return {
        "reg_params": list(reg_params),
        "train_mses": train_mses,
        "cv_mses": cv_mses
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
    Study how training and CV errors change as the training-set size grows.

    For every percentage:
    - A subset of the training data is used to fit the model.
    - Training MSE is calculated on that subset.
    - CV MSE is calculated on the FULL CV set.

    The training rows are shuffled once using a fixed random seed, so
    smaller subsets are not simply dependent on the original CSV order.

    Returns
    -------
    results : dict
        Number of training examples and corresponding training/CV MSEs.
    """

    if sample_percents is None:
        sample_percents = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]

    # Convert inputs to NumPy arrays.
    x_train = np.asarray(x_train)
    y_train = np.asarray(y_train)
    x_cv = np.asarray(x_cv)
    y_cv = np.asarray(y_cv)

    # Shuffle training indices once for reproducible, nested subsets.
    rng = np.random.default_rng(random_state)
    shuffled_indices = rng.permutation(len(x_train))

    num_samples_train = []
    train_mses = []
    cv_mses = []

    for percent in sample_percents:

        # Select the required fraction of the training data.
        n_samples = max(1, round(len(x_train) * (percent / 100.0)))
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

        # Calculate training MSE on the subset used for fitting.
        yhat_train = model_pipeline.predict(x_train_sub)
        train_mse = mean_squared_error(y_train_sub, yhat_train)

        # Evaluate CV error on the complete, unchanged CV set.
        yhat_cv = model_pipeline.predict(x_cv)
        cv_mse = mean_squared_error(y_cv, yhat_cv)

        num_samples_train.append(n_samples)
        train_mses.append(train_mse)
        cv_mses.append(cv_mse)

    # Plot learning curves.
    plot_train_cv_mses(
        num_samples_train,
        train_mses,
        cv_mses,
        title="Training Sample Size vs. Training and CV Error",
        xlabel="Number of training examples",
        baseline=baseline
    )

    return {
        "num_samples_train": num_samples_train,
        "train_mses": train_mses,
        "cv_mses": cv_mses
    }
