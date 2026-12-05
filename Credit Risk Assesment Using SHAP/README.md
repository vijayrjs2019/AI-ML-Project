# Credit Risk Assessment -- Credit Ledger

An AI-powered credit risk assessment application for evaluating consumer
loan applications. The project combines a machine learning
classification model with a web application to estimate the likelihood
of credit risk and present prediction results.

## Project Overview

**Credit Ledger** is a consumer-loan underwriting application. It uses
applicant information to generate a credit-risk prediction and a
probability score that can support an underwriting review.

The machine learning workflow includes data preparation, model
selection, hyperparameter tuning, probability calibration, and
deployment through a FastAPI backend.

> **Important:** This application provides a model-based risk estimate.
> It should support, not replace, responsible human underwriting and
> lending decisions.

## Key Features

-   **Credit Risk Prediction** -- Classifies a loan application using a
    trained XGBoost classification model.
-   **Risk Probability** -- Returns class probabilities using
    `predict_proba`.
-   **Model Selection** -- Uses `RandomizedSearchCV` to search for
    suitable XGBoost hyperparameters.
-   **Hyperparameter Tuning** -- Uses cross-validation and
    `average_precision` scoring during model selection.
-   **Probability Calibration** -- Uses `CalibratedClassifierCV` with
    sigmoid calibration and five-fold cross-validation to improve the
    reliability of predicted probabilities.
-   **Model Evaluation** -- Supports evaluation of classification
    performance and predicted probabilities.
-   **API-Based Inference** -- Uses FastAPI to load the trained model
    and serve predictions.
-   **Model Explainability** -- The deployed project is associated with
    SHAP-based credit-risk assessment; include explanation screens or
    SHAP plots here if they are implemented in your application.

## Machine Learning Workflow

1.  **Data Preparation** -- Prepare the applicant dataset and separate
    input features from the target label.
2.  **Train/Test Split** -- Split the available data into training and
    testing sets.
3.  **Model Configuration** -- Configure an `XGBClassifier` and its
    hyperparameter search space.
4.  **Hyperparameter Search** -- Run `RandomizedSearchCV` with
    cross-validation and `scoring="average_precision"`.
5.  **Best Estimator Selection** -- Retrieve the selected estimator
    using `random_search.best_estimator_`.
6.  **Probability Calibration** -- Fit `CalibratedClassifierCV` using
    `method="sigmoid"` and `cv=5`.
7.  **Evaluation** -- Evaluate the final model on held-out test data.
    Keep the test set separate from model fitting and tuning.
8.  **Deployment** -- Load the trained model in the FastAPI application
    and use it to generate predictions.

## Model Details

  Component                     Approach
  ----------------------------- ------------------------------------------
  Classification algorithm      XGBoost (`XGBClassifier`)
  Hyperparameter optimization   `RandomizedSearchCV`
  Search scoring                Average Precision
  Cross-validation for search   Configured through the `cv` parameter
  Probability calibration       `CalibratedClassifierCV`
  Calibration method            Sigmoid
  Calibration folds             5
  Prediction output             Class prediction and class probabilities

The calibrated estimator is the final prediction model. The calibration
wrapper should be saved and loaded consistently with its underlying
estimator and preprocessing steps.

## Technology Stack

-   **Python** -- Core programming language
-   **XGBoost** -- Gradient-boosted classification model
-   **Scikit-learn** -- Model selection, cross-validation, and
    probability calibration
-   **Pandas / NumPy** -- Data handling and numerical operations
-   **Joblib** -- Serialization of compatible Python objects
-   **FastAPI** -- Model-serving API
-   **Uvicorn** -- ASGI development server
-   **SHAP** -- Model explainability, where enabled in the application

## Application

**Application name:** Credit Ledger

**Purpose:** An underwriting desk for consumer loan applications.

**Deployed application:**\
https://credit-risk-assessment-using-shap.onrender.com/

## Run the FastAPI Backend Locally

### 1. Clone the repository

``` bash
git clone <your-repository-url>
cd <your-project-folder>
```

### 2. Create and activate a virtual environment

Windows PowerShell:

``` powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

Windows Command Prompt:

``` bat
python -m venv venv
venv\Scripts\activate
```

### 3. Install dependencies

If the project contains a `requirements.txt` file:

``` bash
python -m pip install -r requirements.txt
```

Otherwise, install the packages used by the backend and add the
complete, tested dependency list to `requirements.txt`:

``` bash
python -m pip install fastapi uvicorn xgboost scikit-learn pandas numpy joblib
```

### 4. Start the API

``` bash
python -m uvicorn main:app --reload --port 8000
```

The local API will be available at:

``` text
http://127.0.0.1:8000
```

If FastAPI's interactive documentation is enabled, open:

``` text
http://127.0.0.1:8000/docs
```

## Model and Dependency Compatibility

The model was developed with the following versions in the training
environment:

  Package          Version
  -------------- ---------
  Python           3.13.18
  Scikit-learn       1.6.1
  XGBoost            3.4.1
  Joblib             1.6.0

Use compatible dependency versions when loading serialized
Scikit-learn/XGBoost objects. Pickle/Joblib files containing XGBoost
estimators can be sensitive to library and runtime compatibility. For
portable XGBoost booster storage, XGBoost's native JSON model format is
an alternative; any surrounding preprocessing and
probability-calibration components must also be preserved.

## Repository Structure

The exact structure depends on the files included in your repository. A
typical layout is:

``` text
credit-risk-assessment/
├── main.py
├── requirements.txt
├── credit_model.py
├── models/
│   └── trained-model-files
└── README.md
```

Update this example to match the actual folders and model filenames in
your repository.

## Notes

-   Use the same feature names, feature order, and preprocessing at
    training and inference time.
-   Evaluate final performance on a held-out test set that was not used
    for hyperparameter tuning or calibration.
-   Do not treat a predicted probability as a guaranteed outcome or an
    automatic lending decision.
-   Do not commit API keys, credentials, private applicant information,
    or other secrets to source control.

## Future Improvements

-   Add clear model-performance metrics from the held-out test set.
-   Document the dataset source, target definition, and input features.
-   Add API request/response examples based on the actual FastAPI
    endpoints.
-   Add screenshots of the Credit Ledger interface and model
    explanations.
-   Document SHAP explanation outputs and their interpretation if
    available in the application.
