# Cardiovascular Risk Factors and Mortality Analytics

An end-to-end data analytics and machine learning project that analyzes cardiovascular risk factors and predicts mortality using SAS, Python, and Machine Learning.

## Project Overview

This project focuses on analyzing cardiovascular health data to identify important risk factors associated with mortality and build predictive machine learning models.

It combines statistical analysis, data visualization, predictive modeling, experiment tracking, automated CI/CD workflows, Docker containerization, and an interactive Streamlit application.

The project follows a data analytics and MLOps workflow to make model development, evaluation, and deployment more organized and reproducible.

## Key Features

- Data understanding, cleaning, and preprocessing using SAS
- Exploratory Data Analysis (EDA) and statistical analysis
- Interactive dashboard development using SAS Visual Analytics
- Machine learning using four classification algorithms
- Stratified 5-fold cross-validation
- Automated model comparison and selection
- MLflow experiment tracking
- Data validation and model performance quality gates
- GitHub Actions CI/CD automation
- Docker image creation and publishing to GitHub Container Registry
- Interactive mortality prediction using Streamlit
- Single-record and batch CSV prediction

## Technology Stack

| Category | Technologies |
|---|---|
| Data Analytics | SAS, SAS Visual Analytics |
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Visualization | Matplotlib, SAS Visual Analytics |
| Experiment Tracking | MLflow |
| Model Persistence | Joblib |
| Web Application | Streamlit |
| CI/CD | GitHub Actions |
| Containerization | Docker |
| Container Registry | GitHub Container Registry (GHCR) |
| Testing | Pytest |
| Version Control | Git, GitHub |

## Project Architecture

```text
                 Cardiovascular Dataset
                          |
                          v
              Data Understanding & Cleaning
                          |
                          v
                   SAS Analytics
                          |
              +-----------+-----------+
              |                       |
              v                       v
         Statistical Analysis    SAS Dashboard
              |
              v
       Python ML Pipeline
              |
              v
       Data Preprocessing
              |
              v
       Train/Test Split
              |
              v
     Stratified 5-Fold Cross Validation
              |
              v
       Model Comparison
              |
              v
       Best Model Selection
              |
              v
        MLflow Tracking
              |
              v
       Model Evaluation
              |
              v
       Performance Quality Gate
              |
              v
       GitHub Actions CI/CD
              |
              v
        Docker Image Build
              |
              v
         GitHub Container Registry
              |
              v
       Streamlit Application
              |
              v
        Mortality Prediction
```

## Dataset Description

The project uses the `HEART_FEATURES.csv` dataset.

- Total records: 5,209
- Total columns: 34
- Target variable: `MORTALITY`
- Alive class: 0
- Dead class: 1

### Selected Predictors

The machine learning pipeline uses ten predictors:

1. AGEATSTART
2. SEX
3. HEIGHT
4. WEIGHT
5. MRW
6. DIASTOLIC
7. SYSTOLIC
8. SMOKING
9. CHOLESTEROL
10. BMI

The target variable is `MORTALITY`.

Data preprocessing includes missing-value imputation, numerical scaling, and categorical encoding.

## Machine Learning Models

Four classification algorithms are evaluated:

1. Logistic Regression
2. Decision Tree
3. Random Forest
4. Gradient Boosting

### Model Evaluation

The project uses stratified 5-fold cross-validation on the training dataset.

Models are compared using:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC

The best model is selected based on cross-validation Recall, followed by F1-score and ROC-AUC as tie-breakers.

The selected model is evaluated on a separate holdout test dataset.

### Generated Outputs

The machine learning pipeline generates:

- `Cross_Validation_Results.csv`
- `Model_Comparison.csv`
- `Final_Model_Metrics.csv`
- `Final_Model_Predictions.csv`
- `Logistic_Regression_Coefficients.csv`
- `Confusion_Matrix.png`
- `ROC_Curve.png`
- `best_model.joblib`

## MLflow Experiment Tracking

MLflow is integrated into the machine learning pipeline to track model experiments.

For each of the four algorithms, the pipeline records:

- Model parameters
- Cross-validation metrics
- Holdout test metrics
- Trained model artifacts

**Experiment name:** `Cardiovascular-Mortality-Analytics`

**Tracking database:** `outputs/mlflow.db`

This provides a record of model experiments and allows comparison between different algorithms.

## Data Validation and Quality Gates

The project includes a separate data validation module to check dataset quality before model training.

Validation covers:

- Required column availability
- Missing-value checks
- Target variable validation
- Data type and value checks
- Dataset consistency

A data validation report is generated as:

`Data_Validation_Report.csv`

### Model Performance Quality Gate

The GitHub Actions workflow checks minimum model performance thresholds:

| Metric | Minimum Threshold |
|---|---:|
| Accuracy | 0.65 |
| Recall | 0.65 |
| F1-score | 0.60 |
| ROC-AUC | 0.75 |

If a required metric falls below its threshold, the quality gate fails and prevents subsequent workflow steps from running.

## CI/CD Pipeline

GitHub Actions automates the machine learning workflow.

The pipeline includes:

1. Repository checkout
2. Python environment setup
3. Dependency installation
4. Python syntax validation
5. Python code quality checks
6. Automated testing
7. Machine learning model training
8. Model performance quality gate
9. Sample-record inference
10. Model artifact upload
11. Docker image build and publishing
12. Versioned GitHub Releases for tagged versions

This helps maintain consistency and reduces manual work during model development and delivery.

## Docker Containerization

The project includes a Dockerfile to package the Streamlit application and its Python dependencies into a reproducible container image.

The image is published to GitHub Container Registry.

**Container image:**

`ghcr.io/sohamtarwade5203-netizen/cardiovascular-risk-analytics:latest`

Pull the image:

```bash
docker pull ghcr.io/sohamtarwade5203-netizen/cardiovascular-risk-analytics:latest
```

Run the container:

```bash
docker run -p 8501:8501 ghcr.io/sohamtarwade5203-netizen/cardiovascular-risk-analytics:latest
```

Open the application:

`http://localhost:8501`

## Streamlit Web Application

The project provides an interactive web application for mortality prediction.

### Features

- Individual patient-record input
- Mortality class prediction
- Model-estimated probability of the Dead class
- Batch CSV upload
- Batch prediction results
- Downloadable prediction output

**Live Application:**

[Open Cardiovascular Risk Analytics](https://cardiovascular-risk-analytics-lp8aigw44ucbxk6wchj6y.streamlit.app/)

## Repository Structure

```text
Cardiovascular-Risk-Analytics/
│
├── .github/
│   └── workflows/
│       ├── ml-pipeline.yml
│       └── predict-on-demand.yml
│
├── Python/
│   ├── __init__.py
│   ├── Predictive_Modelling_CICD.py
│   ├── data_validation.py
│   └── predict.py
│
├── SAS/
│   ├── 01_Data_Understanding_Quality_Assessment.sas
│   ├── 02_Data_Cleaning.sas
│   ├── 03_Feature_Engineering.sas
│   ├── 04_Exploratory_Data_Analysis.sas
│   ├── 05_Statistical_Analysis.sas
│   └── 06_Dashboard.sas
│
├── data/
│   ├── HEART_FEATURES.csv
│   ├── new_patient_data.csv
│   └── second_test_data.csv
│
├── outputs/
│
├── tests/
│   └── test_pipeline.py
│
├── app.py
├── Dockerfile
├── .dockerignore
├── requirements.txt
└── README.md
```

## Running the Project Locally

### 1. Clone the repository

```bash
git clone https://github.com/sohamtarwade5203-netizen/Cardiovascular-Risk-Analytics.git
cd Cardiovascular-Risk-Analytics
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the machine learning pipeline

```bash
python Python/Predictive_Modelling_CICD.py
```

### 4. Run individual predictions

```bash
python Python/predict.py --input data/new_patient_data.csv --output outputs/new_predictions.csv --model outputs/best_model.joblib
```

### 5. Launch the Streamlit application

```bash
streamlit run app.py
```

## Future Enhancements

- Complete MLflow Model Registry integration
- Resolve and complete automated pytest testing
- Extend model monitoring and performance tracking
- Improve deployment automation
- Add more comprehensive model evaluation and validation

## Disclaimer

This project is developed for academic and educational purposes. Its predictions are experimental and must not be used as a substitute for professional medical diagnosis, clinical judgment, or treatment decisions.

Only synthetic records should be used for public demonstrations of the application.

## Author

**Soham Tarwade**

B.Tech – Information Technology

Vishwakarma Institute of Technology, Pune

GitHub: [sohamtarwade5203-netizen](https://github.com/sohamtarwade5203-netizen)

---

*Cardiovascular Risk Factors and Mortality Analytics using SAS, Python, and Machine Learning.*
