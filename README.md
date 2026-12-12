# Healthcare Risk Prediction

A machine-learning project that analyzes patient, diagnosis, outcome, and laboratory data to predict whether a patient is at high or low healthcare risk. The project includes a logistic regression training notebook and a Streamlit web app for making predictions.

> This application is for educational and demonstration purposes only. It is not a medical device and should not be used for clinical diagnosis or treatment decisions.

## Project Overview

The model uses patient age, hospital length of stay, and treatment cost as input features. It trains a logistic regression classifier to estimate the likelihood of a high-risk outcome.

The data defines outcomes as:

| Outcome | Encoded target |
| --- | --- |
| Recovered | 0 (low risk) |
| Complicated | 1 (high risk) |
| Deceased | 1 (high risk) |

## Repository Structure

```text
.
├── README.md
└── Health Care Prediction/
    ├── Risk_model.py       # Streamlit prediction app
    ├── Risk_model.ipynb    # Serialized LogisticRegression model
    ├── Untitled-1.ipynb    # Data preparation and model training notebook
    ├── patients.csv        # Patient and encounter information
    ├── diagnoses.csv       # Diagnosis lookup table
    ├── outcomes.csv        # Outcome lookup table
    └── labs.csv            # Laboratory test results
```

## Dataset

The sample data contains 200 patient records and 200 laboratory records.

### `patients.csv`

| Column | Description |
| --- | --- |
| `PatientID` | Unique patient identifier |
| `Name` | Patient name |
| `Age` | Patient age in years |
| `Gender` | Patient gender |
| `DiagnosisID` | Diagnosis reference key |
| `AdmissionDate` | Hospital admission date |
| `DischargeDate` | Hospital discharge date |
| `OutcomeID` | Outcome reference key |
| `TreatmentCost` | Treatment cost |

### `diagnoses.csv`

Maps `DiagnosisID` values to diagnosis names.

### `outcomes.csv`

Maps `OutcomeID` values to `Recovered`, `Complicated`, or `Deceased`.

### `labs.csv`

Contains patient laboratory test records, including `TestName`, `Result`, and `NormalRange`.

## Model Training

The training workflow in `Untitled-1.ipynb`:

1. Loads and joins the patient, diagnosis, and outcome datasets.
2. Calculates `LengthOfStay` from admission and discharge dates.
3. Encodes recovered outcomes as 0 and complicated/deceased outcomes as 1.
4. Uses `Age`, `LengthOfStay`, and `TreatmentCost` as features.
5. Splits the data into 70% training and 30% testing sets.
6. Trains a `LogisticRegression` classifier.
7. Reports classification metrics and plots an ROC curve.
8. Saves the trained model with `joblib`.

## Getting Started

### Requirements

- Python 3.9 or later
- `pip`

### Installation

Clone the repository and install the required packages:

```bash
git clone https://github.com/rajatsubharam/Health_Care_Prediction.git
cd "Health_Care_Prediction/Health Care Prediction"
pip install pandas scikit-learn joblib streamlit matplotlib
```

### Run the Streamlit App

Run the app from the project directory:

```bash
python -m streamlit run Risk_model.py
```

Open the local URL shown by Streamlit. Enter the age, length of stay, and treatment cost, then select **Predict**.

### Retrain the Model

Open `Untitled-1.ipynb` in Jupyter Notebook or JupyterLab from the `Health Care Prediction` directory:

```bash
jupyter notebook Untitled-1.ipynb
```

Run the notebook cells to retrain the model and overwrite `Risk_model.ipynb`.

## Prediction Logic

The app submits a row containing:

```text
[Age, LengthOfStay, TreatmentCost]
```

The logistic regression model returns:

- **Low Risk** when the predicted class is `0`
- **High Risk** when the predicted class is `1`

It also displays the model's probability for the high-risk class.

## Notes and Limitations

- The model is trained on a small, sample dataset and should not be considered clinically validated.
- The app displays only the three features used during model training.
- Laboratory records are included in the repository, but the current Streamlit app and serialized model do not use abnormal lab counts as input features.
- `Risk_model.ipynb` is a serialized `joblib` model despite its `.ipynb` filename; keep it in the app directory for the current loader to find it.
