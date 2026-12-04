# Graduate Admission Prediction (Keras ANN)

Practice project using a TensorFlow/Keras Artificial Neural Network to predict graduate admission probability (`Chance of Admit`) from applicant profile attributes.

## Dataset Overview
- **Source File:** `Admission_Predict_Ver1.1.csv` (excluded from repository)
- **Initial Shape:** `500` rows × `9` columns (`35.3 KB` in memory)
- **Missing Values:** `0` across all columns
- **Duplicate Rows:** `0`
- **Features Used (`7` after dropping `Serial No.`):** `GRE Score`, `TOEFL Score`, `University Rating`, `SOP`, `LOR`, `CGPA`, `Research`
- **Target Variable:** `Chance of Admit` (`min: 0.34`, `max: 0.97`, `std: 0.1411`)

## Model Architecture & Training Setup
- **Train / Test Split:** `80%` train / `20%` test (`random_state=42`), with `validation_split=0.2` during training
- **Feature Scaling:** `MinMaxScaler` fit on training features and applied to test features
- **Layers:**
  - Hidden Layer 1: `Dense(7, activation="relu")` (`56` parameters)
  - Hidden Layer 2: `Dense(7, activation="relu")` (`56` parameters)
  - Output Layer: `Dense(1, activation="linear")` (`8` parameters)
- **Total Trainable Parameters:** `120` (`480.00 B`; `0` non-trainable)
- **Loss & Optimizer:** `mean_squared_error` loss, `adam` optimizer, `100` epochs

## Notebook Run Metrics (Prior to Fix)
- **Final Epoch (`100/100`) Loss:** `0.0161` | **Validation Loss:** `0.0305`
- **Test Set `R²` Score:** `0.0600` (`0.06003008601627324`, recorded before fixing the `X_test_Scaled` / `y_train` training input mismatch)

## Repository Contents
- `graduate_admission_ann.ipynb` — End-to-end preprocessing, Keras ANN training, evaluation, and loss curve notebook (trains dynamically without a pre-saved model file).
- `requirements.txt` — Python dependencies required to run the notebook.
- `.gitignore` — Ignores datasets, model weight artifacts, virtual environments, and cache files.

## How to Run
1. Install dependencies: `pip install -r requirements.txt`
2. Place `Admission_Predict_Ver1.1.csv` in your working directory (or update the file path in cell 2).
3. Run all cells in `graduate_admission_ann.ipynb`.