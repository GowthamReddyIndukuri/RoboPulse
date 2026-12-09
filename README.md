
# RoboPulse
### AI-Powered Predictive Maintenance & Machine Monitoring Platform

RoboPulse is a machine learning-based predictive maintenance platform designed to estimate the likelihood of industrial machine failure using operational sensor data.

The platform combines machine learning, a REST API, database-backed prediction history, and an interactive dashboard to demonstrate how predictive analytics can support proactive equipment monitoring and maintenance decisions.

## Project Overview

Traditional maintenance approaches often rely on fixed schedules or equipment failure alerts. RoboPulse explores a data-driven approach by analyzing machine operating conditions and estimating potential failure risk before maintenance decisions are made.

The project uses the **AI4I 2020 Predictive Maintenance Dataset** to train and evaluate machine learning models.

> **Note:** AI4I 2020 is a synthetic industrial dataset. RoboPulse is an educational and portfolio project, not a validated real-world industrial deployment.


---

## Key Features

- **Predictive Maintenance:** Estimates the probability of machine failure using trained machine learning models.
- **Machine Monitoring:** Accepts machine operating parameters such as air temperature, process temperature, rotational speed, torque, and tool wear.
- **ML Model Comparison:** Trains and compares Logistic Regression and Random Forest classifiers.
- **REST API:** Provides real-time predictions through a FastAPI backend.
- **Prediction History:** Stores machine predictions and operational inputs in an SQLite database.
- **Interactive Dashboard:** Visualizes machine monitoring, prediction history, analytics, and model performance.
- **Model Evaluation:** Uses precision, recall, F1-score, ROC-AUC, average precision, and confusion matrices.
- **Automated Testing:** Includes API tests to validate prediction endpoints and input validation.

## Technology Stack

| Component | Technologies |
|---|---|
| Programming Language | Python |
| Machine Learning | Scikit-learn |
| Data Processing | Pandas, NumPy |
| Backend | FastAPI |
| Frontend | Streamlit |
| Database | SQLite, SQLAlchemy |
| Data Visualization | Plotly, Matplotlib |
| Model Serialization | Joblib |
| Testing | Pytest, HTTPX |
| Version Control | Git, GitHub |


---

## System Architecture

RoboPulse follows a modular architecture consisting of four major components:

1. **Machine Learning Layer**
   - Loads and preprocesses the AI4I 2020 dataset.
   - Trains Logistic Regression and Random Forest models.
   - Selects the best model using validation F1-score.
   - Saves the trained model and evaluation metrics.

2. **Backend Layer**
   - Built using FastAPI.
   - Accepts machine operating parameters.
   - Generates failure predictions and probability scores.
   - Stores prediction records in SQLite.

3. **Database Layer**
   - Uses SQLite for persistent prediction history.
   - Stores machine parameters, predictions, failure probabilities, and timestamps.

4. **Dashboard Layer**
   - Built using Streamlit.
   - Displays machine monitoring information.
   - Shows prediction history and analytics.
   - Visualizes model performance and evaluation metrics.

### Prediction Workflow

```text
Industrial Machine Parameters
             |
             v
      Streamlit Dashboard
             |
             v
         FastAPI
             |
             v
     Trained ML Model
             |
             v
    Failure Probability
             |
             v
     Prediction Result
             |
       +-----+-----+
       |           |
       v           v
    Dashboard   SQLite DB
       |
       v
  Monitoring & Analytics
```

## Project Structure

```text
RoboPulse/
│
├── backend/
│   ├── main.py
│   └── database.py
│
├── frontend/
│   └── app.py
│
├── ml/
│   ├── train.py
│   └── saved_model/
│       └── metrics.json
│
├── tests/
│   └── test_api.py
│
├── requirements.txt
├── .gitignore
└── README.md
```

**Note:** The dataset, SQLite database, and serialized model file are excluded from Git using `.gitignore`. The trained model is generated locally by the training pipeline.


---

## Machine Learning Methodology

RoboPulse uses the AI4I 2020 Predictive Maintenance Dataset, containing 10,000 records of synthetic industrial machine operating conditions.

### Dataset Information

- Total records: 10,000
- Normal machine operations: 9,661
- Machine failure records: 339
- Target variable: `Machine failure`

### Input Features

| Feature | Description |
|---|---|
| Type | Machine quality variant |
| Air temperature | Ambient air temperature (K) |
| Process temperature | Operating process temperature (K) |
| Rotational speed | Machine rotational speed (rpm) |
| Torque | Operating torque (Nm) |
| Tool wear | Tool wear duration (min) |

### Data Preparation

- Separated input features and target variable.
- Excluded identifiers and failure-mode labels to prevent target leakage.
- Applied preprocessing to numerical and categorical features.
- Used stratified training, validation, and test splits.
- Split ratio: 60% training, 20% validation, and 20% testing.

### Models Evaluated

1. **Logistic Regression**
   - Used as a baseline classification model.
2. **Random Forest**
   - Used to capture nonlinear relationships between machine operating parameters and failure risk.

The classification threshold was tuned using validation-set F1-score. The final model was selected based on validation performance and evaluated on the held-out test set.

## Model Performance

### Test Set Results

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| Accuracy | 93.85% | 97.85% |
| Precision | 29.01% | 72.73% |
| Recall | 55.88% | 58.82% |
| F1-Score | 38.19% | 65.04% |
| ROC-AUC | 90.37% | 96.12% |
| Average Precision | 39.26% | 74.45% |

### Selected Model: Random Forest

- Selected classification threshold: 0.36
- Test accuracy: 97.85%
- Test precision: 72.73%
- Test recall: 58.82%
- Test F1-score: 65.04%
- ROC-AUC: 96.12%

### Important Evaluation Insight

The dataset is imbalanced, with machine failures representing only approximately 3.39% of records. Therefore, accuracy alone is not sufficient to evaluate model quality.

On the held-out test set, the selected model detected 40 out of 68 failure cases, while missing 28 cases and producing 15 false positives.

These results represent an initial experimental baseline on a synthetic dataset. Further improvements are required before any real-world industrial application.


---

## Installation & Setup

### Prerequisites

Make sure you have the following installed:

- Python 3.10 or later
- Git
- Visual Studio Code (recommended)

### 1. Clone the Repository

```bash
git clone https://github.com/GowthamReddyIndukuri/RoboPulse.git
cd RoboPulse
```

### 2. Create a Virtual Environment

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows**

```bash
python -m venv .venv
.venv\Scripts\activate
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Download the Dataset

Download the AI4I 2020 Predictive Maintenance Dataset from the UCI Machine Learning Repository:

https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset

Place the downloaded CSV file here:

```text
data/ai4i2020.csv
```

Create the `data` directory if it does not exist.

### 5. Train the Machine Learning Model

```bash
python ml/train.py
```

This generates the trained model and evaluation metrics under:

```text
ml/saved_model/
```

### 6. Start the FastAPI Backend

Open Terminal 1:

```bash
uvicorn backend.main:app --reload
```

API documentation:

http://127.0.0.1:8000/docs

### 7. Start the Streamlit Dashboard

Open Terminal 2, activate the same virtual environment, and run:

```bash
streamlit run frontend/app.py
```

Dashboard:

http://localhost:8501
