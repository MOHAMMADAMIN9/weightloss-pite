Personalized Weight-Loss Prediction Tool (PITE)
📌 Project Description

This project demonstrates the use of Personalized Medicine techniques for obesity treatment, using the PITE (Personalized Individual Treatment Effect) framework.

We use the CALERIE Phase 2 dataset to predict weight change under two scenarios:

Caloric Restriction (treatment)

Control (no intervention)

The goal is to estimate the Individual Treatment Effect (ITE) for each patient, i.e. how much additional weight loss is expected under Caloric Restriction compared to Control.

A Streamlit web app was built as a proof-of-concept clinical decision support tool, allowing users to input patient characteristics and receive a personalized prediction of expected weight change and treatment recommendation.

📊 Methodology

EDA – Cleaning and exploring the dataset.

Modeling (Step 2) –

One-hot encoding categorical variables

Splitting into treatment and control groups

Training Random Forest regressors separately for each arm (T-learner)

Computing ITE for each patient

Evaluation (Step 3) –

RMSE & R² metrics on both arms

10-fold cross-validation

Scenario (what-if) analysis

Deployment (Step 4) – Streamlit app for real-time predictions.


🚀 How to Run the App

Install dependencies (create virtual environment recommended):

pip install -r requirements.txt


Run the Streamlit app:

streamlit run notebooks/app.py


Open your browser → http://localhost:8501

📈 Example Results

Average Treatment Effect (ATE): ~ -10.7% weight loss advantage under Caloric Restriction.

In-sample RMSE: 1.4 (Treatment), 1.8 (Control).

10-fold CV RMSE: 3.7 (Treatment), 4.7 (Control).

99% of patients recommended to Caloric Restriction.

⚠️ Limitations

Research tool only – not validated for clinical use.

Predictions are based on CALERIE Phase 2 and may not generalize.
