#SIGAI_M02: Hospital Stay and Readmission Prediction

In this project, I used Linear Regression and Logistic Regression on the hospital dataset (diabetic_data.csv) to predict how many days a patient stays in the hospital and whether they get readmitted

##Q1 — Comparing Models and Checking Generalization: Trained Linear Regression for hospital stay days and Logistic Regression for readmission so I could compare how both behave on unseen data.
I checked train vs. test scores to see if they were over-memorizing the training rows, and plotted residuals (actual minus predicted) to see if the errors looked random or showed patterns/uneven spread.

##Q2 — Targets and Why Each Model Fits: Set time_in_hospital as the numeric target for Linear Regression and turned readmitted == "<30" into 1 (and everything else 0) as the binary target for Logistic Regression
since <30 is the earliest readmission group in the CSV. Checked correlations with both targets to see which counts move together, and used Linear Regression for day counts while using Logistic Regression to output
probabilities between 0 and 1 for yes/no readmission.

##Q3 — Linear Regression for Hospital Stay: Split the data 80/20 and compared Linear Regression against a simple mean baseline (DummyRegressor) using MAE, MSE, RMSE, and $R^2$ to see if the features actually help 
over just guessing the average stay. Printed the intercept and slopes to write out the equation and explain a few coefficients, drew actual-vs-predicted and residual plots, and calculated MSE by hand on the
first 5 test rows to make sure I understood how it's computed.

##Q4 — Logistic Regression for Readmission: Split the data into train, validation, and test sets (keeping the class ratio balanced) so I could pick the probability threshold on the validation set without touching
the test set. I put StandardScaler and LogisticRegression(class_weight="balanced") in a pipeline so scaling only uses training data, compared against a majority-class baseline, checked test metrics (confusion matrix,
accuracy, precision, recall, F1, ROC-AUC), converted weights to odds ratios, and calculated one patient's probability by hand to verify the formula.

#Features Used:
For Linear Regression: num_lab_procedures, num_procedures, num_medications, number_outpatient, number_emergency, number_inpatient, number_diagnoses
For Logistic Regression: the same 7 features + time_in_hospital

#Setup and How to Run:
Install the required libraries written in requirements.txt:
pip install -r requirements.txt
Open SIGAI_M02.ipynb in Google Colab
Upload diabetic_data.csv to the Colab session storage in Google Colab.
Restart the runtime/kernel and run all cells from top to bottom.
