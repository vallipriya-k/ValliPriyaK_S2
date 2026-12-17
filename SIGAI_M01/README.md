Machine Failure Prediction (ai4i2020.csv)
In this project, I explored the ai4i2020.csv predictive maintenance dataset and trained classification models to predict whether a machine experiences a failure (Machine_failure = 1) or runs normally (0), 
focusing on handling class imbalance, engineering domain features, avoiding data leakage, and evaluating models fairly on unseen data.

Q1 — Train Models, Tune, Pick Threshold, and Evaluate: Trained four classifiers—LogisticRegression, RandomForestClassifier, ExtraTreesClassifier, and SVC(probability=True)—using class_weight="balanced" to address
rare failure events without duplicating rows. For each model, Ran 5-fold StratifiedKFold GridSearchCV inside a Pipeline optimizing average_precision (PR-AUC), which is better suited than raw accuracy when the 
positive failure class is rare. After comparing validation performance at threshold 0.50 across Accuracy, Precision, Recall, F1, ROC-AUC, and PR-AUC and selecting the top model by PR-AUC, Tuned the probability
decision threshold on X_val (using precision_recall_curve to maximize F1) without touching the test set, then ran a single final evaluation on X_test checking the confusion matrix, Accuracy, Precision, Recall, F1,
ROC-AUC, and PR-AUC.

Q2 — Understand and Clean the Data: Loaded ai4i2020.csv and checked its shape, missing values, duplicate rows, and target distribution (Machine_failure) so I knew what I was working with before modeling. I
aimed to predict machine failure from operating conditions and machine quality type (Type, Air_temp_K, Process_temp_K, Rotational_speed_rpm, Torque_Nm, and Tool_wear_min). I dropped identifier columns (UDI,
Product ID) because they do not generalize to new machines, and dropped failure-mode flags (TWF, HDF, PWF, OSF, RNF) to prevent data leakage since they directly indicate specific failure modes rather than 
pre-failure inputs alone. Finally, I renamed the remaining columns cleanly (Air_temp_K, Process_temp_K, Rotational_speed_rpm, Torque_Nm, Tool_wear_min, Machine_failure) for easier indexing and plotting.

Q3 — Explore the Data and Prepare It for Models: Created a 6-panel visual overview (class imbalance bar/count plot, failure rate by Type, Torque_Nm vs. Rotational_speed_rpm scatter colored by failure, Tool_wear_min
boxplot by failure, temperature difference KDE plot, and a correlation heatmap) to compare failed vs. non-failed machines. From the data and correlations, key patterns stood out: machine failures are rare (strong 
class imbalance), higher torque combined with lower rotational speed or higher tool wear aligns closely with failure risk, and temperature spread/differences behave noticeably across states. Engineered three domain
features—Power_W (from torque and rotational speed), Temp_diff_K (Process_temp_K - Air_temp_K), and Overstrain_Nm_min (Torque_Nm * Tool_wear_min) and checked their correlations with Machine_failure. To prevent data
leakage, I split the data into stratified 60% train / 20% validation / 20% test sets (keeping X_test and y_test untouched until final evaluation) and wrapped StandardScaler (for numeric columns) and OneHotEncoder
(drop="first", handle_unknown="ignore") (for Type) inside a ColumnTransformer and Pipeline so scaling and encoding parameters are fit strictly on training folds/data rather than leaking validation or test 
distributions.

Features Used:
Base features (after cleaning): Type (categorical: L, M, H), Air_temp_K, Process_temp_K, Rotational_speed_rpm, Torque_Nm, Tool_wear_min
Engineered features: Power_W, Temp_diff_K, Overstrain_Nm_min
Target: Machine_failure (0 = no failure, 1 = failure)

Setup and How to Run:
Install the required libraries from requirements.txt: pip install -r requirements.txt

Open the file notebook in Google Colab.

Place ai4i2020.csv in your working directory (or upload it to Colab session storage if running in Google Colab).

Restart the runtime/kernel and run all cells from top to bottom.
