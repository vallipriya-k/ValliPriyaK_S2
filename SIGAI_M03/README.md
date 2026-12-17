SIGAI_M03: Steel Defect Classification

In this project, I explored the UCI Steel Plates Faults dataset (Faults.NNA and Faults27x7_var) and trained Decision Tree and Random Forest classifiers to identify which of the 7 defect types a steel plate has, 
focusing on data quality checks, stratified splitting, hyperparameter tuning on validation data, feature importance, and fair evaluation on a held-out test set.

Q1 — Compared the tuned DecisionTreeClassifier and RandomForestClassifier on the held-out test set (292 rows) using Accuracy, Precision, Recall, F1 (macro and weighted), and 7x7 confusion matrices so I could see
how both models generalize to unseen plates. Checked smaller defect classes (Dirtiness, Stains, Pastry, Z_Scratch) closely using per-class precision, recall, F1, and confusion matrix errors because high overall 
accuracy can hide missed rare defects. Chose Random Forest (n_estimators=200, max_depth=10, min_samples_leaf=2) as the better model because averaging across many trees reduces overfitting and variance compared to
a single Decision Tree, achieving higher test accuracy (0.7774 vs. 0.6952) and higher macro F1 (0.7707 vs. 0.7127).

Q2 — Understand and Prepare the Data

Loaded Faults.NNA (whitespace-separated, no header row) with the 34 column names read from Faults27x7_var, then checked shape (1,941 rows, 34 columns), missing values (0), duplicate rows (0), and active labels 
per row (1 active label across all 1,941 rows) so I knew the dataset was clean before training. Counted plates across all 7 defect types (Other_Faults: 673, Bumps: 402, K_Scatch: 391, Z_Scratch: 190, Pastry: 158,
Stains: 72, Dirtiness: 55) and collapsed the 7 one-hot indicator columns into a single multiclass target column (y) for standard tree classifiers and confusion matrices. Used a stratified 70% train / 15% validation
/ 15% test split (1,358 / 291 / 292) with a fixed RANDOM_SEED = 42 to keep rare classes represented in every split while keeping the test set untouched during tuning, and skipped feature scaling because tree splits
use monotonic thresholds that do not depend on feature scale.

Q3 — Explore and Build Models

Created a 6-panel exploratory figure (defect class counts, Steel_Plate_Thickness boxplot by defect, log-scaled Pixels_Areas histogram with KDE, Minimum_of_Luminosity vs. Maximum_of_Luminosity scatter by defect, 
correlation heatmap of the first 12 training features, and Edges_Index violin plot by defect) to inspect class imbalance, feature skew, correlations, and class separation. From the plots, key findings stood out:
class counts are heavily imbalanced across the 7 defects, Pixels_Areas is strongly right-skewed while several area/perimeter/luminosity features correlate strongly, and features like thickness and edge index vary
across defects while Other_Faults overlaps with multiple classes. Trained multiple DecisionTreeClassifier (max_depth, min_samples_leaf) and RandomForestClassifier (n_estimators, max_depth, min_samples_leaf) settings
on X_train and selected the best configuration per model family using validation macro-F1 on X_val, then plotted top 10 feature importances showing Log_X_Index and Steel_Plate_Thickness near the top while Random 
Forest distributes importance across more features (Log_X_Index, LogOfAreas, Length_of_Conveyer, Outside_X_Index, Pixels_Areas).

Features Used:

Numerical features (27): X_Minimum, X_Maximum, Y_Minimum, Y_Maximum, Pixels_Areas, X_Perimeter, Y_Perimeter, Sum_of_Luminosity, Minimum_of_Luminosity, Maximum_of_Luminosity, Length_of_Conveyer, TypeOfSteel_A300,
TypeOfSteel_A400, Steel_Plate_Thickness, Edges_Index, Empty_Index, Square_Index, Outside_X_Index, Edges_X_Index, Edges_Y_Index, Outside_Global_Index, LogOfAreas, Log_X_Index, Log_Y_Index, Orientation_Index, 
Luminosity_Index, SigmoidOfAreas

Target (7 defect classes collapsed into one label): Pastry, Z_Scratch, K_Scatch, Stains, Dirtiness, Bumps, Other_Faults

Setup and How to Run:

Install the required libraries from requirements.txt: pip install -r requirements.txt

Open the notebook in Google Colab.

Upload Faults.NNA and Faults27x7_var in your Colab session storage in Google Colab;

Restart the runtime/kernel and run all cells from top to bottom.
