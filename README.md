**Customer Churn Prediction**
A machine learning classification project that predicts whether a customer is likely to churn (leave a service) using customer tenure, monthly spending, complaint history, and contract type. The project compares Logistic Regression and Random Forest classifiers.
Project overview
Customer churn prediction can help a business identify customers who may leave and prioritize retention efforts. This project uses historical customer records to train two supervised classification models and evaluate their predictions on a held-out test set.
Dataset
The dataset file used in this project is customer_churn_20000.csv.
- Records: 20,000 customers
- Features/columns: 6, including the customer identifier and target
- Missing values: None found in the supplied CSV
- Duplicate rows: None found in the supplied CSV
- Target: Churned(Yes/No)
Columns
Column	Description	Role
Customer_ID	Unique customer identifier	Identifier; excluded from model features
Tenure_Months	Number of months the customer has been subscribed	Feature
Monthly_Spends	Customer's monthly spending	Feature
Complaint_Count	Number of complaints recorded for the customer	Feature
Contract_Type	Customer's contract category	Categorical feature
Churned(Yes/No)	Whether the customer churned (Yes or No)	Target
Target distribution
Churn status	Customers	Share
No	11,393	56.97%
Yes	8,607	43.04%
The class distribution is not perfectly balanced. Use stratified splitting and review class-sensitive metrics such as recall and F1-score rather than relying on accuracy alone.
Models and workflow
The notebook/code follows this general workflow:
1. Load the CSV file using pandas.
2. Remove Customer_ID and separate Churned(Yes/No) as the target.
3. Encode the target labels as numeric values with LabelEncoder.
4. Convert the categorical input feature(s), such as Contract_Type, into dummy/indicator columns.
5. Split the data into training and testing subsets (80% / 20%).
6. Train a Logistic Regression classifier.
7. Train a Random Forest classifier.
8. Generate predictions and inspect confusion matrices and evaluation metrics.
Algorithms
- Logistic Regression: A linear classification model that estimates the probability of churn.
- Random Forest: An ensemble model that combines predictions from multiple decision trees.
Repository structure
A suggested structure for the GitHub repository is:
customer-churn-prediction/
├── README.md
├── customer_churn_20000.csv       # Add this file if you are permitted to share it
├── customer_churn_prediction.ipynb # Your Jupyter Notebook
└── requirements.txt
Rename the notebook entry above to match the actual notebook filename in your repository.
Installation
Use Python 3 and install the required packages:
pip install pandas matplotlib scikit-learn seaborn
You can also create a requirements.txt file containing:
pandas
matplotlib
scikit-learn
seaborn
Run the project
1. Clone or download this repository.
2. Place customer_churn_20000.csv in the project folder (or update the data path in the notebook).
3. Install the dependencies listed above.
4. Open and run customer_churn_prediction.ipynb in Jupyter Notebook or JupyterLab.
For a portable file path, load the CSV relative to the project folder rather than using a machine-specific absolute path:
import pandas as pd

dataset = pd.read_csv("customer_churn_20000.csv")
Model evaluation
Evaluate both models on the same test set. Recommended metrics include:
- Accuracy: Overall proportion of correct predictions.
- Precision: Proportion of predicted churners who actually churned.
- Recall: Proportion of actual churners correctly identified.
- F1-score: Harmonic mean of precision and recall.
- ROC-AUC: Ability to distinguish churn and non-churn cases across probability thresholds.
- Confusion matrix: Counts of true negatives, false positives, false negatives, and true positives.
No model accuracy or performance score is reported in this README because the model outputs have not been provided. Add the measured test-set results here after running the notebook.
Recommended improvements
- Use stratify=y in train_test_split so the churn/non-churn proportions are maintained in both subsets.
- Fit preprocessing only on the training data. A scikit-learn Pipeline with ColumnTransformer and OneHotEncoder(handle_unknown="ignore") is a robust approach for categorical features.
- Scale numeric features for Logistic Regression, for example with StandardScaler inside a pipeline.
- Set random_state on the Random Forest for reproducible results and test a larger number of trees than the initial 15.
- Calculate the Random Forest confusion matrix using its own predictions (y_predict), not the Logistic Regression predictions (y_pre).
- Tune classification thresholds and model hyperparameters using cross-validation on the training data. Keep the test set for final evaluation.
- Check feature importance or model coefficients carefully; association does not by itself establish causation.
Limitations
- Results depend on the quality, representativeness, and time period of the supplied dataset.
- The dataset contains a limited set of customer attributes; other relevant churn drivers may not be represented.
- A model's accuracy alone does not indicate how well it identifies customers who churn. Review recall, precision, F1-score, ROC-AUC, and the confusion matrix together.
- Predictions support analysis and should not be treated as certainty about an individual customer's future behaviour.
