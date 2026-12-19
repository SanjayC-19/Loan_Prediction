
import pandas as pd
import joblib
import os

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score

# Load dataset
df = pd.read_csv("loan_approval_1000.csv")

# Handle missing values (same logic as your notebook)
avg_income = df["Income"].mean()
avg_emp = df["Employment_Type"].mode()[0]

df["Income"] = df["Income"].fillna(avg_income)
df["Employment_Type"] = df["Employment_Type"].fillna(avg_emp)

# Encode employment type
le = LabelEncoder()
df["Employment_Type"] = le.fit_transform(
    df["Employment_Type"]
)

# Separate features and target
X = df.drop("Loan_Approved", axis=1)
y = df["Loan_Approved"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2
)

# Train Logistic Regression
lr = LogisticRegression(max_iter=1000)
lr.fit(X_train, y_train)

# Evaluate
y_pred = lr.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# Save model and preprocessing information
os.makedirs("model", exist_ok=True)

joblib.dump({
    "model": lr,
    "encoder": le,
    "avg_income": avg_income,
    "avg_emp": avg_emp,
    "feature_names": list(X.columns)
}, "model/loan_model.pkl")

print("Model saved successfully!")
