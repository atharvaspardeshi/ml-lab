# PR12 - Decision Tree Classifier: Customer Purchase Prediction
# Dataset: https://www.kaggle.com/code/darrylljk/decision-trees/input (loan.csv)

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load Dataset
df = pd.read_csv("loan.csv")
print(df.head())

# Encode Categorical Values
df["gender"] = df["gender"].map({"Male": 0, "Female": 1})
df["loan_status"] = df["loan_status"].map({"Denied": 0, "Approved": 1})

# Features and Target
X = df[["age", "income", "gender"]]
y = df["loan_status"]

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create and Train Decision Tree
model = DecisionTreeClassifier(criterion="gini", random_state=42)
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluation
print("Decision Tree Accuracy:", round(accuracy_score(y_test, y_pred) * 100, 2), "%")
print("Classification Report:")
print(classification_report(y_test, y_pred))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Display Decision Tree
plt.figure(figsize=(12, 7))
plot_tree(model, feature_names=["age", "income", "gender"],
          class_names=["Denied", "Approved"], filled=True)
plt.title("Decision Tree - Customer Purchase Prediction")
plt.show()
