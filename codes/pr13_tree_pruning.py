# PR13 - Decision Tree Pruning and Rule Extraction
# Dataset: https://www.kaggle.com/code/darrylljk/decision-trees/input (loan.csv)

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
from sklearn.metrics import accuracy_score, classification_report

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
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2,
                                                    random_state=42, stratify=y)

# Decision Tree Before Pruning
tree_before = DecisionTreeClassifier(random_state=42)
tree_before.fit(X_train, y_train)
accuracy_before = accuracy_score(y_test, tree_before.predict(X_test)) * 100
print("Accuracy Before Pruning:", round(accuracy_before, 2), "%")

# Decision Tree After Pruning
tree_after = DecisionTreeClassifier(max_depth=3, min_samples_leaf=5, random_state=42)
tree_after.fit(X_train, y_train)
y_pred_after = tree_after.predict(X_test)
accuracy_after = accuracy_score(y_test, y_pred_after) * 100
print("Accuracy After Pruning:", round(accuracy_after, 2), "%")

print("\nClassification Report After Pruning:")
print(classification_report(y_test, y_pred_after))

# Extract Classification Rules
rules = export_text(tree_after, feature_names=["age", "income", "gender"])
print("\nClassification Rules After Pruning:")
print(rules)

# Visualize Before Pruning
plt.figure(figsize=(14, 6))
plot_tree(tree_before, feature_names=["age", "income", "gender"],
          class_names=["Denied", "Approved"], filled=True, rounded=True)
plt.title("Decision Tree Before Pruning")
plt.show()

# Visualize After Pruning
plt.figure(figsize=(10, 5))
plot_tree(tree_after, feature_names=["age", "income", "gender"],
          class_names=["Denied", "Approved"], filled=True, rounded=True)
plt.title("Decision Tree After Pruning")
plt.show()
