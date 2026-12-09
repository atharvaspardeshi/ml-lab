# PR15 - Bagging and Random Forest vs Single Decision Tree (Titanic)
# Dataset: https://www.kaggle.com/datasets/ashishkumarjayswal/titanic-datasets

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score

# Load Dataset
df = pd.read_csv("titanic.csv")
print(df.head())

# Features and Target
X = df[["Age", "Sex", "Pclass"]].copy()
y = df["Survived"]

# Handle Missing Age and Encode Gender
X["Age"] = X["Age"].fillna(X["Age"].mean())
X["Sex"] = X["Sex"].map({"male": 0, "female": 1})

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2,
                                                    random_state=42, stratify=y)

# Single Decision Tree
decision_tree = DecisionTreeClassifier(random_state=42)
decision_tree.fit(X_train, y_train)
accuracy_tree = accuracy_score(y_test, decision_tree.predict(X_test)) * 100
print("\nDecision Tree Accuracy:", round(accuracy_tree, 2), "%")

# Bagging
bagging = BaggingClassifier(estimator=DecisionTreeClassifier(random_state=42),
                            n_estimators=10, random_state=42)
bagging.fit(X_train, y_train)
accuracy_bagging = accuracy_score(y_test, bagging.predict(X_test)) * 100
print("Bagging Accuracy:", round(accuracy_bagging, 2), "%")

# Random Forest
random_forest = RandomForestClassifier(n_estimators=100, random_state=42)
random_forest.fit(X_train, y_train)
accuracy_rf = accuracy_score(y_test, random_forest.predict(X_test)) * 100
print("Random Forest Accuracy:", round(accuracy_rf, 2), "%")

# Compare Accuracies
models = ["Decision Tree", "Bagging", "Random Forest"]
accuracies = [accuracy_tree, accuracy_bagging, accuracy_rf]
plt.figure(figsize=(8, 5))
plt.bar(models, accuracies)
plt.xlabel("Models")
plt.ylabel("Accuracy (%)")
plt.title("Comparison of Classification Models")
plt.ylim(0, 100)
plt.grid(axis="y")
plt.show()
