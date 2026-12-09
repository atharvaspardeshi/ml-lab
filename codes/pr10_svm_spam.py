# PR10 - Linear SVM for Email Spam Classification
# Dataset: https://www.kaggle.com/datasets/balaka18/email-spam-classification-dataset-csv

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay)

# Load Dataset
df = pd.read_csv("emails.csv")
print(df.head())
print("Dataset Shape:", df.shape)

# Remove ID Column
df = df.drop(columns=['Email No.'])

# Features and Target
X = df.drop(columns=['Prediction'])
y = df['Prediction']

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2,
                                                    random_state=42, stratify=y)

# Feature Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Create and Train Linear SVM
svm_model = LinearSVC(C=1.0, max_iter=5000, random_state=42)
svm_model.fit(X_train_scaled, y_train)

# Predict
y_pred = svm_model.predict(X_test_scaled)

# Evaluation
print("Accuracy:", accuracy_score(y_test, y_pred) * 100)
print("Classification Report:")
print(classification_report(y_test, y_pred))
cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:")
print(cm)

# Confusion Matrix Plot
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Not Spam", "Spam"])
disp.plot(cmap="Blues")
plt.title("Linear SVM - Confusion Matrix")
plt.show()

# Actual vs Predicted
plt.scatter(range(len(y_test)), y_test, label="Actual", marker='o')
plt.scatter(range(len(y_pred)), y_pred, label="Predicted", marker='x')
plt.xlabel("Test Email Number")
plt.ylabel("Class (Spam / Not Spam)")
plt.title("Linear SVM - Spam Classification")
plt.legend()
plt.show()
