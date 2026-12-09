# PR1 - Correlation and Regression: Study Hours vs Exam Score
# Dataset: https://www.kaggle.com/datasets/nabeelqureshitiii/student-performance-dataset

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load Dataset
data = pd.read_csv("student_performance.csv")

# Display first five rows
print(data.head())

# Correlation
print("Correlation Matrix")
print(data.corr(numeric_only=True))

# Feature and Target
X = data[['weekly_self_study_hours']]
y = data['total_score']

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create and Train Model
model = LinearRegression()
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Evaluation
print("MAE:", mean_absolute_error(y_test, y_pred))
print("MSE:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

# Plot Graph
plt.scatter(X_test['weekly_self_study_hours'], y_test, color='blue', label='Actual')
plt.plot(X_test['weekly_self_study_hours'], y_pred, color='red', linewidth=2, label='Regression Line')
plt.xlabel("Study Hours")
plt.ylabel("Exam Score")
plt.title("Study Hours vs Exam Score")
plt.legend()
plt.show()
