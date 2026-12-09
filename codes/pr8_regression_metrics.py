# PR8 - Evaluation of Regression Models: MSE, MAE, RMSE, R2, Adjusted R2
# Dataset: https://www.kaggle.com/datasets/yasserh/student-marks-dataset

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Load Dataset
df = pd.read_csv("Student_Marks.csv")
print(df.head())

# Select Input and Output
X = df[["time_study"]]
y = df["Marks"]

# Split Data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Model
model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# Metrics
mse = mean_squared_error(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

# Adjusted R2
n = len(y_test)        # number of test observations
p = X_test.shape[1]    # number of input features
adjusted_r2 = 1 - ((1 - r2) * (n - 1) / (n - p - 1))

# Display Results
print("Regression Model Evaluation:")
print("MSE:", mse)
print("MAE:", mae)
print("RMSE:", rmse)
print("R2:", r2)
print("Adjusted R2:", adjusted_r2)
