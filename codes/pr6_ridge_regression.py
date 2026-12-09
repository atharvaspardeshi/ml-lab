# PR6 - Ridge Regression (L2 Regularization)
# Dataset: https://www.kaggle.com/datasets/yasserh/housing-prices-dataset

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score

# Load Dataset
df = pd.read_csv("Housing.csv")
print(df.head())

# Select Features and Target
X = df[['area', 'bedrooms', 'bathrooms', 'stories', 'parking']]
y = df['price']

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Feature Scaling (puts area, bedrooms, parking etc. on the same scale)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Linear Regression Model
lr_model = LinearRegression()
lr_model.fit(X_train_scaled, y_train)
y_pred_lr = lr_model.predict(X_test_scaled)

# Ridge Regression Model
ridge_model = Ridge(alpha=10)
ridge_model.fit(X_train_scaled, y_train)
y_pred_ridge = ridge_model.predict(X_test_scaled)

# Performance Evaluation
print("Linear Regression")
print("MSE:", mean_squared_error(y_test, y_pred_lr))
print("R2 Score:", r2_score(y_test, y_pred_lr))
print("Ridge Regression")
print("MSE:", mean_squared_error(y_test, y_pred_ridge))
print("R2 Score:", r2_score(y_test, y_pred_ridge))

# Compare Coefficients
coef_df = pd.DataFrame({'Feature': X.columns,
                        'Linear Regression': lr_model.coef_,
                        'Ridge Regression': ridge_model.coef_})
print("Model Coefficients")
print(coef_df)

# Plot Coefficients
x = np.arange(len(X.columns))
plt.figure(figsize=(8, 5))
plt.bar(x - 0.2, lr_model.coef_, width=0.4, label='Linear Regression')
plt.bar(x + 0.2, ridge_model.coef_, width=0.4, label='Ridge Regression')
plt.xticks(x, X.columns)
plt.xlabel("Features")
plt.ylabel("Coefficient Value")
plt.title("Effect of Ridge Regularization")
plt.legend()
plt.show()
