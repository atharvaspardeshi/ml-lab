# PR7 - Lasso Regression (L1) for Feature Selection vs Ridge
# Dataset: https://www.kaggle.com/datasets/bumba5341/advertisingcsv

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Lasso, Ridge
from sklearn.metrics import mean_squared_error, r2_score

# Load Dataset
df = pd.read_csv("Advertising.csv")
print(df.head())

# Select Features and Target
X = df[['TV', 'Radio', 'Newspaper']]
y = df['Sales']

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Feature Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Ridge Regression
ridge_model = Ridge(alpha=1)
ridge_model.fit(X_train_scaled, y_train)
y_pred_ridge = ridge_model.predict(X_test_scaled)

# Lasso Regression
lasso_model = Lasso(alpha=0.1)
lasso_model.fit(X_train_scaled, y_train)
y_pred_lasso = lasso_model.predict(X_test_scaled)

# Performance
print("Ridge Regression")
print("MSE:", mean_squared_error(y_test, y_pred_ridge))
print("R2 Score:", r2_score(y_test, y_pred_ridge))
print("Lasso Regression")
print("MSE:", mean_squared_error(y_test, y_pred_lasso))
print("R2 Score:", r2_score(y_test, y_pred_lasso))

# Compare Coefficients
coef_df = pd.DataFrame({'Feature': X.columns,
                        'Ridge Coefficient': ridge_model.coef_,
                        'Lasso Coefficient': lasso_model.coef_})
print("Coefficient Comparison")
print(coef_df)

# Features Selected by Lasso
selected_features = X.columns[lasso_model.coef_ != 0]
print("Features Selected by Lasso:")
print(selected_features)

# Plot Coefficients
x = np.arange(len(X.columns))
plt.figure(figsize=(8, 5))
plt.bar(x - 0.2, ridge_model.coef_, width=0.4, label='Ridge')
plt.bar(x + 0.2, lasso_model.coef_, width=0.4, label='Lasso')
plt.xticks(x, X.columns)
plt.xlabel("Features")
plt.ylabel("Coefficient Value")
plt.title("Ridge vs Lasso Coefficients")
plt.legend()
plt.show()
