# PR9 - K-Nearest Neighbor (KNN) Classification on Iris Dataset
# Dataset: https://www.kaggle.com/datasets/mzeeshan786/iris-dataset

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load Dataset
df = pd.read_csv("IRIS.csv")
print(df.head())

# Select Features and Target
features = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']
X = df[features]
y = df['species']

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2,
                                                    random_state=42, stratify=y)

# Feature Scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Create and Train KNN Model
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)

# Predict
y_pred = knn.predict(X_test)

# Evaluation
print("KNN Accuracy:", accuracy_score(y_test, y_pred) * 100)
print("Classification Report:")
print(classification_report(y_test, y_pred))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Classify a New Flower
new_flower = [[6.0, 2.9, 4.5, 1.5]]
new_flower_scaled = scaler.transform(pd.DataFrame(new_flower, columns=features))
print("New Flower Prediction:", knn.predict(new_flower_scaled)[0])

# Scatter Plot
colors = {"Iris-setosa": "red", "Iris-versicolor": "green", "Iris-virginica": "blue"}
plt.figure(figsize=(8, 6))
for species in df['species'].unique():
    data = df[df['species'] == species]
    plt.scatter(data['petal_length'], data['petal_width'],
                color=colors.get(species, "gray"), label=species, s=60)

plt.scatter(new_flower[0][2], new_flower[0][3], color="black", marker="*", s=300, label="New Flower")
plt.xlabel("petal_length")
plt.ylabel("petal_width")
plt.title("Iris Flower Classification using KNN (K=5)")
plt.legend()
plt.grid(True)
plt.show()
