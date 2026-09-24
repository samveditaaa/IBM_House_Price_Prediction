import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("house_price_regression_dataset.csv")

# -----------------------------
# 1. Basic Dataset Information
# -----------------------------

print("Dataset Shape:", df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nStatistical Summary:")
print(df.describe())

# -----------------------------
# 2. House Price Distribution
# -----------------------------

plt.figure(figsize=(8, 5))
sns.histplot(df["House_Price"], bins=30, kde=True)
plt.title("Distribution of House Prices")
plt.xlabel("House Price")
plt.ylabel("Number of Houses")
plt.tight_layout()
plt.show()

# -----------------------------
# 3. Square Footage vs Price
# -----------------------------

plt.figure(figsize=(8, 5))
sns.scatterplot(
    data=df,
    x="Square_Footage",
    y="House_Price"
)
plt.title("Square Footage vs House Price")
plt.xlabel("Square Footage")
plt.ylabel("House Price")
plt.tight_layout()
plt.show()

# -----------------------------
# 4. Bedrooms vs Price
# -----------------------------

plt.figure(figsize=(8, 5))
sns.boxplot(
    data=df,
    x="Num_Bedrooms",
    y="House_Price"
)
plt.title("Number of Bedrooms vs House Price")
plt.xlabel("Number of Bedrooms")
plt.ylabel("House Price")
plt.tight_layout()
plt.show()

# -----------------------------
# 5. Correlation Heatmap
# -----------------------------

plt.figure(figsize=(10, 7))

correlation = df.corr(numeric_only=True)

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.show()

# ==========================================
# MACHINE LEARNING MODEL
# ==========================================

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

# Features and target
X = df.drop("House_Price", axis=1)
y = df["House_Price"]

# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

# ------------------------------------------
# 1. Linear Regression
# ------------------------------------------

linear_model = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LinearRegression())
])

linear_model.fit(X_train, y_train)

linear_predictions = linear_model.predict(X_test)

linear_mae = mean_absolute_error(y_test, linear_predictions)
linear_rmse = np.sqrt(mean_squared_error(y_test, linear_predictions))
linear_r2 = r2_score(y_test, linear_predictions)

print("\n===== Linear Regression =====")
print("MAE :", linear_mae)
print("RMSE:", linear_rmse)
print("R²  :", linear_r2)


# ------------------------------------------
# 2. Ridge Regression
# ------------------------------------------

ridge_model = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Ridge(alpha=1.0))
])

ridge_model.fit(X_train, y_train)

ridge_predictions = ridge_model.predict(X_test)

ridge_mae = mean_absolute_error(y_test, ridge_predictions)
ridge_rmse = np.sqrt(mean_squared_error(y_test, ridge_predictions))
ridge_r2 = r2_score(y_test, ridge_predictions)

print("\n===== Ridge Regression =====")
print("MAE :", ridge_mae)
print("RMSE:", ridge_rmse)
print("R²  :", ridge_r2)


# ------------------------------------------
# 3. Lasso Regression
# ------------------------------------------

lasso_model = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Lasso(alpha=0.1))
])

lasso_model.fit(X_train, y_train)

lasso_predictions = lasso_model.predict(X_test)

lasso_mae = mean_absolute_error(y_test, lasso_predictions)
lasso_rmse = np.sqrt(mean_squared_error(y_test, lasso_predictions))
lasso_r2 = r2_score(y_test, lasso_predictions)

print("\n===== Lasso Regression =====")
print("MAE :", lasso_mae)
print("RMSE:", lasso_rmse)
print("R²  :", lasso_r2)


# ------------------------------------------
# Model Comparison
# ------------------------------------------

results = pd.DataFrame({
    "Model": [
        "Linear Regression",
        "Ridge Regression",
        "Lasso Regression"
    ],
    "MAE": [
        linear_mae,
        ridge_mae,
        lasso_mae
    ],
    "RMSE": [
        linear_rmse,
        ridge_rmse,
        lasso_rmse
    ],
    "R2 Score": [
        linear_r2,
        ridge_r2,
        lasso_r2
    ]
})

print("\n===== MODEL COMPARISON =====")
print(results.to_string(index=False))

import joblib

# Train final model on the complete dataset
X = df.drop("House_Price", axis=1)
y = df["House_Price"]

final_model = LinearRegression()
final_model.fit(X, y)

# Save the trained model
joblib.dump(final_model, "house_price_model.pkl")

print("\nModel saved successfully as house_price_model.pkl")