# SALES DATA ANALYSIS & FORECASTING PROJECT

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import numpy as np

# -----------------------------
# 1. Load Dataset
# -----------------------------
data = pd.read_csv("sales_data.csv")
print("\nDataset Loaded Successfully!\n")
print(data.head())

# Convert Date column to datetime
data["Date"] = pd.to_datetime(data["Date"])

# -----------------------------
# 2. Data Cleaning
# -----------------------------
print("\nMissing Values:\n", data.isnull().sum())

# -----------------------------
# 3. Exploratory Data Analysis
# -----------------------------

# Total Sales
total_sales = data["Sales"].sum()
print("\nTotal Sales:", total_sales)

# Sales by Product
sales_by_product = data.groupby("Product")["Sales"].sum()
print("\nSales by Product:\n", sales_by_product)

# -----------------------------
# 4. Visualization
# -----------------------------

# Product-wise sales
plt.figure()
sales_by_product.plot(kind="bar")
plt.title("Product-wise Sales")
plt.xlabel("Product")
plt.ylabel("Sales Amount")
plt.show()

# Monthly sales trend
data["Month"] = data["Date"].dt.month
monthly_sales = data.groupby("Month")["Sales"].sum()

plt.figure()
monthly_sales.plot(marker="o")
plt.title("Monthly Sales Trend")
plt.xlabel("Month")
plt.ylabel("Sales Amount")
plt.show()

# -----------------------------
# 5. Sales Forecasting
# -----------------------------

# Prepare data for prediction
X = np.array(monthly_sales.index).reshape(-1, 1)
y = np.array(monthly_sales.values)

model = LinearRegression()
model.fit(X, y)

# Predict next 3 months
future_months = np.array([6, 7, 8]).reshape(-1, 1)
future_sales = model.predict(future_months)

print("\nPredicted Sales:")
for m, s in zip(future_months, future_sales):
    print(f"Month {m[0]} → Predicted Sales: {int(s)}")

# Plot prediction
plt.figure()
plt.plot(X, y, label="Actual Sales", marker="o")
plt.plot(future_months, future_sales, label="Predicted Sales", marker="x")
plt.legend()
plt.xlabel("Month")
plt.ylabel("Sales Amount")
plt.title("Sales Forecasting")
plt.show()

print("\nProject Execution Completed Successfully!")
