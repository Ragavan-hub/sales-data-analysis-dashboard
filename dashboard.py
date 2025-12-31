import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import numpy as np

# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(page_title="Sales Dashboard", layout="wide")

st.title("📊 Sales Data Analysis & Forecasting Dashboard")
st.write("An interactive dashboard for analyzing and predicting sales")

# -----------------------------
# Load Data
# -----------------------------
data = pd.read_csv("sales_data.csv")
data["Date"] = pd.to_datetime(data["Date"])
data["Month"] = data["Date"].dt.month

# -----------------------------
# KPIs
# -----------------------------
total_sales = int(data["Sales"].sum())
total_quantity = int(data["Quantity"].sum())
top_product = data.groupby("Product")["Sales"].sum().idxmax()

col1, col2, col3 = st.columns(3)
col1.metric("💰 Total Sales", f"₹ {total_sales}")
col2.metric("📦 Total Quantity Sold", total_quantity)
col3.metric("🏆 Top Product", top_product)

st.divider()

# -----------------------------
# Product-wise Sales
# -----------------------------
st.subheader("📦 Product-wise Sales")
sales_by_product = data.groupby("Product")["Sales"].sum()

fig1, ax1 = plt.subplots()
sales_by_product.plot(kind="bar", ax=ax1)
ax1.set_xlabel("Product")
ax1.set_ylabel("Sales Amount")
st.pyplot(fig1)

# -----------------------------
# Monthly Sales Trend
# -----------------------------
st.subheader("📈 Monthly Sales Trend")
monthly_sales = data.groupby("Month")["Sales"].sum()

fig2, ax2 = plt.subplots()
ax2.plot(monthly_sales.index, monthly_sales.values, marker="o")
ax2.set_xlabel("Month")
ax2.set_ylabel("Sales Amount")
st.pyplot(fig2)

# -----------------------------
# Sales Forecasting
# -----------------------------
st.subheader("🔮 Sales Forecasting")

X = np.array(monthly_sales.index).reshape(-1, 1)
y = np.array(monthly_sales.values)

model = LinearRegression()
model.fit(X, y)

future_months = np.array([6, 7, 8]).reshape(-1, 1)
future_sales = model.predict(future_months)

forecast_df = pd.DataFrame({
    "Month": [6, 7, 8],
    "Predicted Sales": future_sales.astype(int)
})

st.table(forecast_df)

fig3, ax3 = plt.subplots()
ax3.plot(X, y, label="Actual Sales", marker="o")
ax3.plot(future_months, future_sales, label="Predicted Sales", marker="x")
ax3.legend()
ax3.set_xlabel("Month")
ax3.set_ylabel("Sales Amount")
st.pyplot(fig3)

st.success("✅ Dashboard Loaded Successfully")
