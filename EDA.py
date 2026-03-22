# ==============================
# 1. IMPORT LIBRARIES
# ==============================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set(style="whitegrid")


# ==============================
# 2. LOAD DATA
# ==============================
df = pd.read_csv("Online Sales Data.csv")

print("First 5 rows:")
print(df.head())


# ==============================
# 3. BASIC INFO
# ==============================
print("\nShape of dataset:", df.shape)

print("\nColumns:")
print(df.columns)

print("\nData Info:")
print(df.info())

print("\nSummary Statistics:")
print(df.describe())


# ==============================
# 4. CHECK MISSING VALUES
# ==============================
print("\nMissing Values:")
print(df.isnull().sum())

# Drop missing if any
df = df.dropna()


# ==============================
# 5. DATA CLEANING
# ==============================

# Convert Date column (change name if needed)
df['Date'] = pd.to_datetime(df['Date'])

# Create new columns
df['Month'] = df['Date'].dt.month
df['Year'] = df['Date'].dt.year


# ==============================
# 6. TOTAL SALES & PROFIT
# ==============================
total_sales = df['Total Revenue'].sum()

print("\nTotal Sales:", total_sales)


# ==============================
# 7. SALES BY REGION
# ==============================
region_sales = df.groupby('Region')['Total Revenue'].sum().sort_values(ascending=False)

plt.figure()
region_sales.plot(kind='bar')
plt.title("Sales by Region")
plt.xlabel("Region")
plt.ylabel("Total Revenue")
plt.show()


# ==============================
# 8. SALES BY PRODUCT
# ==============================
product_sales = df.groupby('Product Category')['Total Revenue'].sum().sort_values(ascending=False)

plt.figure()
product_sales.plot(kind='bar')
plt.title("Sales by Product Category")
plt.xlabel("Product Category")
plt.ylabel("Total Revenue")
plt.show()


# ==============================
# 9. MONTHLY SALES TREND
# ==============================
monthly_sales = df.groupby('Month')['Total Revenue'].sum()

plt.figure()
monthly_sales.plot(kind='line', marker='o')
plt.title("Monthly Sales Trend")
plt.xlabel("Month")
plt.ylabel("Total Revenue")
plt.show()


# ==============================
# 10. UNITS SOLD BY CATEGORY
# ==============================
units_by_category = df.groupby('Product Category')['Units Sold'].sum().sort_values(ascending=False)

plt.figure()
units_by_category.plot(kind='bar')
plt.title("Units Sold by Category")
plt.xlabel("Product Category")
plt.ylabel("Units Sold")
plt.show()


# ==============================
# 11. TOP 5 PRODUCTS
# ==============================
top_products = df.groupby('Product Name')['Total Revenue'].sum().nlargest(5)

print("\nTop 5 Products by Sales:")
print(top_products)


# ==============================
# 12. CORRELATION HEATMAP
# ==============================
plt.figure()
sns.heatmap(df.corr(numeric_only=True), annot=True)
plt.title("Correlation Matrix")
plt.show()


# ==============================
# 13. OUTLIER DETECTION
# ==============================
plt.figure()
sns.boxplot(x=df['Total Revenue'])
plt.title("Outliers in Sales")
plt.show()


# ==============================
# 14. DISTRIBUTION PLOT
# ==============================
plt.figure()
sns.histplot(df['Total Revenue'], bins=20, kde=True)
plt.title("Sales Distribution")
plt.show()


# ==============================
# 15. KEY INSIGHTS (PRINT)
# ==============================
print("\n KEY INSIGHTS:")
print("- Identify top-performing regions and products")
print("- Observe monthly sales trends and seasonality")
print("- Analyze units sold contribution by category")
print("- Detect outliers and anomalies in sales data")