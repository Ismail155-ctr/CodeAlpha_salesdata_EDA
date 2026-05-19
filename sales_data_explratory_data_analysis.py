# ==========================================
# EXPLORATORY DATA ANALYSIS (EDA) PROJECT
# ==========================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

pd.set_option('display.max_columns', None)


df = pd.read_csv("sales_data.csv", encoding='latin1')

print("\n================ FIRST 5 ROWS ================\n")
print(df.head())

print("\n================ DATASET SHAPE ================\n")
print("Rows :", df.shape[0])
print("Columns :", df.shape[1])

print("\n================ COLUMN NAMES ================\n")
print(df.columns)

print("\n================ DATA TYPES ================\n")
print(df.dtypes)

print("\n================ DATASET INFO ================\n")
print(df.info())

print("\n================ STATISTICAL SUMMARY ================\n")
print(df.describe())


print("\n================ BUSINESS QUESTIONS ================\n")

questions = [
    "1. Which region generates the highest sales?",
    "2. Which product category is most profitable?",
    "3. Which city has maximum orders?",
    "4. Are there seasonal sales trends?",
    "5. Which products are underperforming?",
    "6. Is discount affecting profit?",
    "7. Which customer segment contributes most revenue?"
]

for q in questions:
    print(q)


print("\n================ MISSING VALUES ================\n")
print(df.isnull().sum())

# Visualize Missing Values
plt.figure(figsize=(10,5))
sns.heatmap(df.isnull(), cbar=False, cmap='viridis')
plt.title("Missing Values Heatmap")
plt.show()


print("\n================ DUPLICATE RECORDS ================\n")
print("Duplicate Rows :", df.duplicated().sum())

# Remove duplicates
df.drop_duplicates(inplace=True)

# Convert date column if available
if 'Order Date' in df.columns:
    df['Order Date'] = pd.to_datetime(df['Order Date'])


# Distribution of Sales
plt.figure(figsize=(8,5))
sns.histplot(df['Sales'], bins=30, kde=True)
plt.title("Sales Distribution")
plt.xlabel("Sales")
plt.ylabel("Frequency")
plt.show()

# Distribution of Profit
plt.figure(figsize=(8,5))
sns.histplot(df['Profit'], bins=30, kde=True)
plt.title("Profit Distribution")
plt.xlabel("Profit")
plt.ylabel("Frequency")
plt.show()


plt.figure(figsize=(8,5))
sns.countplot(x='Category', data=df)
plt.title("Products by Category")
plt.show()

# Sales by Category
category_sales = df.groupby('Category')['Sales'].sum().sort_values()

plt.figure(figsize=(8,5))
category_sales.plot(kind='barh')
plt.title("Total Sales by Category")
plt.xlabel("Sales")
plt.show()


region_sales = df.groupby('Region')['Sales'].sum()

plt.figure(figsize=(8,5))
region_sales.plot(kind='pie', autopct='%1.1f%%')
plt.title("Sales by Region")
plt.ylabel("")
plt.show()


top_products = df.groupby('Product Name')['Sales'].sum().sort_values(ascending=False).head(10)

plt.figure(figsize=(10,6))
top_products.plot(kind='bar')
plt.title("Top 10 Products by Sales")
plt.xlabel("Product")
plt.ylabel("Sales")
plt.xticks(rotation=75)
plt.show()


segment_sales = df.groupby('Segment')['Sales'].sum()

plt.figure(figsize=(8,5))
sns.barplot(x=segment_sales.index, y=segment_sales.values)
plt.title("Sales by Customer Segment")
plt.xlabel("Segment")
plt.ylabel("Sales")
plt.show()


plt.figure(figsize=(8,5))
sns.scatterplot(x='Discount', y='Profit', data=df)
plt.title("Discount vs Profit")
plt.show()

# Correlation
correlation = df[['Sales', 'Profit', 'Discount', 'Quantity']].corr()

print("\n================ CORRELATION MATRIX ================\n")
print(correlation)

plt.figure(figsize=(8,5))
sns.heatmap(correlation, annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.show()


if 'Order Date' in df.columns:

    monthly_sales = df.groupby(df['Order Date'].dt.to_period('M'))['Sales'].sum()

    monthly_sales.index = monthly_sales.index.astype(str)

    plt.figure(figsize=(12,6))
    monthly_sales.plot()
    plt.title("Monthly Sales Trend")
    plt.xlabel("Month")
    plt.ylabel("Sales")
    plt.xticks(rotation=45)
    plt.show()


plt.figure(figsize=(8,5))
sns.boxplot(x=df['Sales'])
plt.title("Sales Outliers")
plt.show()

plt.figure(figsize=(8,5))
sns.boxplot(x=df['Profit'])
plt.title("Profit Outliers")
plt.show()


from scipy.stats import ttest_ind

# Compare profit between two categories
cat1 = df[df['Category'] == df['Category'].unique()[0]]['Profit']
cat2 = df[df['Category'] == df['Category'].unique()[1]]['Profit']

t_stat, p_value = ttest_ind(cat1, cat2)

print("\n================ HYPOTHESIS TEST ================\n")
print("T-Statistic :", t_stat)
print("P-Value :", p_value)

if p_value < 0.05:
    print("Result : Significant difference between categories")
else:
    print("Result : No significant difference between categories")


high_discount_loss = df[(df['Discount'] > 0.5) & (df['Profit'] < 0)]

print("\n================ HIGH DISCOUNT LOSS ORDERS ================\n")
print(high_discount_loss.head())


print("\n================ FINAL INSIGHTS ================\n")

print("""
1. Identified top-performing product categories.
2. Found regions generating highest revenue.
3. Detected impact of discount on profit.
4. Observed seasonal sales trends.
5. Identified outliers and anomalies.
6. Checked missing values and duplicate records.
7. Validated statistical assumptions using hypothesis testing.
""")

print("\nEDA PROJECT COMPLETED SUCCESSFULLY")