

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load Dataset
df = sns.load_dataset('titanic')

# Display first five rows
print("First 5 Rows:")
print(df.head())

# Dataset Shape
print("\nDataset Shape:")
print(df.shape)

# Column Types
print("\nColumn Data Types:")
print(df.dtypes)

# Missing Values
print("\nMissing Values:")
print(df.isnull().sum())

# Basic Statistics
print("\nBasic Statistics:")
print(df.describe())

# Histogram
plt.hist(df['age'].dropna(), bins=20)
plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Frequency")
plt.savefig("histogram.png")
plt.show()

# Bar Chart
sns.countplot(data=df, x='survived')
plt.title("Survival Count")
plt.savefig("bar_chart.png")
plt.show()

# Scatter Plot
plt.scatter(df['age'], df['fare'])
plt.title("Age vs Fare")
plt.xlabel("Age")
plt.ylabel("Fare")
plt.savefig("scatter_plot.png")
plt.show()

# Correlation Heatmap
sns.heatmap(df.select_dtypes(include='number').corr(), annot=True)
plt.title("Correlation Heatmap")
plt.savefig("heatmap.png")
plt.show()
