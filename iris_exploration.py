import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Load dataset
iris = sns.load_dataset("iris")

# Display first 5 rows
print("First 5 rows of the dataset:")
print(iris.head())

# Dataset info
print("\nDataset Info:")
print(iris.info())

# Statistical summary
print("\nStatistical Summary:")
print(iris.describe())

# Missing values check
print("\nMissing Values in each column:")
print(iris.isnull().sum())

# Plot settings
sns.set(style="whitegrid")

# Histograms
iris.hist(figsize=(10, 6), edgecolor='black')
plt.suptitle("Feature Distributions", fontsize=16)
plt.show()

# Pairplot
sns.pairplot(iris, hue="species", height=2)
plt.suptitle("Pairwise Feature Relationships", y=1.02)
plt.show()

# Boxplots by species
plt.figure(figsize=(10, 6))
for i, column in enumerate(iris.columns[:-1], 1):
    plt.subplot(2, 2, i)
    sns.boxplot(x="species", y=column, data=iris)
plt.tight_layout()
plt.suptitle("Feature Distribution by Species", y=1.02)
plt.show()
