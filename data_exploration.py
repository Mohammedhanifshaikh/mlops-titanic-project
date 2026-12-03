
import pandas as pd

# Load Titanic dataset
df = pd.read_csv("data/train.csv")

# 1. Display first 5 rows
print("\n--- FIRST 5 ROWS ---")
print(df.head())

# 2. Dataset information
print("\n--- DATASET INFORMATION ---")
df.info()

# 3. Statistical description
print("\n--- STATISTICAL DESCRIPTION ---")
print(df.describe())

# 4. Check missing values
print("\n--- MISSING VALUES BEFORE CLEANING ---")
print(df.isnull().sum())

# 5. Fill missing Age with median
age_median = df["Age"].median()
df["Age"] = df["Age"].fillna(age_median)

print("\nAge missing values filled with:", age_median)

# 6. Fill missing Embarked with mode
embarked_mode = df["Embarked"].mode()[0]
df["Embarked"] = df["Embarked"].fillna(embarked_mode)

print("\nEmbarked missing values filled with:", embarked_mode)

# 7. Check missing values after cleaning
print("\n--- MISSING VALUES AFTER CLEANING ---")
print(df.isnull().sum())

# 8. Save cleaned dataset
df.to_csv("data/titanic_cleaned.csv", index=False)

print("\nCleaned dataset saved successfully!")
