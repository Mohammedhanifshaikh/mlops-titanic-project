
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Load cleaned Titanic dataset
df = pd.read_csv("data/titanic_cleaned.csv")

# Create charts folder
os.makedirs("charts", exist_ok=True)

sns.set_theme(style="whitegrid")

# --------------------------------
# CHART 1: Survival by Gender
# --------------------------------

plt.figure(figsize=(8, 5))

sns.barplot(
    data=df,
    x="Sex",
    y="Survived",
    errorbar=None
)

plt.title("Titanic Survival Rate by Gender")
plt.xlabel("Gender")
plt.ylabel("Survival Rate")
plt.ylim(0, 1)

plt.savefig("charts/survival_by_gender.png", dpi=300)
plt.show()


# --------------------------------
# CHART 2: Survival by Passenger Class
# --------------------------------

plt.figure(figsize=(8, 5))

sns.barplot(
    data=df,
    x="Pclass",
    y="Survived",
    errorbar=None
)

plt.title("Titanic Survival Rate by Passenger Class")
plt.xlabel("Passenger Class")
plt.ylabel("Survival Rate")
plt.ylim(0, 1)

plt.savefig("charts/survival_by_class.png", dpi=300)
plt.show()


# --------------------------------
# CHART 3: Age Distribution
# --------------------------------

plt.figure(figsize=(8, 5))

sns.histplot(
    data=df,
    x="Age",
    bins=30,
    kde=True
)

plt.title("Titanic Passenger Age Distribution")
plt.xlabel("Age")
plt.ylabel("Number of Passengers")

plt.savefig("charts/age_distribution.png", dpi=300)
plt.show()

print("All 3 charts generated successfully!")
