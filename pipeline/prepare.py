import os
import pandas as pd

from sklearn.model_selection import train_test_split

RANDOM_STATE = 42

print("Loading Titanic dataset...")
df = pd.read_csv("data/train.csv")

print("Dataset shape:", df.shape)

required_columns = [
    "Pclass", "Sex", "Age", "SibSp",
    "Parch", "Fare", "Embarked", "Survived"
]

missing = set(required_columns) - set(df.columns)
if missing:
    raise ValueError(f"Missing required columns: {missing}")

df = df[required_columns].copy()

# Split into train (60%), validation (20%), and test (20%).
train_df, temp_df = train_test_split(
    df,
    test_size=0.4,
    random_state=RANDOM_STATE,
    stratify=df["Survived"]
)

validation_df, test_df = train_test_split(
    temp_df,
    test_size=0.5,
    random_state=RANDOM_STATE,
    stratify=temp_df["Survived"]
)

os.makedirs("data/processed", exist_ok=True)

train_df.to_csv("data/processed/train.csv", index=False)
validation_df.to_csv("data/processed/validation.csv", index=False)
test_df.to_csv("data/processed/test.csv", index=False)

print("Data preparation completed!")
print("Training records:", len(train_df))
print("Validation records:", len(validation_df))
print("Testing records:", len(test_df))
