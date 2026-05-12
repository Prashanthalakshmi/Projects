import pandas as pd
import re

# Load augmented dataset
df = pd.read_csv("augmented_diabetes_dataset.csv")

def clean_text(text):

    text = text.lower()

    # remove special characters
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)

    # remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()

    return text

df["question"] = df["question"].apply(clean_text)

# Save cleaned dataset
df.to_csv("cleaned_augmented_dataset.csv", index=False)

print("Dataset cleaned successfully")
print("Total rows:", len(df))
print("\nIntent distribution:")
print(df["intent"].value_counts())