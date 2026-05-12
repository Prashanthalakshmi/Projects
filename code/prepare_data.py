import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder

# Load cleaned dataset
df = pd.read_csv("cleaned_augmented_dataset.csv")

print("Dataset loaded successfully")
print("Total rows:", len(df))

# Features and labels
X = df["question"]
y = df["intent"]

# Convert text to TF-IDF features
vectorizer = TfidfVectorizer()

X_vectorized = vectorizer.fit_transform(X)

# Encode intent labels
label_encoder = LabelEncoder()

y_encoded = label_encoder.fit_transform(y)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X_vectorized,
    y_encoded,
    test_size=0.2,
    random_state=42
)

# Save objects
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))
pickle.dump(label_encoder, open("label_encoder.pkl", "wb"))
pickle.dump((X_train, X_test, y_train, y_test), open("data.pkl", "wb"))

print("\nData preparation completed")

print("\nTraining samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])