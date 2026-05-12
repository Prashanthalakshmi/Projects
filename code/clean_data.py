import pandas as pd

# load merged dataset
df = pd.read_csv("combined_dataset.csv")

# remove unnecessary columns
df = df.drop(columns=["Unnamed: 0", "person_ID", "qx_ID", "gender"], errors="ignore")

# remove empty questions
df = df.dropna(subset=["Qx"])

# reset index
df = df.reset_index(drop=True)

print("Cleaned dataset shape:", df.shape)

# save cleaned dataset
df.to_csv("cleaned_dataset.csv", index=False)

print("Cleaned dataset saved!")

# Create clean_diabetes_chatbot_data.csv from cleaned data
# -------------------------------------------------

# Main intents used in chatbot
intent_priority = [
    "CAUSE",
    "RISK",
    "PREVENTION",
    "MANIFESTATIONS",
    "TREATMENT",
    "DIET",
    "EXERCISE",
    "SELF-MANAGEMENT"
]

# Keep only rows where at least one target intent is 1
chatbot_df = df[df[intent_priority].sum(axis=1) > 0].copy()

# Pick one intent based on priority order
def get_intent(row):
    for intent in intent_priority:
        if row[intent] == 1:
            return intent
    return None

chatbot_df["intent"] = chatbot_df.apply(get_intent, axis=1)

# Keep only question and intent
chatbot_df = chatbot_df[["Qx", "intent"]].copy()
chatbot_df = chatbot_df.rename(columns={"Qx": "question"})

# Remove empty rows if any
chatbot_df = chatbot_df.dropna(subset=["question", "intent"])
chatbot_df["question"] = chatbot_df["question"].astype(str).str.strip()

# Drop duplicate question-intent pairs
chatbot_df = chatbot_df.drop_duplicates()

# Reset index and save
chatbot_df = chatbot_df.reset_index(drop=True)
chatbot_df.to_csv("clean_diabetes_chatbot_data.csv", index=False)

print("clean_diabetes_chatbot_data.csv created successfully")
print("Total rows in cleaned_dataset.csv:", len(df))
print("Total rows in clean_diabetes_chatbot_data.csv:", len(chatbot_df))