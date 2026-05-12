import pandas as pd
import random

df = pd.read_csv("clean_diabetes_chatbot_data.csv")

TARGET_ROWS = 300

intents = df["intent"].unique()

prefix = [
"Can you explain",
"Could you tell me",
"I want to know",
"Please explain",
"Can you briefly explain",
"Help me understand",
"I would like to know",
"Could you explain",
"Tell me",
"Do you know"
]

suffix = [
"",
"in simple terms",
"briefly",
"in detail",
"for patients",
"for beginners",
"for someone new to diabetes",
"for understanding",
"clearly",
"quickly"
]

templates = {
"TREATMENT":[
"how diabetes is treated",
"treatment options for diabetes",
"ways to manage diabetes",
"medications for diabetes",
"how doctors treat diabetes"
],

"CAUSE":[
"what causes diabetes",
"why diabetes develops",
"factors leading to diabetes",
"reasons people get diabetes",
"main causes of diabetes"
],

"MANIFESTATIONS":[
"symptoms of diabetes",
"signs of diabetes",
"early symptoms of diabetes",
"how diabetes symptoms appear",
"common diabetes symptoms"
],

"RISK":[
"risk factors for diabetes",
"who is at risk of diabetes",
"factors increasing diabetes risk",
"who is more likely to get diabetes",
"conditions that increase diabetes risk"
],

"DIET":[
"diet for diabetes patients",
"foods recommended for diabetes",
"foods to avoid with diabetes",
"meal plan for diabetes",
"healthy diet for diabetes"
],

"PREVENTION":[
"how diabetes can be prevented",
"ways to prevent diabetes",
"steps to reduce diabetes risk",
"how to avoid diabetes",
"methods to prevent diabetes"
],

"SELF-MANAGEMENT":[
"how to manage diabetes daily",
"self care for diabetes",
"how patients manage diabetes",
"daily diabetes management",
"how to control diabetes at home"
],

"EXERCISE":[
"exercise for diabetes",
"how exercise helps diabetes",
"workouts for diabetes patients",
"physical activity for diabetes",
"best exercises for diabetes"
]
}

new_rows = []

for intent in intents:

    current_count = len(df[df["intent"] == intent])

    needed = TARGET_ROWS - current_count

    if needed > 0:

        for i in range(needed):

            base = random.choice(templates[intent])

            question = f"{random.choice(prefix)} {base} {random.choice(suffix)}?"

            new_rows.append({
                "question": question,
                "intent": intent
            })

new_df = pd.DataFrame(new_rows)

augmented_df = pd.concat([df, new_df], ignore_index=True)

augmented_df.to_csv("augmented_diabetes_dataset.csv", index=False)

print("Dataset Augmented Successfully")
print("Total rows:", len(augmented_df))
print("\nIntent distribution:")
print(augmented_df["intent"].value_counts())