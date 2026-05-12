import pandas as pd
import random
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def clean_text(text):
    text = str(text).lower().strip()
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

FOOD_EAT_ANSWERS = [
    "People with diabetes can eat vegetables, whole grains, beans, lentils, eggs, fish, lean chicken, nuts, and low-fat dairy in balanced portions.",
    "A good diabetic meal can include fiber-rich foods such as vegetables, whole grains, pulses, and healthy proteins because they help support better blood sugar control.",
    "Foods that are usually better for diabetes include leafy vegetables, oats, brown rice, beans, dal, yogurt, eggs, and lean protein."
]

FOOD_AVOID_ANSWERS = [
    "People with diabetes should avoid or limit sugary drinks, sweets, cakes, pastries, white bread, and heavily processed snacks.",
    "Foods to avoid in diabetes include soft drinks, candy, desserts, refined carbohydrates, and foods high in added sugar.",
    "A diabetic patient should try to limit sugary foods, deep-fried foods, and highly processed foods because they can raise blood sugar quickly."
]

EXERCISE_TYPE_ANSWERS = [
    "Walking, cycling, swimming, stretching, and light strength training are good exercises for many people with diabetes.",
    "A diabetic patient can usually do moderate exercises such as brisk walking, yoga, light jogging, cycling, and resistance training.",
    "Good exercises for diabetes include walking, swimming, simple home workouts, and strength training done regularly."
]

EXERCISE_TIME_ANSWERS = [
    "About 30 minutes of moderate exercise on most days of the week is commonly recommended for many people with diabetes.",
    "Many people with diabetes are advised to do around 150 minutes of moderate physical activity per week, which is about 30 minutes for 5 days.",
    "A simple goal is around 30 minutes of exercise most days, but it is always best to follow a doctor’s advice based on individual health."
]

SYMPTOM_ANSWERS = [
    "Common symptoms of diabetes include increased thirst, frequent urination, tiredness, blurred vision, slow healing, and unexplained weight changes.",
    "Signs of diabetes may include fatigue, frequent hunger, frequent urination, blurred vision, and slow wound healing."
]

CAUSE_ANSWERS = [
    "Diabetes can be caused by a combination of genetic factors, insulin resistance, obesity, poor diet, and low physical activity.",
    "The causes of diabetes may include family history, unhealthy lifestyle, excess weight, and problems with insulin production or use."
]

PREVENTION_ANSWERS = [
    "Diabetes risk can often be reduced by maintaining a healthy weight, eating balanced meals, exercising regularly, and limiting sugary foods.",
    "To help prevent diabetes, people are generally advised to stay active, manage weight, and follow a healthy diet."
]

TREATMENT_ANSWERS = [
    "Diabetes treatment may include healthy eating, regular exercise, blood sugar monitoring, oral medicines, or insulin depending on the condition.",
    "Treatment for diabetes usually focuses on diet, exercise, medicines if needed, and regular blood sugar control."
]

SELF_MANAGEMENT_ANSWERS = [
    "Diabetes self-management includes monitoring blood sugar, taking medicines on time, eating balanced meals, exercising regularly, and attending checkups.",
    "Managing diabetes daily involves healthy eating, physical activity, glucose monitoring, and following the treatment plan."
]

RISK_ANSWERS = [
    "Risk factors for diabetes include family history, obesity, poor diet, low physical activity, age, and high blood pressure.",
    "A person may be at higher risk of diabetes if they have excess weight, family history, inactive lifestyle, or unhealthy eating habits."
]

def detect_rule_intent(text, last_topic=None):
    t = clean_text(text)

    eat_words = ["eat", "eating", "meal", "meals", "diet", "foods to eat", "what food", "what foods", "good food", "best food"]
    avoid_words = ["avoid", "avoiding", "not eat", "shouldnt eat", "should not eat", "foods to avoid", "bad food", "limit", "sugary"]
    exercise_words = ["exercise", "exercises", "walk", "walking", "jogging", "swimming", "cycling", "workout", "physical activity", "yoga", "gym", "strength training"]
    duration_words = ["how much time", "how long", "how many minutes", "duration", "per day", "per week"]
    symptom_words = ["symptom", "symptoms", "sign", "signs", "thirst", "urination", "fatigue", "blurred vision", "tired", "weakness"]
    cause_words = ["cause", "causes", "why diabetes", "reason for diabetes", "what causes"]
    prevent_words = ["prevent", "prevention", "avoid getting", "reduce risk", "stop diabetes"]
    treat_words = ["treat", "treatment", "medicine", "medicines", "medication", "insulin", "tablet", "tablets", "control diabetes"]
    manage_words = ["manage", "monitor", "self care", "daily care", "check sugar", "blood sugar monitoring"]
    risk_words = ["risk", "risky", "chance", "likely", "high risk"]

    if any(w in t for w in duration_words):
        if last_topic == "EXERCISE":
            return "EXERCISE_TIME"
        return "EXERCISE_TIME"

    if any(w in t for w in avoid_words) and ("food" in t or "diet" in t or "eat" in t or "foods" in t):
        return "FOOD_AVOID"

    if any(w in t for w in eat_words) and ("food" in t or "diet" in t or "meal" in t or "foods" in t):
        return "FOOD_EAT"

    if any(w in t for w in exercise_words):
        return "EXERCISE"

    if any(w in t for w in symptom_words):
        return "MANIFESTATIONS"

    if any(w in t for w in cause_words):
        return "CAUSE"

    if any(w in t for w in prevent_words):
        return "PREVENTION"

    if any(w in t for w in treat_words):
        return "TREATMENT"

    if any(w in t for w in manage_words):
        return "SELF-MANAGEMENT"

    if any(w in t for w in risk_words):
        return "RISK"

    return None

def answer_from_rule_intent(rule_intent):
    mapping = {
        "FOOD_EAT": FOOD_EAT_ANSWERS,
        "FOOD_AVOID": FOOD_AVOID_ANSWERS,
        "EXERCISE": EXERCISE_TYPE_ANSWERS,
        "EXERCISE_TIME": EXERCISE_TIME_ANSWERS,
        "MANIFESTATIONS": SYMPTOM_ANSWERS,
        "CAUSE": CAUSE_ANSWERS,
        "PREVENTION": PREVENTION_ANSWERS,
        "TREATMENT": TREATMENT_ANSWERS,
        "SELF-MANAGEMENT": SELF_MANAGEMENT_ANSWERS,
        "RISK": RISK_ANSWERS
    }
    return random.choice(mapping[rule_intent])

questions_df = pd.read_csv("cleaned_augmented_dataset.csv")
answers_df = pd.read_csv("answers_dataset_clean.csv")

questions_df["clean_question"] = questions_df["question"].apply(clean_text)

vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
X = vectorizer.fit_transform(questions_df["clean_question"])

def get_bot_response(user_input, last_topic=None):
    cleaned_input = clean_text(user_input)

    rule_intent = detect_rule_intent(cleaned_input, last_topic=last_topic)

    if rule_intent is not None:
        response = answer_from_rule_intent(rule_intent)

        if rule_intent in ["FOOD_EAT", "FOOD_AVOID"]:
            last_topic = "DIET"
        elif rule_intent in ["EXERCISE", "EXERCISE_TIME"]:
            last_topic = "EXERCISE"
        else:
            last_topic = rule_intent

        return response, last_topic

    user_vector = vectorizer.transform([cleaned_input])
    similarities = cosine_similarity(user_vector, X).flatten()
    best_idx = similarities.argmax()
    best_score = similarities[best_idx]

    if best_score < 0.10:
        return "Sorry, I don't have an answer for that.", None

    matched_intent = questions_df.iloc[best_idx]["intent"]
    possible_answers = answers_df[answers_df["intent"] == matched_intent]["answer"].tolist()

    if possible_answers:
        return random.choice(possible_answers), matched_intent

    return "Sorry, I don't have an answer for that.", None

if __name__ == "__main__":
    print("Diabetes Chatbot is ready!")
    print("Type 'exit' to stop.\n")

    last_topic = None

    while True:
        user_input = input("You: ")

        if user_input.lower() == "exit":
            print("Bot: Goodbye! Stay healthy.")
            break

        response, last_topic = get_bot_response(user_input, last_topic)
        print("Bot:", response)