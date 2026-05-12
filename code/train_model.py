import pickle

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

from xgboost import XGBClassifier #type: ignore

# Load prepared data
X_train, X_test, y_train, y_test = pickle.load(open("data.pkl", "rb"))

print("Training models...\n")

# -----------------------------
# Logistic Regression Model
# -----------------------------

lr_model = LogisticRegression(max_iter=1000)

lr_model.fit(X_train, y_train)

y_pred_lr = lr_model.predict(X_test)

print("Logistic Regression Results")
print("Accuracy:", accuracy_score(y_test, y_pred_lr))
print(classification_report(y_test, y_pred_lr))


# -----------------------------
# XGBoost Model
# -----------------------------

xgb_model = XGBClassifier(
    use_label_encoder=False,
    eval_metric='mlogloss'
)

xgb_model.fit(X_train, y_train)

y_pred_xgb = xgb_model.predict(X_test)

print("\nXGBoost Results")
print("Accuracy:", accuracy_score(y_test, y_pred_xgb))
print(classification_report(y_test, y_pred_xgb))

# Save best model (Logistic Regression for now)

pickle.dump(lr_model, open("intent_model.pkl", "wb"))

print("\nModel saved as intent_model.pkl")