import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report

import joblib


# --------------------------------
# 1. Load Dataset
# --------------------------------

data = pd.read_csv("data/medical_dataset.csv")

print("\nDataset loaded successfully!")
print(data.head())


# --------------------------------
# 2. Select Features
# --------------------------------

X = data[
    [
        "age",
        "temperature",
        "severity",
        "duration_days",
        "previous_medicine"
    ]
]

y = data["risk"]


# --------------------------------
# 3. Convert Risk Labels
# --------------------------------

label_encoder = LabelEncoder()

y_encoded = label_encoder.fit_transform(y)


# --------------------------------
# 4. Split Dataset
# --------------------------------

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y_encoded,

    test_size=0.20,

    random_state=42,

    stratify=y_encoded
)


print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))


# --------------------------------
# 5. Create ML Model
# --------------------------------

model = DecisionTreeClassifier(

    max_depth=4,

    random_state=42
)


# --------------------------------
# 6. Train Model
# --------------------------------

model.fit(X_train, y_train)

print("\nModel training completed!")


# --------------------------------
# 7. Test Model
# --------------------------------

y_prediction = model.predict(X_test)


# --------------------------------
# 8. Accuracy
# --------------------------------

accuracy = accuracy_score(

    y_test,

    y_prediction
)


print("\nModel Accuracy:")

print(

    round(accuracy * 100, 2),

    "%"
)


# --------------------------------
# 9. Classification Report
# --------------------------------

print("\nClassification Report:")

print(

    classification_report(

        y_test,

        y_prediction,

        target_names=label_encoder.classes_,

        zero_division=0

    )

)


# --------------------------------
# 10. Save Model
# --------------------------------

joblib.dump(

    model,

    "medical_risk_model.pkl"

)


# Save label encoder

joblib.dump(

    label_encoder,

    "risk_label_encoder.pkl"

)


print("\nModel saved successfully!")

print("medical_risk_model.pkl")

print("risk_label_encoder.pkl")