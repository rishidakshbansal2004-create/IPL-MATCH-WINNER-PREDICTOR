import pandas as pd
import pickle

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

df = pd.read_csv("ipl_featured.csv")

columns_to_encode = [
    "venue",
    "team1",
    "team2",
    "toss_winner",
    "toss_decision",
    "match_winner"
]

for column in columns_to_encode:

    encoder = LabelEncoder()

    df[column] = encoder.fit_transform(
        df[column]
    )

X = df.drop(
    columns=["match_winner"]
)

y = df["match_winner"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

models = {
    "logistic_model.pkl":
        pickle.load(
            open(
                "logistic_model.pkl",
                "rb"
            )
        ),

    "random_forest_model.pkl":
        pickle.load(
            open(
                "random_forest_model.pkl",
                "rb"
            )
        ),

    "xgboost_model.pkl":
        pickle.load(
            open(
                "xgboost_model.pkl",
                "rb"
            )
        )
}

best_accuracy = 0
best_model = None
best_model_name = ""

for model_name, model in models.items():

    predictions = model.predict(
        X_test
    )

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    precision = precision_score(
        y_test,
        predictions,
        average="weighted"
    )

    recall = recall_score(
        y_test,
        predictions,
        average="weighted"
    )

    f1 = f1_score(
        y_test,
        predictions,
        average="weighted"
    )

    print("\n" + "=" * 50)
    print(model_name)
    print("=" * 50)

    print(
        f"Accuracy : {accuracy:.4f}"
    )

    print(
        f"Precision: {precision:.4f}"
    )

    print(
        f"Recall   : {recall:.4f}"
    )

    print(
        f"F1 Score : {f1:.4f}"
    )

    if accuracy > best_accuracy:

        best_accuracy = accuracy
        best_model = model
        best_model_name = model_name

with open(
    "best_model.pkl",
    "wb"
) as file:

    pickle.dump(
        best_model,
        file
    )

with open(
    "best_model_name.txt",
    "w"
) as file:

    file.write(
        best_model_name
    )

print("\nBest Model:", best_model_name)
print("Accuracy:", best_accuracy)