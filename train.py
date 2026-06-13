import pandas as pd
import pickle

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from xgboost import XGBClassifier

df = pd.read_csv("ipl_featured.csv")



encoders = {}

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

    encoders[column] = encoder

with open("encoders.pkl", "wb") as file:
    pickle.dump(
        encoders,
        file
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
        LogisticRegression(
            max_iter=3000
        ),

    "random_forest_model.pkl":
        RandomForestClassifier(
            n_estimators=200,
            random_state=42
        ),

    "xgboost_model.pkl":
        XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            random_state=42,
            eval_metric="mlogloss"
        )
}

for filename, model in models.items():

    print(f"\nTraining {filename}")

    model.fit(
        X_train,
        y_train
    )

    with open(filename, "wb") as file:
        pickle.dump(
            model,
            file
        )

    print(f"{filename} saved")

print("\nAll models trained successfully!")