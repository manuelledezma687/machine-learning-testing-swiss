import pytest
import pandas as pd
from sklearn.model_selection import train_test_split

from app.main import SpamClassifier


@pytest.fixture
def trained_classifier():
    data = pd.read_csv("spam.csv")

    X = data["message"]
    y = data["label"]

    gender = data["gender"]

    X_train, X_test, y_train, y_test, _, gender_test = train_test_split(
        X,
        y,
        gender,
        test_size=0.3,
        random_state=42
    )

    classifier = SpamClassifier()
    classifier.train(X_train, y_train)

    return classifier, X_test, y_test, gender_test