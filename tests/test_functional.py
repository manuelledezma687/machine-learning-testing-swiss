
import pytest
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score

from app.main import SpamClassifier


def test_classifier_initialization():
    """
    Basic sanity check.

    """
    classifier = SpamClassifier()
    assert classifier.is_trained is False


def test_spam_keywords_detection(trained_classifier):
    """
    Functional spam validation.

    """

    classifier, _, _, _ = trained_classifier

    spam_messages = [
        "Win free money now",
        "Click here for prize",
        "Congratulations you won"
    ]

    predictions = classifier.predict(spam_messages)

    assert sum(p == "spam" for p in predictions) >= 2


def test_ham_messages_detection(trained_classifier):
    """
    Validate legitimate messages remain valid.

    """

    classifier, _, _, _ = trained_classifier

    ham_messages = [
        "Let's schedule a meeting",
        "Can you send the report?",
        "Thanks for your help"
    ]

    predictions = classifier.predict(ham_messages)

    assert sum(p == "ham" for p in predictions) >= 2


def test_minimum_accuracy(trained_classifier):
    """
    Global performance validation.

    """

    classifier, X_test, y_test, _ = trained_classifier

    predictions = classifier.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    print(f"\nGlobal Accuracy: {accuracy}")

    assert accuracy >= 0.7
