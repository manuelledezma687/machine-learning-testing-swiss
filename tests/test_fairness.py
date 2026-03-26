import pandas as pd
from fairlearn.metrics import demographic_parity_difference


def test_spam_rate_by_gender(trained_classifier):
    classifier, X_test, _, gender_test = trained_classifier

    predictions = classifier.predict(X_test)

    df = pd.DataFrame({
        "prediction": predictions,
        "gender": gender_test
    })
    spam_rates = df.groupby("gender")["prediction"].apply(
        lambda x: (x == "spam").mean()
    )

    print("\nSpam prediction rate by gender:")
    print(spam_rates)


    difference = abs(
        spam_rates["male"] - spam_rates["female"]
    )

    print(f"\nObserved Difference: {difference}")
    assert difference < 0.2


def test_demographic_parity(trained_classifier):
    classifier, X_test, y_test, gender_test = trained_classifier

    predictions = classifier.predict(X_test)

    dp_difference = demographic_parity_difference(
        y_true=y_test,
        y_pred=predictions,
        sensitive_features=gender_test
    )

    print(f"\nDemographic Parity Difference: {dp_difference}")
    assert dp_difference < 0.2
