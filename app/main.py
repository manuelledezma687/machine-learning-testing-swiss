from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB


class SpamClassifier:
    """
    Simple ML wrapper used as System Under Test (SUT).
    """

    def __init__(self):
        self.vectorizer = CountVectorizer()
        self.model = MultinomialNB()
        self.is_trained = False

    def train(self, X_train, y_train):
        """
        Train model from labeled examples.
        """
        X_counts = self.vectorizer.fit_transform(X_train)
        self.model.fit(X_counts, y_train)
        self.is_trained = True

    def predict(self, X):
        """
        Prediction API — our main testing entry point.
        """
        if not self.is_trained:
            raise ValueError("Model must be trained first")

        X_counts = self.vectorizer.transform(X)
        return self.model.predict(X_counts)