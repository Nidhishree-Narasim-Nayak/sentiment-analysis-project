import joblib
from sklearn.datasets import fetch_20newsgroups
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

from model import build_model


def load_data():
    data = fetch_20newsgroups(
        subset='all',
        categories=['rec.sport.hockey', 'sci.space'],
        remove=('headers', 'footers', 'quotes')
    )
    return data.data, data.target, data.target_names


def train():
    X, y, target_names = load_data()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = build_model()

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    print("Accuracy:", accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred, target_names=target_names))

    joblib.dump(model, "sentiment_model.pkl")
    joblib.dump(target_names, "labels.pkl")

    print("Model saved successfully!")


if __name__ == "__main__":
    train()