import joblib


def load_model():
    model = joblib.load("sentiment_model.pkl")
    labels = joblib.load("labels.pkl")
    return model, labels


def predict_text(text_list):
    model, labels = load_model()

    predictions = model.predict(text_list)

    for text, pred in zip(text_list, predictions):
        print(f"\nText: {text}")
        print(f"Prediction: {labels[pred]}")


if __name__ == "__main__":
    sample_texts = [
        "NASA launched a new satellite into space",
        "The hockey match was very intense and exciting"
    ]

    predict_text(sample_texts)