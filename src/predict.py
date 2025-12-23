# predict.py
import joblib
from preprocessing import clean_text, dummy_preprocessor, dummy_tokenizer

MODEL_PATH = "models/sentiment_model.joblib"
VECT_PATH = "models/tfidf_vectorizer.joblib"

# Load model & vectorizer once
model = joblib.load(MODEL_PATH)
tfidf = joblib.load(VECT_PATH)


def predict_sentiment(text_list):
    """
    Clean text → TFIDF transform → model predict → return predictions + confidence.
    
    - Maps integer labels to "Positive"/"Negative"
    - Handles batch prediction efficiently
    - Safely calculates confidence if available
    """
    # 1️⃣ Clean all texts
    cleaned = [clean_text(t) for t in text_list]

    # 2️⃣ Transform all texts at once
    X = tfidf.transform(cleaned)

    # 3️⃣ Predict labels
    preds = model.predict(X)

    # 4️⃣ Check if model supports probabilities
    has_proba = hasattr(model, "predict_proba")
    probs = model.predict_proba(X) if has_proba else None

    # 5️⃣ Build results
    results = []
    for i, t in enumerate(text_list):
        # For Train and valid dataset
        # Map integer label to string
        # label = "Positive" if preds[i] == 1 else "Negative"
        # item = {
        #     "text": t,
        #     "prediction": label
        # }

        # For twitter_training and twitter_validation dataset
        item = {
            "text": t,
            "prediction": str(preds[i])
        }
        # Add confidence if available
        if has_proba:
            item["confidence"] = float(max(probs[i]))

        results.append(item)

    return results
