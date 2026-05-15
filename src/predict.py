import sys, os
sys.path.insert(0, os.path.dirname(__file__))  # adds 'src' folder to Python path
import pickle
from preprocess import TextPreprocessor

def load_model():
    with open('models/sentiment_model.pkl', 'rb') as f:
        return pickle.load(f)

def predict(review: str) -> dict:
    vectorizer, model = load_model()
    processor = TextPreprocessor()
    cleaned = processor.clean(review)
    vec = vectorizer.transform([cleaned])
    prediction = model.predict(vec)[0]
    probability = model.predict_proba(vec)[0]
    return {
        'sentiment': 'POSITIVE 😊' if prediction == 1 else 'NEGATIVE 😞',
        'confidence': f"{max(probability)*100:.1f}%"
    }

if __name__ == '__main__':
    print("=== SentimentSense CLI ===")
    while True:
        review = input("\nEnter a movie review (or 'quit'): ")
        if review.lower() == 'quit':
            break
        result = predict(review)
        print(f"Sentiment  : {result['sentiment']}")
        print(f"Confidence : {result['confidence']}")