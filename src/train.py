import pandas as pd
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from preprocess import TextPreprocessor

def train():
    # Load dataset (path relative to project root)
    df = pd.read_csv('data/reviews.csv')
    print(f"Dataset loaded: {len(df)} rows")

    processor = TextPreprocessor()
    df['clean_review'] = df['review'].apply(processor.clean)
    df['label'] = df['sentiment'].map({'positive': 1, 'negative': 0})

    X_train, X_test, y_train, y_test = train_test_split(
        df['clean_review'], df['label'], test_size=0.2, random_state=42
    )

    vectorizer = TfidfVectorizer(max_features=10000, ngram_range=(1, 2))
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_vec, y_train)

    y_pred = model.predict(X_test_vec)
    print("\n--- Classification Report ---")
    print(classification_report(y_test, y_pred, target_names=['Negative', 'Positive']))

    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Negative', 'Positive'],
                yticklabels=['Negative', 'Positive'])
    plt.title('Confusion Matrix — SentimentSense')
    plt.savefig('confusion_matrix.png')
    print("Confusion matrix saved as confusion_matrix.png")

    with open('models/sentiment_model.pkl', 'wb') as f:
        pickle.dump((vectorizer, model), f)
    print("Model saved to models/sentiment_model.pkl")

if __name__ == '__main__':
    train()