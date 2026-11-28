import re
import string
import joblib
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# Download required NLTK assets (runs once)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    if not isinstance(text, str):
        return ""
    # 1. Strip HTML tags
    text = re.sub(r'<.*?>', ' ', text)
    # 2. Lowercase
    text = text.lower()
    # 3. Remove punctuation and numbers
    text = re.sub(r'[^a-z\s]', '', text)
    # 4. Tokenize, remove stopwords, and lemmatize
    words = [
        lemmatizer.lemmatize(word)
        for word in text.split()
        if word not in stop_words and len(word) > 2
    ]
    return " ".join(words)

if __name__ == "__main__":
    print("Loading dataset...")
    df = pd.read_csv("../dataset/reviews.csv")
    df.dropna(subset=['text_', 'label'], inplace=True)

    print("Cleaning review text (this takes ~15 seconds)...")
    df['cleaned_text'] = df['text_'].apply(clean_text)

    # Map labels: CG (Fake) -> 1, OR (Genuine) -> 0
    df['target'] = df['label'].map({'CG': 1, 'OR': 0})

    X_train, X_test, y_train, y_test = train_test_split(
        df['cleaned_text'], df['target'], test_size=0.2, random_state=42
    )

    print("Vectorizing text and training classifier...")
    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    classifier = LogisticRegression(max_iter=1000)
    classifier.fit(X_train_vec, y_train)

    preds = classifier.predict(X_test_vec)
    print(f"\nModel Accuracy: {accuracy_score(y_test, preds) * 100:.2f}%")
    print(classification_report(y_test, preds, target_names=['Genuine (OR)', 'Fake (CG)']))

    # Save artifacts
    joblib.dump(vectorizer, "vectorizer.pkl")
    joblib.dump(classifier, "classifier.pkl")
    print("Saved vectorizer.pkl and classifier.pkl successfully!")