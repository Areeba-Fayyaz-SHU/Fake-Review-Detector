import os
import re
import sqlite3
from datetime import datetime
import joblib
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

# Load NLTK resources
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

# Load trained ML artifacts
VECTORIZER_PATH = os.path.join("model", "vectorizer.pkl")
CLASSIFIER_PATH = os.path.join("model", "classifier.pkl")
vectorizer = joblib.load(VECTORIZER_PATH)
classifier = joblib.load(CLASSIFIER_PATH)

DB_PATH = "audit_logs.db"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS scan_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            review_text TEXT NOT NULL,
            prediction TEXT NOT NULL,
            confidence REAL NOT NULL,
            triggers TEXT,
            scanned_at TEXT NOT NULL
        )
    """)
    conn.commit()
    conn.close()

init_db()

def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = re.sub(r'<.*?>', ' ', text)
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    words = [
        lemmatizer.lemmatize(word)
        for word in text.split()
        if word not in stop_words and len(word) > 2
    ]
    return " ".join(words)

def extract_triggers(cleaned_text, vec_row, top_n=4):
    """Find top weighted words pushing the prediction toward Fake (1) or Genuine (0)."""
    feature_names = vectorizer.get_feature_names_out()
    coefs = classifier.coef_[0]
    nonzero_indices = vec_row.nonzero()[1]
    
    scored_words = []
    for idx in nonzero_indices:
        word = feature_names[idx]
        impact = vec_row[0, idx] * coefs[idx]
        scored_words.append((word, impact))
        
    # Sort by strongest absolute impact
    scored_words.sort(key=lambda x: abs(x[1]), reverse=True)
    return [w[0] for w in scored_words[:top_n]]

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/analyze-single", methods=["POST"])
def analyze_single():
    data = request.get_json()
    review_text = (data.get("review_text") or "").strip()

    if not review_text:
        return jsonify({"error": "Please enter a review before analyzing."}), 400
    if len(review_text.split()) > 1000:
        return jsonify({"error": "Review exceeds the 1,000-word limit."}), 400

    cleaned = clean_text(review_text)
    if not cleaned:
        return jsonify({"error": "Review contains no valid words after cleaning."}), 400

    vec = vectorizer.transform([cleaned])
    pred = classifier.predict(vec)[0]
    probs = classifier.predict_proba(vec)[0]

    label = "Deceptive / Fake" if pred == 1 else "Genuine"
    confidence = round(float(probs[pred]) * 100, 2)
    triggers = extract_triggers(cleaned, vec)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Log to SQLite database
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO scan_logs (review_text, prediction, confidence, triggers, scanned_at) VALUES (?, ?, ?, ?, ?)",
        (review_text[:250], label, confidence, ", ".join(triggers), timestamp)
    )
    conn.commit()
    conn.close()

    return jsonify({
        "prediction": label,
        "is_fake": bool(pred == 1),
        "confidence": confidence,
        "triggers": triggers,
        "scanned_at": timestamp
    })

@app.route("/api/analyze-batch", methods=["POST"])
def analyze_batch():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded."}), 400

    file = request.files["file"]
    if file.filename == "" or not file.filename.endswith(".csv"):
        return jsonify({"error": "Please upload a valid .csv file."}), 400

    try:
        df = pd.read_csv(file)
    except Exception as e:
        return jsonify({"error": f"Failed to read CSV: {str(e)}"}), 400

    # Accept 'review', 'text', or 'text_' column names
    text_col = next((col for col in ["review", "text", "text_", "Review", "Text"] if col in df.columns), None)
    if not text_col:
        return jsonify({"error": "CSV must contain a column named 'review' or 'text'."}), 400

    df = df.dropna(subset=[text_col]).head(200)  # Limit batch to 200 rows for speed
    cleaned_series = df[text_col].astype(str).apply(clean_text)
    vecs = vectorizer.transform(cleaned_series)
    preds = classifier.predict(vecs)
    probs = classifier.predict_proba(vecs)

    results = []
    fake_count = 0
    for idx, (raw_text, pred, prob) in enumerate(zip(df[text_col], preds, probs)):
        is_fake = bool(pred == 1)
        if is_fake:
            fake_count += 1
        results.append({
            "row": idx + 1,
            "review": str(raw_text)[:120] + ("..." if len(str(raw_text)) > 120 else ""),
            "prediction": "Deceptive / Fake" if is_fake else "Genuine",
            "is_fake": is_fake,
            "confidence": round(float(prob[pred]) * 100, 2)
        })

    total = len(results)
    genuine_count = total - fake_count

    return jsonify({
        "total": total,
        "fake_count": fake_count,
        "genuine_count": genuine_count,
        "fake_percentage": round((fake_count / total) * 100, 1) if total else 0,
        "results": results
    })

@app.route("/api/logs", methods=["GET"])
def get_logs():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM scan_logs ORDER BY id DESC LIMIT 20")
    rows = [dict(row) for row in cursor.fetchall()]
    conn.close()
    return jsonify(rows)

if __name__ == "__main__":
    app.run(debug=True, port=5000)