"""
ticket_classifier.py
---------------------
ONE SINGLE FILE that does everything:
  1. Creates a sample dataset (data/tickets.csv)
  2. Cleans the text
  3. Trains a category classifier (Billing/Technical/Account/Product/Shipping)
  4. Trains a priority classifier (High/Medium/Low)
  5. Shows accuracy results
  6. Saves the trained models
  7. Lets you type your own ticket text and get a prediction

HOW TO RUN (no virtual environment needed):
    1. Open this folder in VS Code
    2. Open a terminal (Terminal -> New Terminal)
    3. Run:  pip install -r requirements.txt
    4. Run:  python ticket_classifier.py

That's it. No venv, no spaCy, no extra setup.
"""

import os
import re
import sys
import random
import csv

# ---------------------------------------------------------------------------
# STEP 0: Check required packages are installed, with a friendly message
# ---------------------------------------------------------------------------
try:
    import pandas as pd
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import classification_report, accuracy_score
    import joblib
except ImportError as e:
    print("❌ A required package is missing:", e)
    print("👉 Please run this command first, then try again:")
    print("   pip install -r requirements.txt")
    sys.exit(1)


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "tickets.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")


# ---------------------------------------------------------------------------
# STEP 1: Create a sample dataset (only if it doesn't already exist)
# ---------------------------------------------------------------------------
TICKET_TEMPLATES = {
    "Billing": [
        "I was charged twice for my subscription this month",
        "My invoice shows the wrong amount, please fix it",
        "I want a refund for the order I cancelled",
        "Why is my credit card being charged extra fees",
        "I need a copy of my last 3 invoices",
        "The discount code did not apply to my payment",
        "I was billed after I already cancelled my plan",
        "Please explain the charges on my latest bill",
        "I think there is a billing error on my account",
        "My payment failed but money was still deducted",
    ],
    "Technical": [
        "The app keeps crashing every time I open it",
        "I cannot log into my account, it shows an error",
        "The website is not loading on my browser",
        "I am getting a 500 server error on checkout",
        "My data did not sync across devices",
        "The software update broke a feature I use daily",
        "I cannot upload files, it just freezes",
        "The mobile app is stuck on the loading screen",
        "There is a bug in the search function",
        "My password reset link is not working",
    ],
    "Account": [
        "I forgot my username and need help recovering it",
        "Please delete my account and all my data",
        "I want to change the email linked to my account",
        "My account got suspended without any reason",
        "I need to merge two accounts into one",
        "How do I update my profile information",
        "I cannot verify my email address",
        "Someone else may have access to my account",
        "I want to downgrade my subscription plan",
        "Please reactivate my old account",
    ],
    "Product": [
        "Does this product support integration with other tools",
        "I want to request a new feature for the dashboard",
        "The product is missing dark mode option",
        "Can you add export to PDF functionality",
        "I would like more customization options",
        "The mobile app lacks offline mode support",
        "Is there a way to schedule automatic reports",
        "I want to suggest an improvement for the UI",
        "Can the product support multiple languages",
        "Please consider adding keyboard shortcuts",
    ],
    "Shipping": [
        "My order has not arrived yet and it is two weeks late",
        "The package I received was damaged during shipping",
        "I received the wrong item in my order",
        "Can you track where my shipment currently is",
        "I need to change my delivery address urgently",
        "The tracking number shows no updates for days",
        "My order was marked delivered but I never got it",
        "I want to expedite shipping for my recent order",
        "The box arrived empty, items are missing",
        "Delivery was delayed without any notification",
    ],
}

URGENT_PHRASES = [
    "this is urgent", "ASAP", "immediately", "right now",
    "critical issue", "losing money because of this",
    "completely broken", "cannot access at all", "emergency",
]
MEDIUM_PHRASES = [
    "soon", "within a few days", "fairly important",
    "would appreciate a quick response", "affecting my work",
]
LOW_PHRASES = [
    "whenever you get a chance", "no rush", "just curious",
    "not urgent", "minor issue",
]


def create_dataset_if_missing():
    if os.path.exists(DATA_PATH):
        print(f"✅ Dataset already exists at {DATA_PATH} (skipping creation)")
        return

    print("📥 No dataset found. Creating a sample dataset...")
    random.seed(42)
    os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)

    rows = []
    categories = list(TICKET_TEMPLATES.keys())
    for _ in range(1200):
        category = random.choice(categories)
        base = random.choice(TICKET_TEMPLATES[category])

        roll = random.random()
        if roll < 0.30:
            priority = "High"
            phrase = random.choice(URGENT_PHRASES)
        elif roll < 0.70:
            priority = "Medium"
            phrase = random.choice(MEDIUM_PHRASES)
        else:
            priority = "Low"
            phrase = random.choice(LOW_PHRASES)

        text = f"{base}. {phrase}."
        rows.append([text, category, priority])

    try:
        with open(DATA_PATH, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["ticket_text", "category", "priority"])
            writer.writerows(rows)
        print(f"✅ Created dataset with {len(rows)} sample tickets")
    except OSError as e:
        print(f"❌ Could not write data file: {e}")
        sys.exit(1)


# ---------------------------------------------------------------------------
# STEP 2: Simple text cleaning (no spaCy needed — pure Python)
# ---------------------------------------------------------------------------
STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "i", "to", "of",
    "and", "in", "on", "for", "this", "that", "it", "my", "me",
    "be", "with", "at", "by", "as", "or", "but", "not", "am",
}


def clean_text(text):
    """Lowercase, remove punctuation/numbers, remove common stopwords."""
    if not isinstance(text, str) or text.strip() == "":
        return ""
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = [t for t in text.split() if t not in STOPWORDS and len(t) > 1]
    return " ".join(tokens)


# ---------------------------------------------------------------------------
# STEP 3: Load data, clean it
# ---------------------------------------------------------------------------
def load_and_clean_data():
    try:
        df = pd.read_csv(DATA_PATH)
    except Exception as e:
        print(f"❌ Could not read CSV file: {e}")
        sys.exit(1)

    required_cols = {"ticket_text", "category", "priority"}
    if not required_cols.issubset(df.columns):
        print(f"❌ CSV must contain columns: {required_cols}")
        sys.exit(1)

    df = df.dropna(subset=["ticket_text", "category", "priority"])
    df["clean_text"] = df["ticket_text"].apply(clean_text)
    df = df[df["clean_text"].str.strip() != ""]

    if len(df) < 20:
        print("❌ Not enough usable data to train on (need at least 20 rows).")
        sys.exit(1)

    return df


# ---------------------------------------------------------------------------
# STEP 4: Train one classifier (used for both category + priority)
# ---------------------------------------------------------------------------
def train_one_classifier(X, y, label_name):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    vectorizer = TfidfVectorizer(max_features=3000, ngram_range=(1, 2))
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_vec, y_train)

    preds = model.predict(X_test_vec)
    acc = accuracy_score(y_test, preds)

    print(f"\n📊 {label_name} Classifier Performance")
    print(f"Accuracy: {acc:.3f}")
    print(classification_report(y_test, preds, zero_division=0))

    return model, vectorizer


# ---------------------------------------------------------------------------
# STEP 5: Save models so we don't have to retrain every time
# ---------------------------------------------------------------------------
def save_models(category_model, category_vec, priority_model, priority_vec):
    os.makedirs(MODEL_DIR, exist_ok=True)
    try:
        joblib.dump(category_model, os.path.join(MODEL_DIR, "category_model.pkl"))
        joblib.dump(category_vec, os.path.join(MODEL_DIR, "category_vectorizer.pkl"))
        joblib.dump(priority_model, os.path.join(MODEL_DIR, "priority_model.pkl"))
        joblib.dump(priority_vec, os.path.join(MODEL_DIR, "priority_vectorizer.pkl"))
        print(f"\n✅ Models saved in: {MODEL_DIR}")
    except Exception as e:
        print(f"⚠️  Could not save models (continuing anyway): {e}")


def load_models():
    paths = {
        "category_model": os.path.join(MODEL_DIR, "category_model.pkl"),
        "category_vectorizer": os.path.join(MODEL_DIR, "category_vectorizer.pkl"),
        "priority_model": os.path.join(MODEL_DIR, "priority_model.pkl"),
        "priority_vectorizer": os.path.join(MODEL_DIR, "priority_vectorizer.pkl"),
    }
    if not all(os.path.exists(p) for p in paths.values()):
        return None
    try:
        return {name: joblib.load(path) for name, path in paths.items()}
    except Exception:
        return None


# ---------------------------------------------------------------------------
# STEP 6: Interactive prediction loop
# ---------------------------------------------------------------------------
def classify_ticket(text, models):
    cleaned = clean_text(text)
    if cleaned.strip() == "":
        cleaned = text.lower()
    try:
        cat_vec = models["category_vectorizer"].transform([cleaned])
        category = models["category_model"].predict(cat_vec)[0]
        pri_vec = models["priority_vectorizer"].transform([cleaned])
        priority = models["priority_model"].predict(pri_vec)[0]
        return category, priority
    except Exception as e:
        print(f"❌ Error during prediction: {e}")
        return None, None


def interactive_loop(models):
    print("\n✅ Ready! Type a support ticket message below.")
    print("   (type 'quit' to stop)\n")
    while True:
        try:
            text = input("Ticket text: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n👋 Exiting.")
            break

        if text.lower() in ("quit", "exit", ""):
            print("👋 Goodbye!")
            break

        category, priority = classify_ticket(text, models)
        if category is not None:
            print(f"   → Category: {category}")
            print(f"   → Priority: {priority}\n")


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
def main():
    print("=" * 60)
    print("  CUSTOMER SUPPORT TICKET CLASSIFIER")
    print("=" * 60)

    # If models already exist, skip straight to predictions
    existing_models = load_models()
    if existing_models is not None:
        print("✅ Found previously trained models — skipping training.")
        print("   (delete the 'models' folder if you want to retrain)")
        interactive_loop(existing_models)
        return

    create_dataset_if_missing()
    df = load_and_clean_data()

    print("\n🧠 Training Category model...")
    category_model, category_vec = train_one_classifier(
        df["clean_text"], df["category"], "Category"
    )

    print("\n🧠 Training Priority model...")
    priority_model, priority_vec = train_one_classifier(
        df["clean_text"], df["priority"], "Priority"
    )

    save_models(category_model, category_vec, priority_model, priority_vec)

    models = {
        "category_model": category_model,
        "category_vectorizer": category_vec,
        "priority_model": priority_model,
        "priority_vectorizer": priority_vec,
    }
    interactive_loop(models)


if __name__ == "__main__":
    main()
