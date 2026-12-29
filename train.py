import pandas as pd
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# ==========================
# Load Dataset
# ==========================

df = pd.read_excel("Dataset/books_dataset_corrected.xlsx")

# ==========================
# Fill Missing Values
# ==========================

columns = ["Title", "Author", "Subject", "Level", "Description"]

for col in columns:
    df[col] = df[col].fillna("").astype(str)

# ==========================
# Create Feature Column
# ==========================

df["Features"] = (
    df["Title"] + " " +
    df["Author"] + " " +
    df["Subject"] + " " +
    df["Description"]
)

# ==========================
# Input and Target
# ==========================

X = df["Features"]
y = df["Level"]

# ==========================
# Convert Text to Numbers
# ==========================

vectorizer = TfidfVectorizer(
    stop_words="english",
    lowercase=True,
    max_features=10000
)

X_vector = vectorizer.fit_transform(X)

# ==========================
# Encode Target Labels
# ==========================

label_encoder = LabelEncoder()

y_encoded = label_encoder.fit_transform(y)

# ==========================
# Split Dataset
# ==========================

X_train, X_test, y_train, y_test = train_test_split(
    X_vector,
    y_encoded,
    test_size=0.2,
    random_state=42
)

# ==========================
# Train Model
# ==========================

model = MultinomialNB()

model.fit(X_train, y_train)

# ==========================
# Test Accuracy
# ==========================

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("=" * 40)
print("Model Trained Successfully")
print("Accuracy :", round(accuracy * 100, 2), "%")
print("=" * 40)

# ==========================
# Save Files
# ==========================

joblib.dump(model, "model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")
joblib.dump(label_encoder, "label_encoder.pkl")
joblib.dump(df, "books.pkl")

print("Files Saved Successfully")
print("model.pkl")
print("vectorizer.pkl")
print("label_encoder.pkl")
print("books.pkl")