import csv
import os
import secrets

import joblib
from flask import Flask, jsonify, redirect, render_template, request, session
from sklearn.metrics.pairwise import cosine_similarity
from werkzeug.security import check_password_hash, generate_password_hash

os.chdir(os.path.dirname(os.path.abspath(__file__)))

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY") or secrets.token_hex(16)

# Files created by train.py
model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")
label_encoder = joblib.load("label_encoder.pkl")
books_df = joblib.load("books.pkl").reset_index(drop=True)
book_vectors = vectorizer.transform(books_df["Features"])

FEEDBACK_FILE = "feedback.csv"
SEARCH_LOG_FILE = "searches.csv"

# Accounts are kept in memory and reset when the app restarts
users = {}
if os.environ.get("ADMIN_PASSWORD"):
    users["admin"] = generate_password_hash(os.environ["ADMIN_PASSWORD"])


def read_rows(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return [row for row in csv.reader(f) if len(row) == 3]


def add_row(path, row):
    with open(path, "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(row)


def feedback_scores():
    scores = {}
    for _, title, liked in read_rows(FEEDBACK_FILE):
        scores[title] = scores.get(title, 0) + (1 if liked == "1" else -1)
    return scores


def as_book(row, reasons, scores):
    book = row.to_dict()
    if scores.get(book["Title"], 0) > 0:
        reasons = reasons + ["liked by other users"]
    text = ", ".join(reasons)
    book["reason"] = text[:1].upper() + text[1:]
    return book


@app.before_request
def require_login():
    if request.endpoint not in ("login", "signup", "static") and "user" not in session:
        return redirect("/login")


@app.route("/")
def home():
    return redirect("/search")


@app.route("/signup", methods=["GET", "POST"])
def signup():
    error = None
    if request.method == "POST":
        username = request.form["username"].strip()
        if not username or username.lower() == "admin" or username in users:
            error = "That username is not available."
        else:
            users[username] = generate_password_hash(request.form["password"])
            return redirect("/login")
    return render_template("signup.html", error=error)


@app.route("/login", methods=["GET", "POST"])
def login():
    error = None
    if request.method == "POST":
        username = request.form["username"].strip()
        if username in users and check_password_hash(users[username], request.form["password"]):
            session["user"] = username
            return redirect("/search")
        error = "Invalid username or password."
    return render_template("login.html", error=error)


@app.route("/search")
def search():
    return render_template(
        "predict.html",
        subjects=sorted(books_df["Subject"].unique()),
        levels=sorted(books_df["Level"].unique()),
        languages=sorted(books_df["Language"].dropna().unique()),
    )


@app.route("/predict", methods=["POST"])
def predict():
    subject = request.form.get("subject")
    level = request.form.get("level")
    language = request.form.get("language")
    add_row(SEARCH_LOG_FILE, [session["user"], "filter", subject])

    result = books_df[(books_df["Subject"] == subject) & (books_df["Level"] == level)]
    if language:
        result = result[result["Language"] == language]

    scores = feedback_scores()
    result = result.assign(liked=result["Title"].map(scores).fillna(0))
    result = result.sort_values(["liked", "Rating"], ascending=False)
    books = [as_book(row, [f"matches {subject}", f"{level} level"], scores)
             for _, row in result.iterrows()]
    return render_template("prediction.html", books=books)


@app.route("/smart_search", methods=["POST"])
def smart_search():
    query = request.form.get("query", "").strip()
    if not query:
        return redirect("/search")
    add_row(SEARCH_LOG_FILE, [session["user"], "smart_search", query])

    query_vec = vectorizer.transform([query])
    level = label_encoder.inverse_transform(model.predict(query_vec))[0]
    similarity = cosine_similarity(query_vec, book_vectors).flatten()

    scores = feedback_scores()
    books = [
        as_book(books_df.iloc[i],
                [f"{int(similarity[i] * 100)}% text match",
                 f"your search suggests {level} level"], scores)
        for i in similarity.argsort()[::-1][:10]
        if similarity[i] > 0.05
    ]
    return render_template("prediction.html", books=books)


@app.route("/surprise")
def surprise():
    book = as_book(books_df.sample(1).iloc[0], ["random pick for you"], feedback_scores())
    return render_template("prediction.html", books=[book])


@app.route("/similar/<int:book_id>")
def similar(book_id):
    matches = books_df.index[books_df["Book_ID"] == book_id]
    if len(matches) == 0:
        return render_template("prediction.html", books=[])
    idx = matches[0]
    title = books_df.at[idx, "Title"]
    similarity = cosine_similarity(book_vectors[idx], book_vectors).flatten()
    ranked = [i for i in similarity.argsort()[::-1] if i != idx][:5]
    scores = feedback_scores()
    books = [as_book(books_df.iloc[i], [f"similar to '{title}'"], scores) for i in ranked]
    return render_template("prediction.html", books=books)


@app.route("/feedback", methods=["POST"])
def feedback():
    title = request.form.get("title")
    liked = request.form.get("liked")
    if title not in set(books_df["Title"]) or liked not in ("0", "1"):
        return jsonify({"error": "invalid feedback"}), 400
    add_row(FEEDBACK_FILE, [session["user"], title, liked])
    return jsonify({"status": "ok"})


@app.route("/admin")
def admin():
    if session["user"] != "admin":
        return "Only the admin can view this page.", 403
    searches = read_rows(SEARCH_LOG_FILE)
    subjects = {}
    for _, kind, text in searches:
        if kind == "filter":
            subjects[text] = subjects.get(text, 0) + 1
    top = lambda d: sorted(d.items(), key=lambda x: x[1], reverse=True)[:5]
    return render_template(
        "admin.html",
        total_users=len(users),
        total_searches=len(searches),
        total_feedback=len(read_rows(FEEDBACK_FILE)),
        most_liked=top(feedback_scores()),
        top_subjects=top(subjects),
    )


@app.route("/logout")
def logout():
    session.clear()
    return redirect("/login")


if __name__ == "__main__":
    app.run(debug=False)
