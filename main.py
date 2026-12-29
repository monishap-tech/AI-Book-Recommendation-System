from flask import Flask, render_template, request, redirect, session
import pandas as pd

app = Flask(__name__)
app.secret_key = "book_secret_key"

# Load Dataset
df = pd.read_excel("Dataset/books_dataset_corrected.xlsx")

# Temporary users
users = {}

# ---------------- HOME ----------------

@app.route("/")
def home():
    return redirect("/login")

# ---------------- SIGNUP ----------------

@app.route("/signup", methods=["GET", "POST"])
def signup():

    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]

        users[username] = password

        return redirect("/login")

    return render_template("signup.html")

# ---------------- LOGIN ----------------

@app.route("/login", methods=["GET", "POST"])
def login():

    if request.method == "POST":

        username = request.form["username"]
        password = request.form["password"]

        if username in users and users[username] == password:

            session["user"] = username

            return redirect("/search")

        return "Invalid Username or Password"

    return render_template("login.html")

# ---------------- SEARCH ----------------

@app.route("/search")
def search():

    if "user" not in session:
        return redirect("/login")

    subjects = sorted(df["Subject"].dropna().unique())
    levels = sorted(df["Level"].dropna().unique())
    languages = sorted(df["Language"].dropna().unique())

    return render_template(
        "predict.html",
        subjects=subjects,
        levels=levels,
        languages=languages
    )

# ---------------- PREDICT ----------------

@app.route("/predict", methods=["POST"])
def predict():

    if "user" not in session:
        return redirect("/login")

    subject = request.form.get("subject")
    level = request.form.get("level")
    language = request.form.get("language")

    result = df[
        (df["Subject"] == subject) &
        (df["Level"] == level)
    ]

    if language:
        result = result[result["Language"] == language]

    books = result.to_dict(orient="records")

    return render_template(
        "prediction.html",
        books=books
    )

# ---------------- LOGOUT ----------------

@app.route("/logout")
def logout():

    session.clear()
    return redirect("/login")

# ---------------- RUN ----------------

if __name__ == "__main__":
    app.run(debug=False)