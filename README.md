# AI Book Recommendation System

A Flask web app that recommends technical books from a dataset of 90 titles.

## Features
- Smart search: ranks books by TF-IDF cosine similarity to your description
- Naive Bayes model that predicts the reader level of a search
- Filter by subject, level and language
- Similar books, random pick, like/dislike feedback
- Sign up, log in and an admin dashboard

## Tools used
Python, Flask, pandas, scikit-learn, HTML, CSS

## How to run
    pip install -r requirements.txt
    python train.py
    python main.py

Open http://127.0.0.1:5000. To use /admin, set the ADMIN_PASSWORD environment variable first and log in as `admin`.
