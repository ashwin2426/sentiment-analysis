"""
Section 9-12: ML Workflow - Feature Extraction, Train/Test Split,
Model Training, Evaluation. Trains a TF-IDF + Logistic Regression
sentiment classifier and saves it (model + vectorizer + metrics) to
sentiment_model.joblib for the dashboard to load.
"""
import json
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report,
)

from preprocessing import clean_text


def train(csv_path="sample_reviews.csv", model_path="sentiment_model.joblib"):
    df = pd.read_csv(csv_path).dropna(subset=["review", "sentiment"])
    df["clean_review"] = df["review"].apply(clean_text)

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_review"], df["sentiment"],
        test_size=0.2, random_state=42, stratify=df["sentiment"],
    )

    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    candidates = {
        "LogisticRegression": LogisticRegression(max_iter=1000),
        "MultinomialNB": MultinomialNB(),
    }

    best_name, best_model, best_f1 = None, None, -1
    results = {}
    for name, clf in candidates.items():
        clf.fit(X_train_vec, y_train)
        preds = clf.predict(X_test_vec)
        f1 = f1_score(y_test, preds, average="macro")
        results[name] = {
            "accuracy": accuracy_score(y_test, preds),
            "precision": precision_score(y_test, preds, average="macro"),
            "recall": recall_score(y_test, preds, average="macro"),
            "f1_score": f1,
        }
        if f1 > best_f1:
            best_name, best_model, best_f1 = name, clf, f1

    preds = best_model.predict(X_test_vec)
    labels = sorted(df["sentiment"].unique())
    cm = confusion_matrix(y_test, preds, labels=labels).tolist()
    report = classification_report(y_test, preds, output_dict=True)

    metrics = {
        "chosen_model": best_name,
        "all_models": results,
        "confusion_matrix": cm,
        "labels": labels,
        "classification_report": report,
        "n_train": len(X_train),
        "n_test": len(X_test),
    }

    joblib.dump(
        {"vectorizer": vectorizer, "model": best_model, "labels": labels,
         "metrics": metrics},
        model_path,
    )

    print(f"Best model: {best_name}")
    print(json.dumps({k: v for k, v in results.items()}, indent=2))
    print(f"Saved -> {model_path}")
    return metrics


if __name__ == "__main__":
    train()
