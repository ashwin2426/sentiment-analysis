# Sentiment Analysis Dashboard

An interactive dashboard that classifies customer feedback (reviews, tweets,
survey responses) as **Positive**, **Negative**, or **Neutral**, with
confidence scores, visualizations, batch analysis, and CSV/Excel export.
Access is protected by a login screen (email/password sign-up or Google
sign-in), and a built-in AI Assistant answers questions about the dashboard
and suggests concrete fixes for negative feedback.

## Project structure

```
sentiment_dashboard/
├── .vscode/
│   ├── launch.json      # F5 run config (streamlit run app.py)
│   ├── settings.json    # points VS Code to .venv interpreter
│   └── extensions.json  # recommends the Python extension
├── .streamlit/
│   └── secrets.toml.example  # template for Google sign-in credentials
├── app.py               # Streamlit dashboard (run this)
├── auth.py               # FR9: local signup/login (SQLite, salted+hashed passwords)
├── assistant.py           # FR10: AI Q&A + negative-review solution suggestions
├── preprocessing.py     # FR2: text cleaning module
├── train_model.py       # Trains TF-IDF + Logistic Regression / Naive Bayes
├── make_dataset.py      # Generates sample_reviews.csv (swap for real data)
├── sample_reviews.csv   # 675-row labeled sample dataset
├── sentiment_model.joblib  # Pre-trained model (auto-created if missing)
├── users.db              # Local user accounts (auto-created on first signup)
├── requirements.txt
├── .gitignore
└── README.md
```

## How to run in VS Code

1. **Open the folder** — `File > Open Folder...` → select `sentiment_dashboard/`.
   VS Code will suggest installing the **Python** extension if you don't
   have it (accept the prompt, or install `ms-python.python` manually).

2. **Create a virtual environment** (Terminal → New Terminal, inside the
   project folder):
   ```bash
   python -m venv .venv
   ```
   Then select it as the interpreter: `Ctrl+Shift+P` (or `Cmd+Shift+P` on
   Mac) → **Python: Select Interpreter** → choose `.venv`.

3. **Activate the venv and install dependencies:**
   - Windows: `.venv\Scripts\activate`
   - macOS/Linux: `source .venv/bin/activate`
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the app** — either:
   - Terminal: `streamlit run app.py`, or
   - Press `F5` (a `Streamlit: app.py` launch config is already set up in
     `.vscode/launch.json`).

   This opens `http://localhost:8501` in your browser. The model is already
   trained and bundled (`sentiment_model.joblib`); if that file is missing,
   the app trains it automatically on first launch (a few seconds).

5. **Log in:** the app opens on a login screen.
   - **Email/password** — go to the "Sign up" tab, enter your full name, email,
     and password, then log in from the "Log in" tab. Accounts are stored
     locally in `users.db`.
   - **Google** — click "Continue with Google" (needs one-time setup, see
     below). Until it's configured, the button stays disabled and email/
     password login works as normal.

6. **Use it:**
   - **Single text** — type/paste one review, get sentiment + confidence bar
     chart, and (if Negative) an AI-suggested resolution.
   - **Batch upload** — upload a CSV/Excel with a `review` column; get sentiment
     for every row, plus pie chart, bar chart, word cloud, filters, export, and
     a grouped list of suggested resolutions for all negative reviews found.
   - **Use sample dataset** — instantly see the dashboard in action without
     uploading anything.
   - **🤖 AI Assistant** — ask questions about the dashboard (accuracy, how to
     export, retraining, etc.) or paste any negative review to get its likely
     issue category and a concrete recommended fix.

## Google Sign-In setup

Google sign-in uses Streamlit's built-in OpenID Connect support (`st.login`),
which needs your own OAuth credentials from Google Cloud — this can't be
pre-configured for you since it's tied to your app's URL.

1. Go to the [Google Auth Platform](https://console.cloud.google.com/auth/overview)
   and create/select a project.
2. Under **Branding**, fill in your app's consent-screen info and save.
3. Under **Audience**, add your own Google email as a test user (required
   while the app is in "Testing" status).
4. Under **Clients**, create a client → type **Web application** → under
   **Authorized redirect URIs** add:
   `http://localhost:8501/oauth2callback` (adjust the port if different).
5. Copy the generated **Client ID** and **Client secret**.
6. Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and
   fill in `client_id`, `client_secret`, and a random `cookie_secret`
   (`.streamlit/secrets.toml` is git-ignored — never commit real secrets).
7. Restart the app. The "Continue with Google" button will now work.

When you deploy the app elsewhere, add that URL's `oauth2callback` address as
an additional authorized redirect URI, and update `redirect_uri` in your
deployed app's secrets accordingly.

## Using your own real dataset

Replace `sample_reviews.csv` with your real data (Kaggle Amazon/IMDB reviews,
Twitter export, survey responses, etc.). It must have two columns:

| review | sentiment |
|---|---|
| "Excellent product and fast delivery" | Positive |
| "Poor customer support" | Negative |
| "Average experience" | Neutral |

Then re-train:
```bash
python train_model.py
```
This overwrites `sentiment_model.joblib` with a model trained on your data.
Delete the `.joblib` file any time to force a retrain.

## How each part maps to typical project requirements

| Requirement | Where it's implemented |
|---|---|
| FR1 Data Input | `app.py` — file uploader (CSV/Excel) + text box |
| FR2 Preprocessing | `preprocessing.py` — lowercase, punctuation removal, stopword removal, tokenization |
| FR3 Sentiment Classification | `train_model.py` — TF-IDF + Logistic Regression (best of LR vs Naive Bayes, picked automatically) |
| FR4 Confidence Score | `app.py: predict()` — `predict_proba` per class |
| FR5 Dashboard Visualization | `app.py` — Plotly pie/bar charts, word cloud |
| FR6 Batch Analysis | `app.py` — batch upload mode processes the whole file |
| FR7 Export Results | `app.py` — CSV and Excel download buttons |
| FR8 Search & Filter | `app.py` — sentiment multiselect + text search |
| FR9 User Login/Signup | `auth.py` — local SQLite accounts (salted+hashed) + Google OAuth via `st.login`/`st.user` |
| FR10 AI Suggestion Bot | `assistant.py` — FAQ Q&A + negative-review issue diagnosis and recommended resolution |
| Evaluation Metrics | `train_model.py` — accuracy, precision, recall, F1, confusion matrix (shown in the "Model evaluation metrics" expander) |

## Notes / what to customize for submission

- The bundled dataset (`sample_reviews.csv`) is **synthetic**, generated by
  `make_dataset.py`, purely so the dashboard works out of the box. For a real
  submission, swap in an actual dataset (see above) — your report/documentation
  should describe the real data source.
- Preprocessing uses scikit-learn's built-in stopword list instead of
  NLTK/spaCy so it runs offline with no corpus downloads. If your project
  spec requires NLTK/spaCy explicitly, swap `preprocessing.py`'s stopword
  list for `nltk.corpus.stopwords` — the rest of the pipeline is unaffected.
- Deep learning models (LSTM/BERT) and multilingual/sarcasm handling are
  listed as future enhancements in the original spec and aren't included
  here — this is the classical ML pipeline (TF-IDF + Logistic Regression),
  which is faster to train, easier to explain in a viva, and typically hits
  85–95% accuracy on real review datasets.
