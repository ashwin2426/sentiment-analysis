"""
Sentiment Analysis Dashboard
FR1 Data Input | FR2 Preprocessing | FR3 Classification | FR4 Confidence
FR5 Visualization | FR6 Batch Analysis | FR7 Export | FR8 Search/Filter
Run with:  streamlit run app.py
"""
import io
import os
from datetime import datetime

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError
from wordcloud import WordCloud
import matplotlib.pyplot as plt

from preprocessing import clean_text
from train_model import train
import auth
import assistant

MODEL_PATH = "sentiment_model.joblib"
SAMPLE_CSV = "sample_reviews.csv"

st.set_page_config(page_title="Sentiment Analysis Dashboard", layout="wide")


# ============================== FR9: AUTHENTICATION ==============================
def _local_login_ui():
    tab_login, tab_signup = st.tabs(["Log in", "Sign up"])

    with tab_login:
        with st.form("login_form"):
            email = st.text_input("Email")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Log in", type="primary", use_container_width=True)
        if submitted:
            ok, full_name, msg = auth.login(email, password)
            if ok:
                st.session_state.authenticated = True
                st.session_state.user_name = full_name
                st.session_state.user_email = email.strip().lower()
                st.session_state.auth_method = "local"
                st.rerun()
            else:
                st.error(msg)

    with tab_signup:
        with st.form("signup_form"):
            full_name = st.text_input("Full name")
            email = st.text_input("Email", key="signup_email")
            password = st.text_input("Password", type="password", key="signup_password")
            confirm = st.text_input("Confirm password", type="password")
            submitted = st.form_submit_button("Create account", type="primary", use_container_width=True)
        if submitted:
            if password != confirm:
                st.error("Passwords do not match.")
            else:
                ok, msg = auth.signup(full_name, email, password)
                (st.success if ok else st.error)(msg)


def _google_login_ui():
    try:
        google_configured = "auth" in st.secrets
    except StreamlitSecretNotFoundError:
        google_configured = False

    if google_configured:
        st.button("🔵 Continue with Google", on_click=st.login, use_container_width=True)
    else:
        st.button("🔵 Continue with Google", disabled=True, use_container_width=True)
        st.caption(
            "Not configured yet — add your Google OAuth credentials to "
            "`.streamlit/secrets.toml` (see README's *Google Sign-In setup*)."
        )


def login_screen():
    st.title("📊 Sentiment Analysis Dashboard")
    st.caption("Please log in or create an account to continue.")
    col_left, col_right = st.columns(2, gap="large")
    with col_left:
        st.subheader("Sign in with email")
        _local_login_ui()
    with col_right:
        st.subheader("Or use Google")
        _google_login_ui()


if "authenticated" not in st.session_state:
    st.session_state.authenticated = False

try:
    if st.user.is_logged_in and not st.session_state.authenticated:
        st.session_state.authenticated = True
        st.session_state.user_name = st.user.name
        st.session_state.user_email = getattr(st.user, "email", "")
        st.session_state.auth_method = "google"
except Exception:
    pass  # Google auth isn't configured — local login still works fine.

if not st.session_state.authenticated:
    login_screen()
    st.stop()


def do_logout():
    if st.session_state.get("auth_method") == "google":
        st.logout()
    st.session_state.authenticated = False
    for key in ("user_name", "user_email", "auth_method"):
        st.session_state.pop(key, None)


# ---------- FR3 / Section 9-12: Model loading (train once, cache) ----------
@st.cache_resource(show_spinner="Training sentiment model...")
def load_model():
    if not os.path.exists(MODEL_PATH):
        train(SAMPLE_CSV, MODEL_PATH)
    return joblib.load(MODEL_PATH)


bundle = load_model()
vectorizer, model, labels, metrics = (
    bundle["vectorizer"], bundle["model"], bundle["labels"], bundle["metrics"]
)


def predict(texts):
    """Returns list of (label, confidence_dict) for a list of raw strings."""
    cleaned = [clean_text(t) for t in texts]
    vec = vectorizer.transform(cleaned)
    preds = model.predict(vec)
    probs = model.predict_proba(vec)
    class_order = list(model.classes_)
    results = []
    for p, prob_row in zip(preds, probs):
        conf = {cls: round(float(prob) * 100, 2) for cls, prob in zip(class_order, prob_row)}
        results.append((p, conf))
    return results


# ============================== SIDEBAR ==============================
st.sidebar.title("📊 Sentiment Dashboard")
st.sidebar.caption("AI-powered customer feedback analysis")
st.sidebar.success(f"👋 Logged in as **{st.session_state.get('user_name', 'User')}**")
st.sidebar.button("Log out", on_click=do_logout, use_container_width=True)
st.sidebar.markdown("---")

mode = st.sidebar.radio(
    "Choose input mode (FR1)",
    ["Single text", "Batch upload (CSV/Excel)", "Use sample dataset", "🤖 AI Assistant"],
)

st.sidebar.markdown("---")
st.sidebar.subheader("Model info")
st.sidebar.write(f"**Chosen model:** {metrics['chosen_model']}")
best = metrics["all_models"][metrics["chosen_model"]]
st.sidebar.write(f"Accuracy: **{best['accuracy']*100:.1f}%**  |  F1: **{best['f1_score']*100:.1f}%**")

st.title("Sentiment Analysis Dashboard")
st.caption("Classifies customer feedback as Positive, Negative, or Neutral")

results_df = None

# ============================== INPUT MODES ==============================
if mode == "Single text":
    text = st.text_area("Enter a review / feedback / tweet", height=120,
                         placeholder="e.g. The application crashes frequently and support is poor.")
    if st.button("Analyze sentiment", type="primary") and text.strip():
        label, conf = predict([text])[0]
        c1, c2 = st.columns([1, 2])
        with c1:
            st.metric("Predicted Sentiment", label)
            st.metric("Confidence Score", f"{conf[label]}%")
        with c2:
            conf_df = pd.DataFrame({"Sentiment": list(conf.keys()), "Confidence (%)": list(conf.values())})
            fig = px.bar(conf_df, x="Sentiment", y="Confidence (%)", color="Sentiment",
                         color_discrete_map={"Positive": "#2ecc71", "Negative": "#e74c3c", "Neutral": "#95a5a6"})
            st.plotly_chart(fig, use_container_width=True)

        if label == "Negative":
            rec = assistant.suggest_solution(text)
            st.markdown("---")
            st.subheader("💡 AI-suggested resolution")
            st.info(f"**Likely issue:** {rec['issue']}\n\n**Recommended action:** {rec['solution']}")

elif mode == "Batch upload (CSV/Excel)":
    uploaded = st.file_uploader("Upload CSV or Excel with a 'review' column (FR1, FR6)",
                                 type=["csv", "xlsx"])
    if uploaded:
        df_in = pd.read_csv(uploaded) if uploaded.name.endswith(".csv") else pd.read_excel(uploaded)
        review_col = None
        for c in df_in.columns:
            if c.lower() in ("review", "text", "feedback", "comment"):
                review_col = c
                break
        if review_col is None:
            review_col = df_in.columns[0]
            st.warning(f"No 'review' column found — using '{review_col}' instead.")

        with st.spinner(f"Analyzing {len(df_in)} reviews..."):
            preds = predict(df_in[review_col].astype(str).tolist())
        df_in["sentiment"] = [p[0] for p in preds]
        df_in["confidence_%"] = [p[1][p[0]] for p in preds]
        results_df = df_in
        st.success(f"{len(df_in)} reviews analyzed successfully.")

elif mode == "Use sample dataset":
    df_in = pd.read_csv(SAMPLE_CSV).sample(n=200, random_state=1).reset_index(drop=True)
    with st.spinner("Analyzing sample dataset..."):
        preds = predict(df_in["review"].tolist())
    df_in["predicted_sentiment"] = [p[0] for p in preds]
    df_in["confidence_%"] = [p[1][p[0]] for p in preds]
    results_df = df_in
    st.info("Showing predictions on 200 rows from the bundled sample dataset.")

elif mode == "🤖 AI Assistant":
    st.subheader("🤖 AI Assistant")
    st.caption(
        "Ask a question about the dashboard, or paste a negative review to get "
        "a diagnosed issue category and a concrete suggested resolution."
    )

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    tab_ask, tab_solve = st.tabs(["💬 Ask a question", "🛠️ Fix a negative review"])

    with tab_ask:
        with st.form("assistant_form", clear_on_submit=True):
            user_question = st.text_input(
                "Ask anything about this dashboard",
                placeholder="e.g. How accurate is the model?",
            )
            asked = st.form_submit_button("Ask", type="primary")
        if asked and user_question.strip():
            reply = assistant.answer_question(user_question)
            st.session_state.chat_history.append((user_question, reply))

        for q, a in reversed(st.session_state.chat_history):
            with st.chat_message("user"):
                st.write(q)
            with st.chat_message("assistant"):
                st.write(a)

    with tab_solve:
        review_text = st.text_area(
            "Paste a negative review / complaint",
            height=120,
            placeholder="e.g. The delivery was 5 days late and the package arrived damaged.",
        )
        if st.button("Suggest a solution", type="primary") and review_text.strip():
            pred_label, _ = predict([review_text])[0]
            rec = assistant.suggest_solution(review_text)
            st.write(f"**Predicted sentiment:** {pred_label}")
            st.success(f"**Likely issue:** {rec['issue']}")
            st.info(f"**Recommended action:** {rec['solution']}")

# ============================== DASHBOARD (FR5, FR8) ==============================
if results_df is not None:
    st.markdown("---")
    sentiment_col = "sentiment" if "sentiment" in results_df.columns and "predicted_sentiment" not in results_df.columns else "predicted_sentiment"

    # FR8: Search and filter
    f1, f2 = st.columns([1, 3])
    with f1:
        filter_sent = st.multiselect("Filter by sentiment", options=sorted(results_df[sentiment_col].unique()),
                                      default=list(results_df[sentiment_col].unique()))
    with f2:
        search_term = st.text_input("Search within reviews")

    filtered = results_df[results_df[sentiment_col].isin(filter_sent)]
    if search_term:
        text_col = "review" if "review" in filtered.columns else filtered.columns[0]
        filtered = filtered[filtered[text_col].astype(str).str.contains(search_term, case=False, na=False)]

    st.subheader(f"Results ({len(filtered)} reviews)")

    col1, col2, col3 = st.columns(3)
    counts = filtered[sentiment_col].value_counts()
    with col1:
        fig_pie = px.pie(names=counts.index, values=counts.values, title="Sentiment Distribution",
                          color=counts.index,
                          color_discrete_map={"Positive": "#2ecc71", "Negative": "#e74c3c", "Neutral": "#95a5a6"})
        st.plotly_chart(fig_pie, use_container_width=True)
    with col2:
        fig_bar = px.bar(x=counts.index, y=counts.values, title="Sentiment Counts",
                          labels={"x": "Sentiment", "y": "Count"}, color=counts.index,
                          color_discrete_map={"Positive": "#2ecc71", "Negative": "#e74c3c", "Neutral": "#95a5a6"})
        st.plotly_chart(fig_bar, use_container_width=True)
    with col3:
        text_col = "review" if "review" in filtered.columns else filtered.columns[0]
        all_text = " ".join(filtered[text_col].astype(str).apply(clean_text))
        if all_text.strip():
            wc = WordCloud(width=500, height=350, background_color="white").generate(all_text)
            fig_wc, ax = plt.subplots()
            ax.imshow(wc, interpolation="bilinear")
            ax.axis("off")
            st.pyplot(fig_wc)
        else:
            st.info("Not enough text for a word cloud.")

    st.dataframe(filtered, use_container_width=True)

    # FR10: AI-suggested resolutions for negative reviews in this result set
    negative_rows = filtered[filtered[sentiment_col] == "Negative"]
    if len(negative_rows) > 0:
        text_col = "review" if "review" in negative_rows.columns else negative_rows.columns[0]
        with st.expander(f"💡 AI-suggested resolutions ({len(negative_rows)} negative reviews)"):
            seen_issues = {}
            for review_text in negative_rows[text_col].astype(str):
                rec = assistant.suggest_solution(review_text)
                seen_issues.setdefault(rec["issue"], rec["solution"])
            for issue, solution in seen_issues.items():
                st.markdown(f"**{issue}**")
                st.write(solution)
                st.markdown("")

    # FR7: Export results
    st.subheader("Export results")
    e1, e2 = st.columns(2)
    with e1:
        csv_bytes = filtered.to_csv(index=False).encode("utf-8")
        st.download_button("⬇️ Download CSV", csv_bytes,
                            file_name=f"sentiment_results_{datetime.now():%Y%m%d_%H%M}.csv",
                            mime="text/csv")
    with e2:
        excel_buf = io.BytesIO()
        filtered.to_excel(excel_buf, index=False, engine="openpyxl")
        st.download_button("⬇️ Download Excel", excel_buf.getvalue(),
                            file_name=f"sentiment_results_{datetime.now():%Y%m%d_%H%M}.xlsx",
                            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

# ============================== MODEL EVALUATION (Section 12) ==============================
with st.expander("📈 Model evaluation metrics"):
    st.write(f"Trained on **{metrics['n_train']}** reviews, tested on **{metrics['n_test']}** reviews.")
    metrics_df = pd.DataFrame(metrics["all_models"]).T * 100
    st.dataframe(metrics_df.round(2))

    cm_df = pd.DataFrame(metrics["confusion_matrix"], index=metrics["labels"], columns=metrics["labels"])
    st.write("Confusion Matrix")
    st.dataframe(cm_df)
