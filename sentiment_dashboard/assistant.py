"""
FR10: AI Suggestion / Search Assistant
Answers general questions about the dashboard and, for negative feedback,
diagnoses the likely issue category and suggests a concrete resolution.

Works fully offline (keyword + fuzzy matching, no API key needed). If an
Anthropic API key is added to .streamlit/secrets.toml as
[assistant] anthropic_api_key = "sk-ant-...", free-form questions are
answered by Claude instead for smarter, more natural responses — this is
optional and the app works fine without it.
"""
import difflib

from preprocessing import clean_text

# ---------------------------------------------------------------------
# Knowledge base: negative-feedback category -> recommended resolution
# ---------------------------------------------------------------------
NEGATIVE_PLAYBOOK = [
    {
        "tags": ["delivery", "shipping", "late", "delayed", "arrived damaged",
                 "courier", "shipment", "package", "delivered"],
        "issue": "Delivery / shipping problem",
        "solution": (
            "Apologize for the delay or damage, share live tracking, and offer "
            "expedited reshipment or a full refund. Flag the courier partner "
            "internally and follow up personally once the replacement ships."
        ),
    },
    {
        "tags": ["quality", "broke", "defective", "flimsy", "cheap", "malfunction",
                 "malfunctioned", "stopped working", "damaged", "faulty"],
        "issue": "Product quality issue",
        "solution": (
            "Offer an immediate free replacement or full refund, request photos "
            "to trace the batch, and log it as a quality defect for the vendor "
            "or manufacturing team to investigate."
        ),
    },
    {
        "tags": ["support", "service", "rude", "customer service", "response",
                 "reply", "unhelpful", "ignored", "staff"],
        "issue": "Customer support experience",
        "solution": (
            "Escalate to a senior agent for a direct call, explicitly acknowledge "
            "the poor experience, and offer a discount or credit. Review the "
            "original ticket internally and coach the agent involved."
        ),
    },
    {
        "tags": ["price", "expensive", "costly", "overpriced", "value", "money",
                 "refund", "billing", "charge", "charged"],
        "issue": "Pricing / billing concern",
        "solution": (
            "Clarify the pricing/value proposition, audit for billing errors, "
            "and — if the complaint is valid — offer a partial refund, discount "
            "code, or loyalty credit to retain the customer."
        ),
    },
    {
        "tags": ["bug", "crash", "error", "glitch", "app", "software", "login",
                 "slow", "lag", "freeze", "buggy"],
        "issue": "App / software bug",
        "solution": (
            "Reproduce the issue, share a clear workaround with the user, log it "
            "as a priority ticket for engineering, and notify them once the fix "
            "ships. Consider an account credit for the inconvenience."
        ),
    },
    {
        "tags": ["wait", "long time", "slow service", "queue", "delay", "delayed"],
        "issue": "Wait time / slow service",
        "solution": (
            "Apologize for the wait, review staffing or process bottlenecks at "
            "that time slot, and offer a discount or priority service next time."
        ),
    },
]

DEFAULT_SOLUTION = (
    "Acknowledge the customer's frustration within 24 hours, ask one clarifying "
    "follow-up question to find the root cause, and offer a concrete make-good "
    "— refund, replacement, discount, or escalation — rather than a generic apology."
)


def suggest_solution(review_text: str) -> dict:
    """Given a (typically negative) review, return the closest issue category
    and a concrete recommended resolution."""
    cleaned = clean_text(review_text)
    best_entry, best_score = None, 0
    for entry in NEGATIVE_PLAYBOOK:
        score = sum(1 for tag in entry["tags"] if tag in cleaned)
        if score > best_score:
            best_entry, best_score = entry, score
    if best_entry:
        return {"issue": best_entry["issue"], "solution": best_entry["solution"]}
    return {"issue": "General dissatisfaction", "solution": DEFAULT_SOLUTION}


# ---------------------------------------------------------------------
# FAQ / general Q&A about the dashboard itself
# ---------------------------------------------------------------------
FAQ = [
    ("How does the sentiment model work?",
     "It cleans the text (lowercasing, punctuation and stopword removal), "
     "converts it to TF-IDF features, then classifies it with a Logistic "
     "Regression model — chosen automatically over Naive Bayes based on F1 score."),
    ("How accurate is the model?",
     "Open the 'Model evaluation metrics' expander at the bottom of the "
     "dashboard for live accuracy, precision, recall, F1, and the confusion "
     "matrix on the held-out test set."),
    ("How do I analyze a batch of reviews?",
     "Choose 'Batch upload (CSV/Excel)' in the sidebar and upload a file with "
     "a 'review' (or 'text' / 'feedback' / 'comment') column — every row gets "
     "a sentiment label and confidence score."),
    ("How do I export results?",
     "After running Single text, Batch upload, or Sample dataset, scroll to "
     "the 'Export results' section for CSV and Excel download buttons."),
    ("How do I retrain the model on my own data?",
     "Replace sample_reviews.csv with your own labeled data (columns: review, "
     "sentiment) and run `python train_model.py`, or delete "
     "sentiment_model.joblib to force a retrain on next launch."),
    ("What should I do about negative reviews?",
     "Open the 'AI Assistant' mode in the sidebar, paste the review, and it "
     "will diagnose the likely issue category — delivery, quality, support, "
     "pricing, bug, etc. — and suggest a concrete resolution."),
    ("How do I filter or search reviews?",
     "Use the 'Filter by sentiment' multiselect and the 'Search within "
     "reviews' box above the results table."),
    ("Can I use my own dataset?",
     "Yes — replace sample_reviews.csv with your own review/sentiment CSV "
     "and retrain, or just upload your file directly in Batch upload mode."),
    ("How do I log in with Google?",
     "Click 'Continue with Google' on the login page. This needs a one-time "
     "setup with your own Google Cloud OAuth credentials — see the README's "
     "'Google Sign-In setup' section."),
]


def answer_question(question: str) -> str:
    """Lightweight retrieval: fuzzy-match the question against the FAQ bank."""
    q_clean = clean_text(question)
    if not q_clean:
        return ("Ask me anything about the dashboard, or paste a negative "
                "review below to get a suggested resolution.")

    best_answer, best_score = None, 0.0
    q_tokens = set(q_clean.split())
    for faq_q, faq_a in FAQ:
        faq_clean = clean_text(faq_q)
        ratio = difflib.SequenceMatcher(None, q_clean, faq_clean).ratio()
        faq_tokens = set(faq_clean.split())
        overlap = len(faq_tokens & q_tokens) / max(len(faq_tokens), 1)
        score = max(ratio, overlap)
        if score > best_score:
            best_score, best_answer = score, faq_a

    if best_score >= 0.25:
        return best_answer
    return (
        "I don't have a direct answer for that yet. I can help with: model "
        "accuracy, batch analysis, exporting results, filtering/search, "
        "retraining on your own data, Google sign-in setup, or suggesting a "
        "fix for a negative review — try rephrasing, or paste a review below."
    )
