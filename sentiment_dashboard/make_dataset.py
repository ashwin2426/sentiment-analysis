"""
Generates sample_reviews.csv - a synthetic, labeled dataset used to train
and demo the Sentiment Analysis Dashboard.
Replace this with your own real dataset (Kaggle Amazon/IMDB/Twitter reviews,
your company's feedback export, etc.) for a real submission.
"""
import pandas as pd
import random

random.seed(42)

positive_templates = [
    "Excellent {item}, I really loved it",
    "Amazing {item}, exceeded my expectations",
    "Great {item} and fast delivery",
    "The {item} works perfectly, highly recommend",
    "Superb quality {item}, very happy with the purchase",
    "Fantastic experience with this {item}",
    "The {item} is outstanding, worth every rupee",
    "Wonderful {item}, customer support was also great",
    "I am extremely satisfied with the {item}",
    "Brilliant {item}, will definitely buy again",
    "Top notch {item}, five stars",
    "The {item} arrived early and works flawlessly",
    "Best {item} I have used so far, truly impressive",
    "Loved the {item}, easy to use and reliable",
    "Perfect {item} for the price, very impressed",
]

negative_templates = [
    "Terrible {item}, complete waste of money",
    "Poor quality {item}, broke within a week",
    "The {item} stopped working after two days",
    "Very disappointed with this {item}",
    "Worst {item} I have ever bought",
    "The {item} arrived damaged and support was rude",
    "Awful experience, the {item} does not work at all",
    "The {item} was delayed and customer service was poor",
    "Cheap build quality, the {item} feels flimsy",
    "I regret buying this {item}, do not recommend",
    "The {item} is defective and refund process is painful",
    "Horrible {item}, nothing like what was advertised",
    "The {item} malfunctioned on the first use",
    "Very slow and buggy {item}, frustrating to use",
    "Disappointing {item}, would not buy again",
]

neutral_templates = [
    "The {item} is okay, nothing special",
    "Average {item}, does the job",
    "The {item} is acceptable for the price",
    "It's a decent {item}, meets basic expectations",
    "The {item} works as described, no complaints",
    "Not bad, not great, the {item} is just fine",
    "The {item} is fine for occasional use",
    "Standard {item}, similar to other brands",
    "The {item} does what it says, nothing more",
    "Reasonable {item}, could be better in some areas",
    "The {item} is okay but packaging could improve",
    "Neither impressed nor disappointed with the {item}",
    "The {item} is moderately useful",
    "It's an ordinary {item}, works fine",
    "The {item} met minimum expectations",
]

items = [
    "product", "phone", "laptop", "headphones", "service", "app",
    "delivery experience", "movie", "restaurant meal", "software",
    "customer support", "hotel stay", "book", "course", "gadget",
]

rows = []
for label, templates in [("Positive", positive_templates),
                          ("Negative", negative_templates),
                          ("Neutral", neutral_templates)]:
    for t in templates:
        for item in items:
            rows.append({"review": t.format(item=item), "sentiment": label})

df = pd.DataFrame(rows).sample(frac=1.0, random_state=42).reset_index(drop=True)
df.to_csv("sample_reviews.csv", index=False)
print(df.shape)
print(df["sentiment"].value_counts())
